"""SimplexLoRA (Shalygin et al., 2025 - arXiv 2510.08177).

Learns per-adapter rank allocation under a fixed budget, then trains plain LoRA
at the reallocated ranks. Ported to T5/PEFT.

Mechanics: one importance weight w_i per LoRA adapter, injected by scaling the
adapter output (w enters through the peft `scaling` attr via a pre-hook, so the
forward math is exactly base + w_i * delta with a single dropout draw). w is
trained jointly with A,B for K rounds x T steps under the penalty
(lambda/2)*||w - 1||^2, projected onto the n-scaled simplex (sum w_i = n,
w_i >= 0) after each round. Final ranks r_i = floor(r0 * w_i): important
adapters may GROW beyond r0 (funded by pruned ones, r_i = 0 disables an
adapter), so the total budget stays <= the uniform-LoRA r0 budget.
Deviation (documented): the search reuses a single r0 model across rounds
instead of reinitializing adapters each round.
"""
import torch


def find_lora_modules(model):
    """All peft LoRA adapter modules (those with lora_A/lora_B['default'])."""
    return [(n, m) for n, m in model.named_modules()
            if hasattr(m, "lora_A") and "default" in m.lora_A]


def project_simplex(w, n):
    """Euclidean projection onto {w >= 0, sum(w) = n} (n-scaled simplex)."""
    with torch.no_grad():
        u, _ = torch.sort(w, descending=True)
        cssv = torch.cumsum(u, 0) - n
        ind = torch.arange(1, len(w) + 1, device=w.device, dtype=w.dtype)
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / rho
        return torch.clamp(w - theta, min=0)


def run_rank_search(model, tokenized_train, tokenizer, K=5, T=10, lam=1.0,
                    lr=1e-3, batch_size=16, device=None):
    """K x T joint steps on (A, B, w); w projected to the simplex after each
    round. Returns per-adapter ranks r_i = floor(r0 * w_i) (0 = prune)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    mods = find_lora_modules(model)
    n = len(mods)
    assert n > 0, "no LoRA adapters found — build the model with method lora first"
    r0 = mods[0][1].r["default"]

    omega = torch.ones(n, device=device, requires_grad=True)
    base_scalings = [m.scaling["default"] for _, m in mods]

    def make_prehook(i):
        def prehook(module, args):
            # w enters through the scaling attr: out = base + w_i * delta exactly,
            # single dropout draw, gradient flows to omega via the multiply.
            module.scaling["default"] = omega[i] * base_scalings[i]
        return prehook

    handles = [m.register_forward_pre_hook(make_prehook(i))
               for i, (_, m) in enumerate(mods)]

    from torch.utils.data import DataLoader
    from transformers import DataCollatorForSeq2Seq
    coll = DataCollatorForSeq2Seq(tokenizer, model=model)
    dl = DataLoader(tokenized_train, batch_size=batch_size, shuffle=True,
                    collate_fn=coll)
    it = iter(dl)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad] + [omega], lr=lr)

    for step in range(K * T):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss + (lam / 2) * ((omega - 1.0) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % T == 0:
            with torch.no_grad():
                omega.data = project_simplex(omega.data, n)

    for h in handles:
        h.remove()
    for (_, m), s in zip(mods, base_scalings):
        m.scaling["default"] = s  # restore; allocation step sets final values
    with torch.no_grad():
        ranks = [max(0, int(torch.floor(omega[i] * r0).item())) for i in range(n)]
    return ranks, omega.detach().cpu(), [name for name, _ in mods]


def allocate_adapters(model, ranks):
    """Apply the searched allocation: grow (new kaiming-A / zeros-B at r_i > r0),
    shrink (truncate to r_i), or prune (r_i = 0: adapter disabled via scaling 0).
    peft internals (out_features/in_features/r/lora_alpha) updated to match.
    After this, trainable parameter count reflects the allocation."""
    mods = find_lora_modules(model)
    assert len(mods) == len(ranks)
    for (name, m), r in zip(mods, ranks):
        A = m.lora_A["default"]
        B = m.lora_B["default"]
        in_f, out_f = A.weight.shape[1], B.weight.shape[0]
        r_eff = max(1, r)  # r=0 is expressed as rank-1 adapter with scaling 0
        with torch.no_grad():
            new_A = torch.empty((r_eff, in_f), dtype=A.weight.dtype,
                                device=A.weight.device)
            new_B = torch.zeros((out_f, r_eff), dtype=B.weight.dtype,
                                device=B.weight.device)
            torch.nn.init.kaiming_uniform_(new_A, a=5 ** 0.5)
        A.weight = torch.nn.Parameter(new_A)
        B.weight = torch.nn.Parameter(new_B)
        A.out_features, B.in_features = r_eff, r_eff
        if hasattr(m, "r"):
            m.r["default"] = r_eff
        if hasattr(m, "lora_alpha"):
            m.lora_alpha["default"] = 2 * r_eff
        # scaling 2.0 matches the factory's alpha = 2r convention at any rank;
        # a pruned adapter (searched rank 0) is switched off entirely.
        m.scaling["default"] = 2.0 if r > 0 else 0.0
    return model
