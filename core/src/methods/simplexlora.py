"""SimplexLoRA (Shalygin et al., 2025 - arXiv 2510.08177).

Learns per-adapter rank allocation under a fixed budget, then trains plain LoRA
at the resized ranks. Ported to T5/PEFT.

Faithful to the paper's mechanics: one importance weight w_i per LoRA adapter
(entered as an output scale), trained jointly with A,B for K rounds x T steps,
with projection onto the n-scaled simplex (sum w_i = n, w_i >= 0) after each
round, and the penalty (lambda/2)*||w - 1||^2 keeping w near uniform unless the
data says otherwise. Deviation (documented): the search reuses a single r0 model
across rounds instead of reinitializing adapters each round; final adapters are
then resized (truncated) and reinitialized to standard LoRA init.
"""
import torch

from src.methods.peft_factory import build_model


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
    """K x T joint steps on (A, B, w); w projected to the simplex after each round.
    Returns per-adapter ranks r_i = clamp(floor(r0 * w_i), min=1)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    mods = find_lora_modules(model)
    n = len(mods)
    assert n > 0, "no LoRA adapters found — build the model with method lora first"
    r0 = next(iter(mods))[1].r["default"] if hasattr(next(iter(mods))[1], "r") else None

    omega = torch.ones(n, device=device, requires_grad=True)

    def make_hook(i):
        def hook(module, args, out):
            x = args[0]
            delta = module.lora_B["default"](
                module.lora_A["default"](module.lora_dropout["default"](x))
            ) * module.scaling["default"]
            return out + (omega[i] - 1.0) * delta
        return hook

    handles = [m.register_forward_hook(make_hook(i)) for i, (_, m) in enumerate(mods)]

    from torch.utils.data import DataLoader
    from transformers import DataCollatorForSeq2Seq
    coll = DataCollatorForSeq2Seq(tokenizer, model=model)
    dl = DataLoader(tokenized_train, batch_size=batch_size, shuffle=True, collate_fn=coll)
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
    with torch.no_grad():
        ranks = [max(1, int(torch.floor(omega[i] * (r0 or 1)).item()))
                 for i in range(n)]
    return ranks, omega.detach().cpu(), [name for name, _ in mods]


def resize_adapters(model, ranks, alpha=None):
    """Truncate every adapter to its searched rank and reinit (A kaiming, B zero).
    After this, trainable parameter count reflects the resized ranks.
    Scaling stays 2.0 everywhere (our LoRA convention alpha = 2r at any rank)."""
    mods = find_lora_modules(model)
    assert len(mods) == len(ranks)
    for (name, m), r in zip(mods, ranks):
        A = m.lora_A["default"]
        B = m.lora_B["default"]
        r = min(r, A.weight.shape[0])
        with torch.no_grad():
            new_A = torch.nn.Parameter(A.weight[:r].contiguous().clone())
            new_B = torch.nn.Parameter(B.weight[:, :r].contiguous().clone())
            torch.nn.init.kaiming_uniform_(new_A, a=5 ** 0.5)
            torch.nn.init.zeros_(new_B)
        A.weight = new_A
        B.weight = new_B
        if hasattr(m, "r"):
            m.r["default"] = r
        m.scaling["default"] = 2.0
    return model
