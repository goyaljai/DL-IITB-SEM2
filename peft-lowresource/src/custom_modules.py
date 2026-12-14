"""Hand-written PEFT modules (no `peft` dependency):

* LoRALinear          - LoRA wrapper around nn.Linear with a per-adapter
                        importance weight omega_i (used by SimplexLoRA) and
                        resizable rank.
* SimplexLoRAController - implements SimplexLoRA (Shalygin et al., Findings of
                        EMNLP 2026): alternating minimisation of adapter weights
                        and importance weights omega constrained to the n-scaled
                        simplex, followed by rank re-allocation
                        r_i = floor(r0 * omega_i).
* BottleneckAdapter   - Houlsby/Pfeiffer-style bottleneck adapter
                        (down-proj -> ReLU -> up-proj, residual), inserted
                        after the FFN and optionally after attention.

These are written from scratch so the maths is explicit and so methods can be
combined freely (e.g. LoRA + prefix-tuning, LoRA + adapters).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = W0 x + omega * (alpha / r) * B A x,   A in R^{r x d_in}, B in R^{d_out x r}.

    W0 is frozen. A ~ Kaiming-uniform, B = 0 so the adapter starts as a no-op.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.alpha = alpha
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.omega_ref = None  # (tensor, index) set by SimplexLoRAController
        self.reset_rank(r)

    def reset_rank(self, r: int):
        """(Re)initialise adapter with rank r (r = 0 disables the adapter)."""
        self.r = int(r)
        dev = self.base.weight.device
        if self.r > 0:
            A = torch.empty(self.r, self.in_features, device=dev)
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            self.lora_A = nn.Parameter(A)
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=dev))
            self.scaling = self.alpha / self.r
        else:
            self.lora_A, self.lora_B, self.scaling = None, None, 0.0

    @property
    def weight(self):  # T5's FFN inspects `wo.weight.dtype`
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        if self.r == 0:
            return y
        delta = (self.drop(x) @ self.lora_A.t().to(x.dtype)) @ self.lora_B.t().to(x.dtype)
        scale = self.scaling
        if self.omega_ref is not None:
            omega, i = self.omega_ref
            scale = scale * omega[i].to(x.dtype)
        return y + delta * scale

    @torch.no_grad()
    def merge(self):
        """Fold the adapter into W0 (zero inference overhead) and return the plain Linear."""
        if self.r > 0:
            w = self.scaling * (self.lora_B @ self.lora_A)
            if self.omega_ref is not None:
                w = w * self.omega_ref[0][self.omega_ref[1]]
            self.base.weight += w.to(self.base.weight.dtype)
        return self.base


def inject_lora(model: nn.Module, target_modules, r: int, alpha: float, dropout: float = 0.0):
    """Replace every nn.Linear whose attribute name is in target_modules with LoRALinear."""
    layers = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                lora = LoRALinear(child, r, alpha, dropout)
                setattr(module, child_name, lora)
                layers.append((f"{name}.{child_name}", lora))
    return layers


def merge_lora(model: nn.Module):
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge())


# --------------------------------------------------------------------- SimplexLoRA
def project_to_scaled_simplex(v: torch.Tensor, s: float) -> torch.Tensor:
    """Euclidean projection of v onto {w : w >= 0, sum(w) = s}  (Duchi et al., 2008)."""
    u, _ = torch.sort(v, descending=True)
    css = torch.cumsum(u, 0)
    idx = torch.arange(1, len(v) + 1, device=v.device, dtype=v.dtype)
    cond = u - (css - s) / idx > 0
    rho = int(idx[cond][-1].item())
    theta = (css[rho - 1] - s) / rho
    return torch.clamp(v - theta, min=0.0)


class SimplexLoRAController:
    """Runs the SimplexLoRA rank-search loop.

    Algorithm (K rounds, T steps each):
      1. warm-up: jointly train (A, B) and omega for T steps on
         L(omega, A, B) + lambda/2 * ||omega - 1||^2
      2. project omega onto the n-scaled simplex  {omega >= 0, sum omega = n}
      3. re-allocate ranks r_i = floor(r0 * omega_i) and re-initialise A, B
    After K rounds: fix omega = 1, re-initialise adapters and train as standard
    LoRA with the learned non-uniform rank profile (same total budget n * r0).
    """

    def __init__(self, layers, r0: int, K: int = 5, T: int = 10, omega_lr: float = 5.0,
                 reg: float = 1e-3):
        self.layers = [l for _, l in layers]
        self.names = [n for n, _ in layers]
        self.n, self.r0, self.K, self.T = len(self.layers), r0, K, T
        self.reg, self.omega_lr = reg, omega_lr
        dev = self.layers[0].base.weight.device
        self.omega = torch.ones(self.n, device=dev, requires_grad=True)
        for i, l in enumerate(self.layers):
            l.omega_ref = (self.omega, i)
        self.history = []  # omega + ranks after every projection

    def omega_optimizer(self):
        return torch.optim.SGD([self.omega], lr=self.omega_lr)

    def reg_loss(self):
        return 0.5 * self.reg * ((self.omega - 1.0) ** 2).sum()

    @torch.no_grad()
    def project_and_reallocate(self):
        w = project_to_scaled_simplex(self.omega.detach().clone(), float(self.n))
        self.omega.copy_(w)
        ranks = [int(math.floor(self.r0 * wi)) for wi in w.tolist()]
        for l, r in zip(self.layers, ranks):
            l.reset_rank(r)
        self.history.append({"omega": [round(x, 4) for x in w.tolist()], "ranks": ranks})
        return ranks

    @torch.no_grad()
    def finalize(self):
        """Phase 4: omega := 1, re-initialise adapters with the learned ranks."""
        self.omega.fill_(1.0)
        for l in self.layers:
            l.omega_ref = None
            l.reset_rank(l.r)

    def rank_profile(self):
        return {n: l.r for n, l in zip(self.names, self.layers)}


# ------------------------------------------------------------------------ Adapters
class BottleneckAdapter(nn.Module):
    """h <- h + W_up ReLU(W_down h);  W_up = 0 at init (identity function)."""

    def __init__(self, d_model: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck)
        self.up = nn.Linear(bottleneck, d_model)
        self.act = nn.ReLU()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(self.act(self.down(h)))


class WithAdapter(nn.Module):
    """Wraps a sub-module (FFN or attention output projection) and applies an adapter to its output."""

    def __init__(self, inner: nn.Module, d_model: int, bottleneck: int):
        super().__init__()
        self.inner = inner
        self.adapter = BottleneckAdapter(d_model, bottleneck)

    def forward(self, *args, **kwargs):
        return self.adapter(self.inner(*args, **kwargs))


def inject_adapters(model: nn.Module, bottleneck: int, placement: str = "ffn"):
    """Insert bottleneck adapters into a T5 model.

    placement="ffn"      : after every feed-forward block            (Pfeiffer et al., 2021)
    placement="attn_ffn" : additionally after every attention output (Houlsby et al., 2019)
    """
    d_model = model.config.d_model
    n = 0
    for module in list(model.modules()):
        cls = type(module).__name__
        if cls == "T5LayerFF":
            module.DenseReluDense = WithAdapter(module.DenseReluDense, d_model, bottleneck)
            n += 1
        elif placement == "attn_ffn" and cls == "T5Attention":
            module.o = WithAdapter(module.o, d_model, bottleneck)
            n += 1
    return n
