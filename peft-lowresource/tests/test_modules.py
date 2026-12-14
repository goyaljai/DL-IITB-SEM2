"""Correctness checks for the from-scratch modules (CPU, ~10 s).

    python -m pytest tests -q      (or: python tests/test_modules.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from src.custom_modules import (BottleneckAdapter, LoRALinear, SimplexLoRAController,
                                inject_lora, merge_lora, project_to_scaled_simplex)


def test_simplex_projection():
    torch.manual_seed(0)
    for n in [3, 10, 64]:
        v = torch.randn(n) * 3 + 1
        w = project_to_scaled_simplex(v, float(n))
        assert torch.all(w >= 0)
        assert abs(w.sum().item() - n) < 1e-4
        # optimality (KKT): w = max(v - theta, 0) for a single theta
        theta = (v - w)[w > 0]
        assert torch.allclose(theta, theta[0].expand_as(theta), atol=1e-5)
    ones = torch.ones(5)  # a point already on the simplex is unchanged
    assert torch.allclose(project_to_scaled_simplex(ones, 5.0), ones)


def test_lora_starts_as_identity_and_merges_exactly():
    torch.manual_seed(0)
    base = nn.Linear(16, 8)
    x = torch.randn(4, 16)
    y0 = base(x)
    lora = LoRALinear(base, r=4, alpha=8)
    assert torch.allclose(lora(x), y0)  # B = 0 -> no-op at init
    with torch.no_grad():
        lora.lora_B.normal_()
    y = lora(x)
    expected = y0 + (8 / 4) * x @ lora.lora_A.t() @ lora.lora_B.t()
    assert torch.allclose(y, expected, atol=1e-5)
    merged = lora.merge()
    assert torch.allclose(merged(x), y, atol=1e-5)


def test_custom_lora_matches_peft():
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(12, 12)
            self.v = nn.Linear(12, 12)

        def forward(self, x):
            return self.v(torch.relu(self.q(x)))

    ref = M()
    ours = M()
    ours.load_state_dict(ref.state_dict())
    pm = get_peft_model(ref, LoraConfig(r=4, lora_alpha=16, target_modules=["q", "v"],
                                        lora_dropout=0.0))
    layers = dict(inject_lora(ours, ["q", "v"], r=4, alpha=16))
    with torch.no_grad():
        for name in ["q", "v"]:
            pl = getattr(pm.base_model.model, name)
            pl.lora_B["default"].weight.normal_()
            layers[f".{name}"].lora_A.copy_(pl.lora_A["default"].weight)
            layers[f".{name}"].lora_B.copy_(pl.lora_B["default"].weight)
    x = torch.randn(5, 12)
    assert torch.allclose(pm(x), ours(x), atol=1e-5)


def test_simplex_reallocation_preserves_budget():
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(8, 8) for _ in range(6)])
    layers = [(f"{i}", LoRALinear(model[i], 4, 8)) for i in range(6)]
    ctrl = SimplexLoRAController(layers, r0=4)
    with torch.no_grad():
        ctrl.omega.copy_(torch.tensor([3.0, 0.1, 1.0, 1.0, 0.5, 2.0]))
    ranks = ctrl.project_and_reallocate()
    assert sum(ranks) <= 6 * 4
    assert abs(ctrl.omega.sum().item() - 6) < 1e-4
    assert ranks[0] > 4 and ranks[1] < 4  # important layer grows, unimportant shrinks
    ctrl.finalize()
    assert all(l.omega_ref is None for _, l in layers)


def test_adapter_identity_at_init():
    a = BottleneckAdapter(16, 4)
    h = torch.randn(3, 16)
    assert torch.allclose(a(h), h)


def test_token_f1_and_exact_match_normalisation():
    from src.engine import _squad_norm, _token_f1
    assert _squad_norm("The Eiffel Tower!") == "eiffel tower"  # articles + punctuation removed
    assert _token_f1("the Eiffel Tower", "Eiffel tower") == 1.0
    assert abs(_token_f1("Paris France", "Paris") - 2 / 3) < 1e-9  # P = 1/2, R = 1
    assert _token_f1("London", "Paris") == 0.0


def test_label_parsing():
    from src.engine import _to_label
    labels = ["negative", "neutral", "positive"]
    assert _to_label(" Positive ", labels) == "positive"
    assert _to_label("neutral sentiment", labels) == "neutral"
    assert _to_label("I don't know", labels) == "INVALID"  # counted as an error


def test_multi_reference_rouge_takes_best_reference():
    from src.engine import score
    rows = [{"source": "", "target": "x", "refs": ["the cat sat on the mat", "a dog ran far away"]}]
    res = score(["a dog ran far away"], rows, "dialogsum")
    assert res["rouge1"] > 99  # best-matching reference is an exact match
    assert res["rouge1_avgref"] < res["rouge1"]  # paper protocol averages over references


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
