import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from benchmark import MODELS, data


def test_data_repeatable():
    a, b = data(2, 128, 42)
    c, d = data(2, 128, 42)
    assert torch.equal(a, c) and torch.equal(b, d)
    assert a.shape == (2, 136) and b.shape == (2, 128)
    assert torch.isfinite(b).all()


def test_models_causal_and_gradients():
    for cls in MODELS.values():
        model = cls()
        x, y = data(2, 128, 42)
        p = model(x)
        assert p.shape == y.shape
        x2 = x.clone()
        x2[:, 50:] += 1
        assert torch.allclose(p[:, :42], model(x2)[:, :42], atol=1e-6)
        (p-y).square().mean().backward()
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in model.parameters())
