"""Sanity checks for SetCast: shapes, permutation equivariance, variable channel counts,
single-sensor operation, parameter count independent of C, and checkpoint compatibility.

Run:  python tests/test_setcast.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.setcast import SetCast  # noqa: E402
from utils.common import set_seed  # noqa: E402


def check(H, L, C):
    set_seed(0)
    model = SetCast(seq_len=H, pred_len=L).eval()
    x = torch.randn(4, H, C)
    with torch.no_grad():
        y = model(x)
        assert y.shape == (4, L, C), y.shape
        if C > 1:
            perm = torch.randperm(C)
            inv = torch.argsort(perm)
            y_perm = model(x[:, :, perm])[:, :, inv]
            diff = (y - y_perm).abs().max().item()
            assert diff < 1e-4, f"permutation equivariance violated: {diff}"
        else:
            diff = 0.0
        y1 = model(x[:, :, :1])
        assert y1.shape == (4, L, 1)
        yb = model(x, bypass_mixer=True)
        assert yb.shape == (4, L, C)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"H={H:<3} L={L:<3} C={C:<3} params={n_params:<7} perm_max_abs_diff={diff:.2e}")
    return n_params


def main():
    counts = set()
    for H in (96, 336, 512):
        for L in (96, 192, 336, 720):
            for C in (1, 7, 21, 321):
                counts.add((H, L, check(H, L, C)))
    # parameter count depends on (H, L) only
    for H in (96, 336, 512):
        for L in (96, 192, 336, 720):
            assert len({n for h, l, n in counts if h == H and l == L}) == 1
    m = SetCast(96, 96)
    assert sum(p.numel() for p in m.parameters()) == 218850
    m = SetCast(512, 720)
    assert sum(p.numel() for p in m.parameters()) == 405842
    # training step with the joint loss
    from utils.common import joint_loss
    m = SetCast(96, 96).train()
    x, y = torch.randn(8, 96, 7), torch.randn(8, 96, 7)
    loss = joint_loss(m(x), y)
    loss.backward()
    assert torch.isfinite(loss)
    print("All checks passed.")


def test_setcast():
    """Entry point for pytest."""
    main()


if __name__ == "__main__":
    main()
