"""CPU checks for shared cache configuration and response bounds."""

import pytest
import torch

from qnm_rope import SharedCacheConfig
from qnm_rope.shared_cache.response_gate import response_gate


@pytest.mark.parametrize(
    "options",
    [
        {"async_budget": 0},
        {"response_tol": float("nan")},
        {"eps_v": -1},
        {"scan_every": 1, "layer_scan": True},
        {"shard_width": 4, "scan_every": 1},
    ],
)
def test_invalid_shared_cache_config(options):
    with pytest.raises(ValueError):
        SharedCacheConfig(**options)


def test_joint_gate_with_competing_sources():
    """Test every subset after cross-destination rejections, in float64."""
    typ = torch.float64
    mass = torch.tensor([[2.0, 3.0, 1.0, 5.0]], dtype=typ)
    atoms = torch.tensor([[1, 2, 3]])
    dst = torch.zeros(1, 3, 1, dtype=torch.long)
    coeff = torch.tensor([[[0.5], [0.7], [0.4]]], dtype=typ)
    v = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [1.0, -1.0], [-2.0, 0.1]]], dtype=typ)
    b = torch.tensor([[0.4, 0.1, 0.2, 0.3]], dtype=typ)
    allowed, upper = response_gate(atoms, dst, coeff, mass, mass[..., None] * v, v[:, 1:], b, 0.01)
    assert not allowed.any()
    for mask in range(1, 8):
        m = mass[0].clone()
        m[1:] *= coeff[0, :, 0] * torch.tensor([(mask >> i) & 1 for i in range(3)])
        centroid = m @ v[0] / m.sum()
        for signs in range(16):
            w = 1 + b[0] * torch.tensor([2 * ((signs >> i) & 1) - 1 for i in range(4)])
            error = (m * w) @ (v[0] - centroid)
            assert error.norm() / m.sum() <= upper[0, 0] + 1e-12
    # Even an unmodulated source can perturb the receiver's old ripples.
    b[:, 1:] = 0
    assert not response_gate(atoms, dst, coeff, mass, mass[..., None] * v, v[:, 1:], b, 0.01)[0].any()
    assert response_gate(atoms, dst, coeff, mass, mass[..., None] * v, v[:, 1:], b * 0, 0.0)[0].all()
