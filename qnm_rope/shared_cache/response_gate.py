"""Batch certificate for the change in the modulated softmax numerator.

No extra value is kept by a ripple. Only the current atom centroids are read.
The three receiver sums jointly bound value mixing.
"""

import torch


def modulation_envelope(index, weights, norms, gamma, now, mass, bound_over_tau):
    """Return b_i >= |effective_mass_i / mass_i - 1| for all later bounded queries."""
    alpha = norms * (-(now[:, None] - gamma).clamp_min(0)).exp() * bound_over_tau
    live = index >= 0
    terms = torch.where(live, weights * alpha.expm1().unsqueeze(-1), 0.0)
    sums = torch.zeros_like(mass)
    sums.scatter_add_(1, index.flatten(1).clamp_min(0), terms.flatten(1))
    return sums / mass.clamp_min(1e-12)


def response_gate(atoms, nbr, coeff, mass, u, source_v, b, tol):
    """Bound centroid mixing per receiver, including proposals sharing a destination.

    All three sums are monotone in admitted edges. Reject entire rows touching
    any failing receiver. Remaining rows keep their original RKHS fit.
    """
    H, N = mass.shape
    heads = torch.arange(H, device=mass.device)[:, None, None]
    delta = coeff * mass.gather(1, atoms).unsqueeze(-1)
    vi = u[heads, nbr] / mass[heads, nbr].clamp_min(1e-12).unsqueeze(-1)
    dist = torch.linalg.vector_norm(source_v.unsqueeze(2) - vi, dim=-1)
    bj = b.gather(1, atoms).unsqueeze(-1)
    # delta/(mu_i + delta) upper-bounds each post-merge fraction even
    # if every other incoming row is rejected by a different receiver.
    frac = delta / (mass[heads, nbr] + delta).clamp_min(1e-12)
    db = torch.where(frac > 0, frac * bj, 0.0)
    contributions = torch.stack((frac * dist, db, db * dist), dim=-1)
    sums = mass.new_zeros((H, N, 3))
    sums.scatter_add_(1, nbr.flatten(1).unsqueeze(-1).expand(-1, -1, 3), contributions.flatten(1, 2))
    d, spread, cross = sums.unbind(-1)
    envelope = cross + (b + spread) * d
    safe = ((coeff == 0) | (envelope[heads, nbr] <= tol)).all(dim=-1)
    return safe, envelope
