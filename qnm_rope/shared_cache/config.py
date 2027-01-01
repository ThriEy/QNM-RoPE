"""Settings for single-sequence shared KV decoding."""

import math
from dataclasses import dataclass


@dataclass
class SharedCacheConfig:
    """Tune sharing, search and maintenance independently of the trained model."""

    eps_loc: float = 0.05
    eps_k: float = 0.35
    eps_v: float = 2.0
    q_loc_bound: float | None = None
    nnls_iters: int = 25
    coarsen_every: int = 64
    response_tol: float = 0.20  # Mass-normalized receiver mixing budget
    async_budget: int = 256  # Max candidate atoms evaluated per async micro-batch
    use_async_stream: bool = True  # Overlap Stage A (SimHash + PGD) on secondary CUDA stream
    use_simhash64: bool = True  # Use 64-bit orthogonal SimHash Top-16 -> Exact Top-8
    compact_on_sweep_done: bool = True  # Shrink physical buffers once background sweep completes
    shard_width: int | None = None  # Optional sharded search window width (None = full 8B/atom SimHash)
    fused_stripes: bool = True  # Same gates, fused preparation and certification
    scan_every: int = 0  # Positive: visit one batch of a cyclic scan every k steps
    stagger_scans: bool = True  # phase layers across a period to smooth launch bursts
    layer_scan: bool = False  # One full eligibility scan per token, rotating by depth

    def __post_init__(self):
        for name in ("eps_loc", "eps_k", "eps_v", "response_tol", "q_loc_bound"):
            value = getattr(self, name)
            if name == "q_loc_bound" and value is None:
                continue
            if not isinstance(value, (int, float)) or value < 0 or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("async_budget", "coarsen_every", "nnls_iters", "shard_width"):
            value = getattr(self, name)
            if name == "shard_width" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.layer_scan and (self.scan_every or self.shard_width is not None):
            raise ValueError("layer_scan requires unsharded search and scan_every=0")
        if (
            type(self.scan_every) is not int
            or self.scan_every < 0
            or (self.scan_every and self.shard_width is not None)
        ):
            raise ValueError("scan_every requires a nonnegative interval and unsharded search")
