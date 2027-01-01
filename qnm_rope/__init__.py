"""QNM-RoPE: Quasi-Normal Mode (Damped) Rotary Positional Encoding.

Standalone implementation and experimental benchmark harness featuring:
  - Orthogonal Semantic/Local subspace decomposition with Abelian flat damped transport
  - FlashQNM: zero-O(L^2)-HBM BF16/TF32 Triton forward & atomic-free backward kernels
  - Shared KV inference with independently retiring rotary keys and RKHS absorption
  - Ten positional configurations, including static and dynamic options for QNM-RoPE
  - KV compression baselines (Full, SlidingWindow, StreamingLLM, H2O, cosine merging)
  - Synthetic retrieval & division-of-labor benchmarks (Passkey, MQAR, VariableTracking, SelectiveCopy)
  - Multi-BPB 1K->32K extrapolation & causal subspace-intervention diagnostics
"""
from .absorption import (
    QNMDualZoneCache,
    project_subsimplex,
    solve_subsimplex_rkhs_nnls,
)
from .analysis import (
    DEFAULT_POSITION_BUCKETS,
    compute_multi_bpb,
    evaluate_lm_multi_bpb,
    extract_gamma_profile,
    load_token_bytes,
    run_subspace_intervention,
)
from .baselines import (
    SUPPORTED_PE_TYPES,
    ALiBiAttention,
    BaselineTransformerLM,
    FIREAttention,
    FoXAttention,
    HoPEAttention,
    NoPEAttention,
    SlidingWindowRoPEAttention,
    XPosAttention,
    YaRNAttention,
    YaRNRoPE,
    build_lm,
)
from .kernels import (
    HAS_TRITON,
    can_use_triton_qnm,
    pytorch_qnm_attention,
    qnm_attention,
    triton_qnm_attention,
)
from .kv_baselines import (
    EvictionHeadCache,
    evaluate_kv_compression,
)
from .model import (
    QNMAttention,
    QNMTransformerBlock,
    QNMTransformerConfig,
    QNMTransformerLM,
    RoPETransformerLM,
)
from .primitives import RMSNorm, RoPE, SwiGLU
from .shared_cache import SharedCacheConfig
from .tasks import (
    IGNORE_INDEX,
    MQARDataset,
    PasskeyDataset,
    SelectiveCopyDataset,
    VariableTrackingDataset,
    build_synthetic_dataset,
)

__all__ = [
    "HAS_TRITON",
    "RMSNorm",
    "RoPE",
    "SwiGLU",
    "can_use_triton_qnm",
    "pytorch_qnm_attention",
    "triton_qnm_attention",
    "qnm_attention",
    "project_subsimplex",
    "solve_subsimplex_rkhs_nnls",
    "SharedCacheConfig",
    "QNMDualZoneCache",
    "QNMTransformerConfig",
    "QNMAttention",
    "QNMTransformerBlock",
    "QNMTransformerLM",
    "RoPETransformerLM",
    "SUPPORTED_PE_TYPES",
    "YaRNRoPE",
    "NoPEAttention",
    "ALiBiAttention",
    "YaRNAttention",
    "FoXAttention",
    "SlidingWindowRoPEAttention",
    "HoPEAttention",
    "XPosAttention",
    "FIREAttention",
    "BaselineTransformerLM",
    "build_lm",
    "EvictionHeadCache",
    "evaluate_kv_compression",
    "IGNORE_INDEX",
    "PasskeyDataset",
    "MQARDataset",
    "VariableTrackingDataset",
    "SelectiveCopyDataset",
    "build_synthetic_dataset",
    "DEFAULT_POSITION_BUCKETS",
    "load_token_bytes",
    "compute_multi_bpb",
    "evaluate_lm_multi_bpb",
    "extract_gamma_profile",
    "run_subspace_intervention",
]
