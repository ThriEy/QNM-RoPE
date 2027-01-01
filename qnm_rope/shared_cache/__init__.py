"""Shared KV inference for QNM-RoPE 2.1. Load Triton only on CUDA prefill."""

from dataclasses import replace

import torch

from .config import SharedCacheConfig
from .graph import GraphDecoder

__all__ = ["SharedCacheConfig", "GraphDecoder", "prefill", "decode_step", "cache_stats"]


@torch.no_grad()
def prefill(model, prompt_ids, max_new_tokens, config=None):
    """Return per-layer caches, cumulative clocks and next-token logits [vocab]."""
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or not prompt_ids.shape[1]:
        raise ValueError("Expected a nonempty prompt with shape [1, length]")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if (model.cfg.d_sem, model.cfg.d_loc, model.cfg.d_v) != (32, 32, 64):
        raise ValueError("Shared cache requires d_sem=32, d_loc=32 and d_v=64")
    if not prompt_ids.is_cuda or torch.version.hip:
        raise RuntimeError("Shared KV decoding requires NVIDIA CUDA and Triton")
    if (
        model.training
        or model.embed.weight.device != prompt_ids.device
        or model.embed.weight.dtype != torch.float32
    ):
        raise ValueError("Use an FP32 model in eval mode on the prompt device")
    if torch.is_autocast_enabled():
        raise ValueError("Disable CUDA autocast for shared KV inference")
    config = SharedCacheConfig() if config is None else replace(config)
    if model.cfg.qk_norm_mode != "subspace" and config.q_loc_bound is None:
        raise ValueError("Set q_loc_bound for models without per-subspace query normalization")
    from ..kernels import HAS_TRITON

    if not HAS_TRITON:
        raise RuntimeError("Install Triton to enable shared KV decoding")
    from .engine import prefill_layers

    with torch.cuda.device(prompt_ids.device):
        return prefill_layers(model, prompt_ids, config, max_new_tokens)


@torch.no_grad()
def decode_step(model, caches, clocks, token, position):
    """Append one [1, 1] token, advance clocks in place and return [vocab] logits."""
    if torch.is_autocast_enabled():
        raise ValueError("Disable CUDA autocast for shared KV inference")
    if token.shape != (1, 1) or token.device != model.embed.weight.device:
        raise ValueError("Expected one token on the model device")
    if len(caches) != len(model.blocks) or len(clocks) != len(caches):
        raise ValueError("Expected one cache and clock per layer")
    x = model.embed(token)
    for i, block in enumerate(model.blocks):
        a = block.attn
        qs, ks, ql, kl, v, g = a.compute_qkv_gamma(block.norm1(x), offset=position)
        clocks[i] = clocks[i] + g[0, :, 0]
        out = caches[i].decode_step(qs[0, :, 0], ks[0, :, 0], ql[0, :, 0], kl[0, :, 0], v[0, :, 0], clocks[i])
        x = x + a.o_proj(out.reshape(1, 1, -1))
        x = x + block.ffn(block.norm2(x))
    return model._project_logits(model.final_norm(x))[0, 0]


def cache_stats(caches):
    """Summarize committed records and allocated cache tensors, excluding scratch."""
    rows = [cache.stats() for cache in caches]
    return {
        "content_records": sum(row["n_content"] for row in rows),
        "active_rotary_keys": sum(row["n_ripples"] for row in rows),
        "absorbed": sum(row["far_coarsened"] + row["active_coarsened"] for row in rows),
        "cache_bytes": sum(cache.physical_kv_bytes() for cache in caches),
        "pending_layers": sum(cache._pending is not None for cache in caches),
    }
