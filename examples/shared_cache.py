"""Generate with shared KV on NVIDIA CUDA using random weights and token IDs."""

import torch

from qnm_rope import QNMTransformerConfig, QNMTransformerLM, SharedCacheConfig


def main():
    torch.manual_seed(42)
    cfg = QNMTransformerConfig(vocab_size=256, n_layers=2, max_seq_len=512, gamma_mode="static")
    model = QNMTransformerLM(cfg).cuda().eval()
    prompt = torch.randint(cfg.vocab_size, (1, 256), device="cuda")
    tokens, stats = model.generate(
        prompt,
        max_new_tokens=16,
        temperature=0,
        shared_cache=SharedCacheConfig(layer_scan=True, async_budget=64),
    )
    print("Output shape", tuple(tokens.shape))
    print("Cache totals across layers and heads", stats)


if __name__ == "__main__":
    main()
