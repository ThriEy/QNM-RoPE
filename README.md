# QNM-RoPE 2.1

**Quasi-Normal Mode Rotary Positional Encoding**

[Results and measurements](docs/results/README.md) · [Reproduction guide](docs/reproduction.md) · [Experiment logs](docs/experiment_logs/README.md) · [PyTorch implementation](qnm_rope/model.py)

How long does a Transformer need to keep the position of a key? QNM-RoPE learns a decay rate for the rotary part of each attention head. The content part stays active at every distance. Once a key's rotary contribution falls below a computable bound, the cache can discard those coordinates permanently.

**2.1 changes the inference cache.** Positions can share content keys and values while each retains its own rotary key and damping clock. Sharing can begin before the rotation fades. The model weights and training path stay the same.

## Quick start

The [shared cache](qnm_rope/shared_cache/) runs on NVIDIA CUDA with Triton. Start with a CUDA build of PyTorch for your GPU.

```bash
git clone --branch QNM-RoPE-2 https://github.com/ThriEy/QNM-RoPE.git
cd QNM-RoPE
python -m pip install -e ".[dev,triton]"
python -m examples.shared_cache
```

On Windows, use `python -m pip install -e ".[dev]" triton-windows` for the installation step. The [example](examples/shared_cache.py) generates 16 tokens from a 256-token prompt with random weights. It needs no checkpoint or dataset.

For an existing FP32 QNM model in evaluation mode, pass a cache configuration to `generate`. Use a nonempty CUDA prompt of shape `[1, length]`, 32 content and 32 rotary coordinates per head, and 64 value coordinates. Keep CUDA autocast off.

```python
from qnm_rope import SharedCacheConfig

tokens, stats = model.generate(
    prompt, max_new_tokens=128, temperature=0,
    shared_cache=SharedCacheConfig(layer_scan=True),
)
```

`tokens` includes the prompt. Across layers and heads, `content_records` counts live content entries and `active_rotary_keys` counts positions still modulating them. `absorbed` counts committed absorptions. `pending_layers` reports outstanding work. `cache_bytes` measures allocated cache tensors including spare capacity and metadata. Scratch space and model weights are excluded.

### Scheduling compression

Prefill computes dense attention. During generation the cache searches for similar content with SimHash, reranks candidates by exact similarity and checks each proposed transfer. Choose one [schedule](qnm_rope/shared_cache/config.py).

| Configuration | Work during decoding |
| --- | --- |
| `SharedCacheConfig()` | Sweep the prompt in batches, then refresh candidates at the retirement interval (64 steps by default). |
| `SharedCacheConfig(scan_every=1)` | Revisit the bank cyclically, launching one batch per layer each step when available. Increase the interval to space out launches. |
| `SharedCacheConfig(layer_scan=True)` | Give one layer per token a turn to scan all eligible records. Rotate through layers and skip a turn if its previous job is pending. |

`async_budget` defaults to 256 candidates per batch. In layer rotation it sets the tile size, so one turn may process several batches. Set `eps_loc`, `eps_k`, `eps_v` and `response_tol` on the configuration. The [incremental API](qnm_rope/shared_cache/__init__.py) exposes `prefill`, `decode_step` and `cache_stats` for custom sampling loops. Omitting `shared_cache` keeps the two-zone generation path.

## Results at a glance

The 15.2M-parameter models trained on 131M ClimbMix tokens at context length 1,024 with seed 42. **QNM-RoPE** denotes the static model with one learned rate per head. QNM-D predicts a rate for each token.

| Model | 1K validation BPB ↓ | 32K perplexity ↓ | Retrieval gain at 2K ↑ | At 4K ↑ | At 6K ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoPE | 1.2031 | 175.91 | 0.011 | 0.011 | 0.003 |
| FoX | 1.1937 | 43.84 | 0.000 | 0.000 | 0.000 |
| QNM-D | 1.1987 | 70.39 | 0.053 | 0.039 | 0.028 |
| **QNM-RoPE** | **1.2013** | **73.82** | **0.222** | **0.117** | **0.067** |

Retrieval gain measures how much an earlier copy reduces prediction loss in bits per byte (BPB). Each gap uses 24 pairs with identical target positions. FoX has the lowest perplexity here. QNM-RoPE has the largest retrieval gain at all three gaps.

**Two-zone reference measurements.** At gap 2,048 the two-zone cache retained **78.3% of slots** and **62.6% of logical payload**, with 0.2246 BPB gain versus 0.2219 for the full cache. On eight 8K texts the same thresholds retained 66.9% of slots, with a mean tail-loss change of +0.00017 BPB. These are logical storage counts. The prototype preallocates its buffers.

[Compare all models, cache policies and paired intervals →](docs/results/README.md)

## Recompute the numbers

From a checkout, run the following commands with Python 3.10+ and NumPy. This reads the included measurements and needs no model weights, corpus or GPU.

```bash
python -m pip install "numpy>=1.24"
python -m experiments.summarize_v16_cache --replay docs/results
```

The output includes the matched gains, 95% paired bootstrap intervals, 8K tail-loss changes and layer interventions. To run inference or train a model, see the [required inputs and commands](docs/reproduction.md).

## CPU reference and tests

Install the package from the repository root. The PyTorch path runs on CPU. On supported CUDA systems, the optional `triton` extra enables FlashQNM.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

This small CPU example uses random weights to exercise both forward paths.

```python
import torch
from qnm_rope import QNMTransformerConfig, QNMTransformerLM

torch.manual_seed(42)
cfg = QNMTransformerConfig(
    vocab_size=256, d_model=128, n_layers=2, n_heads=4,
    d_k=32, d_v=32, d_sem=16, d_loc=16,
    gamma_mode="static", use_triton=False,
)
model = QNMTransformerLM(cfg).eval()
tokens = torch.randint(cfg.vocab_size, (1, 256))
with torch.inference_mode():
    dense = model(tokens)
    cached, stats = model.forward_with_absorption_stats(
        tokens, eps_loc=0.05, eps_k=0.35, eps_v=2.0,
    )

print(dense.shape, cached.shape)  # both [1, 256, 256]
print("Migrations per head", stats["avg_migrated"])
```

Set `gamma_mode="static"` explicitly. The base configuration defaults to `"dynamic"` for compatibility with earlier experiments. The [full demo](examples/demo.py) includes a toy training loop, throughput measurements, generation and a value-energy check.

## How it works

Each head normalizes its content and rotary query/key coordinates separately. For a query at position $t$ and key at $j \le t$, the two scores share one softmax.

$$
s_{tj} = \frac{\langle q_t^s,k_j^s\rangle + e^{-\gamma_h(t-j)}\langle R_t q_t^r,R_j k_j^r\rangle}{\sqrt{d_k}}.
$$

1. **Damp the rotary score.** The static model learns 32 scalars across eight layers and four heads. Each rate is a head-specific floor plus a softplus term. See [attention](qnm_rope/model.py) and [kernels](qnm_rope/kernels.py).
2. **Share content.** Each position links to one or more content records. A live rotary key modulates its linked contributions without storing a separate value. The [solver](qnm_rope/shared_cache/fit_triton.py) fits nonnegative weights with sum at most one. Kernel residual, value mixing and [response checks](qnm_rope/shared_cache/response_gate.py) determine whether a transfer is accepted.
3. **Retire rotation independently.** The discounted rotary key norm decreases monotonically. Once the score bound falls below `eps_loc`, all future queries within the norm bound satisfy the same tolerance. The position can release its rotary key while its content contribution remains in the shared records.

## Citation

```bibtex
@software{fu2026qnmrope,
  author = {Fu, Thriey},
  title  = {{QNM-RoPE}: Quasi-Normal Mode Rotary Positional Encoding},
  year   = {2026},
  url    = {https://github.com/ThriEy/QNM-RoPE}
}
```

## License

QNM-RoPE is distributed under the [MIT License](LICENSE).
