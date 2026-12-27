# Reproducing QNM-RoPE

[Project home](../README.md) · [Results and measurements](results/README.md) · [Historical logs](experiment_logs/README.md)

Run all commands from the repository root. The examples use Bash. Use a fresh environment for the optional training and inference paths.

| Goal | Inputs | Compute |
| --- | --- | --- |
| Recompute the reported cache and intervention statistics | Included CSV and JSON files | NumPy on CPU |
| Run a small model or the tests | Synthetic inputs generated locally | PyTorch on CPU, optional CUDA |
| Repeat the static cache evaluation | Static checkpoint, config, validation stream, token byte table | CPU FP32 and FP64 |
| Repeat the paired interventions and conflict checks | Same inputs plus the content-only checkpoint | BF16 CUDA and Triton |
| Train a new model | Prepared ClimbMix training and validation tokens | CUDA recommended |

## 1. Recompute statistics

```bash
python -m pip install "numpy>=1.24"
python -m experiments.summarize_v16_cache --replay docs/results
```

Look for gain **+0.22461** in row `C`, **+0.22193** in `full`, and **+0.0001722** for the 8K tail change at C. The calculation uses the stored bits and target bytes. The [measurement guide](results/README.md) describes the estimators. This step checks the arithmetic independently of model inference.

## 2. Run the implementation

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m examples.demo
```

The demo selects CUDA if available and otherwise uses CPU. It benchmarks small random models, fits a repeating motif, exercises the cache and generates tokens. The GPU kernel tests skip when CUDA or Triton is unavailable. On a supported CUDA installation, use `python -m pip install -e ".[dev,triton]"` for the optional kernels.

The recorded cache runs used Python 3.13.9, PyTorch 2.11.0+cu128 and NumPy 2.5.4. GPU checks ran on an RTX 5070 Ti Laptop GPU. See [input fingerprints and audit summaries](results/checks.json).

## 3. Prepare inputs for new runs

Checkpoints, the tokenizer and corpus shards are external inputs. The repository includes model code and evaluation measurements. Exact inference requires the original weights and tokenization. Training on another stream will produce different results.

| Path used below | Expected format |
| --- | --- |
| `data/train/` | One or more flat, headerless `.bin` shards of uint16 token IDs |
| `data/val.bin` | Flat uint16 validation stream from the same tokenizer, in evaluation order |
| `data/token_bytes.npy` | One UTF-8 byte count per vocabulary ID, length 32,768. Zero-byte targets are excluded from BPB. |

The loader sorts training shards by filename and samples them in proportion to size. Pass the real paths explicitly. Omitting training or validation data activates synthetic fallback inputs for testing.

### Static training recipe

This is a full training run. Skip it if you already have the static checkpoint. Use a clean output directory to preserve any existing model.

```bash
python -m experiments.train_lm --pe qnm_rope --ablation gamma_static_learnable \
  --train-dir data/train --val-bin data/val.bin --token-bytes data/token_bytes.npy \
  --vocab-size 32768 --seq-len 1024 --batch-size 8 --grad-accum 4 \
  --max-steps 4000 --lr 0.001 --weight-decay 0.1 --grad-clip 1.0 --schedule wsd \
  --no-cuda-graph --gpu-duty 0.90 --seed 42 --device cuda \
  --val-seqs 64 --extrap-seqs 8 --eval-every 1000 --log-every 200 \
  --eval-extrap-lens 1024 2048 4096 8192 16384 32768 \
  --out-dir runs/stage3_ablations_s42/gamma_static_learnable
```

The [preset registry](../experiments/ablation_configs.py) builds a tied-embedding decoder with width 256, eight layers, four heads and SwiGLU width 768. Each head has 32 unrotated and 32 rotary coordinates. The four rate floors per layer are (0, 0.002, 0.01, 0.04). The current static and dynamic implementations share an FP32 cumulative-sum path.

| Model | Training selection | Directory under `runs/` |
| --- | --- | --- |
| QNM-RoPE (QNM-S) | `--pe qnm_rope --ablation gamma_static_learnable` | `stage3_ablations_s42/gamma_static_learnable/` |
| QNM-D | `--pe qnm_rope` without an ablation | `stage2_15m_s42/qnm_rope/` |
| Content only | `--pe qnm_rope --ablation split_64_0_pure_nope_norm` | `stage3_ablations_s42/split_64_0_pure_nope_norm/` |
| RoPE | `--pe rope` without an ablation | `stage2_15m_s42/rope/` |

## 4. Evaluate saved checkpoints

Each run directory contains `ckpt_final.pt` and `config.json`. The static cache scripts resolve data paths from that config. If paths have moved, append `--val-bin data/val.bin --token-bytes data/token_bytes.npy` to each inference command. Commands below write under `runs/`. Choose a new destination when changing inputs or code, since completed pairs are reused.

### Static model on CPU

```bash
DEST=runs/cache_reproduction
python -m experiments.eval_v16_matched_cache --mode main --workers 4 --out-dir "$DEST"
python -m experiments.eval_v16_matched_cache --mode 8k --workers 4 --out-dir "$DEST"
python -m experiments.audit_v16_residual --out-dir "$DEST"
python -m experiments.summarize_v16_cache --out-dir "$DEST"
```

Use `--mode pilot` before `--mode main` to try two pairs. Each worker loads a separate model. Use `--workers 1` on machines with limited memory. The main run evaluates 24 pairs, a 4K compression example and an independent energy replay. The residual audit observes the current Python implementation during a second 4K pass.

### Add CUDA checks and export a complete set of measurements

These commands use the same destination as the CPU runs. They require both the static and content-only checkpoints at the paths above.

```bash
python -m experiments.eval_v16_checks --out-dir "$DEST"
python -m experiments.summarize_v16_cache --out-dir "$DEST" --export-dir "$DEST/export"
python -m experiments.summarize_v16_cache --replay "$DEST/export"
```

The CUDA path evaluates 16 layer interventions, repeats the order-balanced conflict test and supplies full-forward activations for an FP64 CPU replay. The export contains only numeric observations and protocol metadata.

## 5. Other experiment entry points

| Experiment | Script | Evidence |
| --- | --- | --- |
| Synthetic memory tasks | [run_stage1_hexagon.py](../experiments/run_stage1_hexagon.py) | [Log 01](experiment_logs/01_stage1_synthetic_10pe.md) |
| Equal-position retrieval and recency across available checkpoints | [eval_causal_and_counterfactual.py](../experiments/eval_causal_and_counterfactual.py) | [Log 07](experiment_logs/07_causal_counterfactual_and_static_cache.md) |
| First-versus-repeat budget sweep and chunked prefill timings | [eval_cache_fair_and_timing.py](../experiments/eval_cache_fair_and_timing.py) | [Log 09](experiment_logs/09_cache_isobudget_and_wallclock.md) |
| Static model loss interventions and 8K baselines | [eval_qnm_s_final_gaps.py](../experiments/eval_qnm_s_final_gaps.py) | [Log 09](experiment_logs/09_cache_isobudget_and_wallclock.md) |

For example, evaluate the available model directories with the original validation inputs and save a separate report.

```bash
python -m experiments.eval_causal_and_counterfactual --val-bin data/val.bin \
  --token-bytes data/token_bytes.npy --out-json runs/reproduction/retrieval.json
```

Use `python -m experiments.export_experiment_logs --out-dir runs/reproduction/logs` to inspect local historical runs without replacing the checked-in archive.
