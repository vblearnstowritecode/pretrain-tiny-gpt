# Agent Replication Guide: `pretrain-tiny-gpt`

Exact steps to verify the pretraining building blocks locally and reproduce the `28.74M` Tiny GPT pretraining + loss-explosion experiment.

## Prerequisites & Hardware

- **Local unit tests:** Python 3.10+, CPU only, PyTorch.
- **Full GPU run:** 1× NVIDIA A100 (80.7s healthy + 8.5s broken, `0.31` Colab compute units). Also runs on L4 / T4 (slower).
- **Dataset:** `TinyStories` streamed via Hugging Face `datasets` (`16.5M` fresh tokens, `< 1` epoch, GPT-2 `50,257` vocab via `tiktoken`).

## Environment Setup

```bash
pip install -q torch datasets tiktoken matplotlib
```

## Local Verification (CPU)

Run all 11 unit tests (verifies Adam, RMSNorm, Gradient Clipping, Warmup + Cosine Decay, exact `28.74M` parameter count, and Step-0 random loss):

```bash
python test_pretrain_machinery.py
```

## Full GPU Experiment

Run both the Healthy Run (`1,000` steps, batch `64 × 256` tokens, AdamW + Warmup + Cosine + Clip `1.0`) and the Broken Run (`100` steps, `5e-2` constant LR, no warmup, no clip), and regenerate `pretrain_loss_curve.png`:

```bash
python train_tiny_gpt.py
```

## Key File Map

- `test_pretrain_machinery.py` — 11 CPU unit tests for optimizer, norm, schedule, clipping, and model math.
- `train_tiny_gpt.py` — Self-contained `28.74M` GPT model (`6` blocks, `6Q / 2KV` GQA, RoPE, RMSNorm, tied embeddings), streaming `TinyStories` trainer, and plotter.
- `tiny_gpt_architecture.png`, `pretrain_loss_curve.png` — Architecture and loss-curve figures used in `README.md`.
