# Pretrain a Tiny GPT From Scratch (`28.7M` Params)

A clean, single-file PyTorch experiment that builds and pretrains a modern **28.7M-parameter GPT** (RoPE + 3:1 GQA + RMSNorm + MLP + Residual Highways) from **100% random weights → readable English** in **80.7 seconds** on a single Google Colab **A100 GPU** (`0.31` compute units total).

We also deliberately break the learning rate (50× too high, no warmup, no gradient clipping) to watch **loss explosion vs. healthy convergence** live.

---

## Architecture (`28.74M` Parameters)

- **Token Embeddings** (GPT-2 `50,257` vocab × `384` dims, weight-tied with LM Head): `19.30M` (`67.1%`)
- **6 Transformer Blocks** (`2.36M` GQA Attention `6Q / 2KV` + `7.08M` MLP `384 → 1536 → 384`): `9.44M` (`32.8%`)
- **RMSNorm scales:** `0.005M`

![Tiny GPT Architecture](tiny_gpt_architecture.png)

---

## The Four Training Safety Belts

Pretraining updates **100% of weights** from random noise on every step. Four pieces keep training stable:

1. **AdamW:** Normalizes each weight's update by its own historical spread (`Box 1 ÷ √Box 2`), so busy and rare weights both move safely under one global learning rate.
2. **LR Warmup (Steps `1–100`):** Starts `lr` near `0` (`0.00001 → 0.001`) so Adam's history boxes fill up before weights take big steps.
3. **Cosine Decay (Steps `100–1,000`):** Smoothly glides `lr` down (`0.001 → 0.0001`) for gentle polishing steps near the end.
4. **Gradient Clipping (`1.0`):** Caps the combined L2 norm of all gradients on freak batches before Adam sees them.

---

## Live A100 Results (`TinyStories`, `16.5M` Fresh Tokens, `< 1` Epoch)

Each step processes **`64` story chunks × `256` tokens = `16,384` next-word predictions in parallel** at **`203,889 tok/s`**. Every batch is brand-new unseen stories.

| Run | LR Schedule | Grad Clip | Time | Peak / Final Loss | Generated Sample |
|---|---|---|---:|---:|---|
| **Healthy Run** (`1,000` steps) | Warmup `1e-5 → 1e-3`, Cosine `→ 1e-4` | `1.0` | `80.7s` | `10.93 → 2.22` | Coherent English stories |
| **Broken Run** (`100` steps) | Constant `5e-2` (50× too high, no warmup) | None | `8.5s` | **Spiked to `27.31`**, stuck at `6.1` | Word salad |

![Pretraining Loss Curve: Healthy vs Exploding](pretrain_loss_curve.png)

### Watching English Emerge From Random Noise

```text
Step    0 (loss 10.93): "Once upon a time cables aerialcrit Kal bridillet Crab PyongyangRoy rallies..."
Step  250 (loss  3.38): "Once upon a time there was a very much kind and had a new friend..."
Step  500 (loss  2.89): "Once upon a time, there was a little girl called Jane. She was only three years old.
                         She loved to explore outside... Every day she would play in the sunshine and have lots of fun."
Step 1000 (loss  2.22): "Once upon a time there was a big fish who lived on the pond...
                         Suddenly, he heard a voice coming from above him."
```

**Broken Run (`50× LR`, No Warmup, No Clipping):**
```text
Step  100 (loss  6.30): "Once upon a time He the  that  big, and had and. in, big it she ,my  the to  said her..."
```

---

## Try It

Run all 11 unit tests locally on CPU (verifies Adam, RMSNorm, Gradient Clipping, Warmup + Cosine Decay, `28.74M` param count, and Step-0 random loss):

```bash
python test_pretrain_machinery.py
```

Run the full pretraining + loss-explosion experiment on a GPU (Colab A100 / L4 / T4):

```bash
pip install -q torch datasets tiktoken matplotlib
python train_tiny_gpt.py
```
