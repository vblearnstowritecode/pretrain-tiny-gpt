# Pretrain a Tiny GPT From Scratch (`28.7M` Params)

## For Humans

A modern **28.7M-parameter GPT** (RoPE + 3:1 GQA + RMSNorm + MLP) pretrained from **100% random noise to readable English** in **80.7 seconds** on one Colab A100—paired with a broken run to watch loss explode live.

### The Idea

Pretraining updates 100% of weights from scratch. Four safety belts keep it from blowing up: **AdamW** (per-weight step scaling), **LR Warmup** (gentle start), **Cosine Decay** (smooth finish), and **Gradient Clipping (`1.0`)**.

![Tiny GPT Architecture](tiny_gpt_architecture.png)

### Headline Results (Colab A100 · `16.5M` Fresh `TinyStories` Tokens · `203.9k tok/s`)

| Run | LR Schedule | Grad Clip | Time | Peak / Final Loss | Output |
|---|---|---|---:|---:|---|
| **Healthy** (`1,000` steps) | Warmup `1e-5 → 1e-3`, Cosine `→ 1e-4` | `1.0` | `80.7s` | `10.93 → 2.22` | Coherent English stories |
| **Broken** (`100` steps) | Constant `5e-2` (50× too high) | None | `8.5s` | Spiked to **`27.31`**, stuck at `6.1` | Word salad |

![Pretraining Loss Curve: Healthy vs Exploding](pretrain_loss_curve.png)

- **Step 0 (`loss 10.93`):** `"Once upon a time cables aerialcrit Kal bridillet Crab PyongyangRoy..."`
- **Step 500 (`loss 2.89`):** `"Once upon a time, there was a little girl called Jane. She was only three years old..."`
- **Step 1000 (`loss 2.22`):** `"Once upon a time there was a big fish who lived on the pond... Suddenly, he heard a voice..."`

## For Agents

Want to run the 11 CPU unit tests or reproduce the healthy vs. exploding A100 pretraining runs?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
