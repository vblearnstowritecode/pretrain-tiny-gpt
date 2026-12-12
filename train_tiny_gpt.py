"""
Day 7: Pretrain a Tiny GPT (~29M params) from 100% Random Weights -> Readable English.

Designed for Google Colab A100 (also runs on L4 / T4).
Install once in Colab:
    !pip install -q torch datasets tiktoken matplotlib

What this script does:
  1. Builds a modern Tiny GPT from scratch:
       - Token Embeddings (50,257 GPT-2 vocab -> 384 dims, tied with LM Head)
       - 6 Transformer Blocks, each with:
           * RMSNorm
           * Grouped-Query Attention (6 Q heads, 2 KV heads) + RoPE
           * Residual Highway (+)
           * Feed-Forward MLP (384 -> 1536 -> 384)
  2. Streams ~16.4M fresh tokens from TinyStories (zero repeats, < 1 epoch).
  3. Experiment 1 (Healthy Run):
       AdamW + Warmup + Cosine Decay + Grad Clipping (1.0)
       Prints live loss every 50 steps and sample stories at Steps 0, 250, 500, 1000.
  4. Experiment 2 (Broken Run on Purpose):
       50x too-high LR, NO warmup, NO gradient clipping -> watches loss explode live!
  5. Saves a white-background chart: pretrain_loss_curve.png
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Model Building Blocks (exact match to tiny_gpt_architecture.png)
# =============================================================================

class RMSNorm(nn.Module):
    """Automatic volume leveler: rescales each token's 384 numbers back near 1.0."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Square -> average across the 384 numbers -> square root
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.scale


def build_rope_cache(seq_len, head_dim, device, base=10000.0):
    """Precompute cos and sin angles for RoPE (Day 6)."""
    half = head_dim // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    positions = torch.arange(seq_len, device=device).float()
    angles = torch.outer(positions, freqs)  # (seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """Rotate pairs of numbers in Q or K by position angle (V stays untouched)."""
    # x shape: (batch, heads, seq_len, head_dim)
    seq_len = x.size(2)
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rotated_1 = x1 * cos - x2 * sin
    rotated_2 = x1 * sin + x2 * cos
    return torch.stack((rotated_1, rotated_2), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    """Grouped-Query Attention (6 Q heads sharing 2 KV heads = 3:1 GQA) + RoPE."""

    def __init__(self, d_model=384, n_heads=6, n_kv_heads=2):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_repeat = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin):
        batch, seq_len, d_model = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Rotate Q and K with RoPE; leave V untouched
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Share each KV head across 3 Q heads
        k = k.repeat_interleave(self.kv_repeat, dim=1)
        v = v.repeat_interleave(self.kv_repeat, dim=1)

        # Parallel causal attention (each token can only see earlier tokens)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.o_proj(out)


class MLP(nn.Module):
    """Feed-Forward Network: expands 384 -> 1536 -> 384 to learn patterns & facts."""

    def __init__(self, d_model=384, hidden_dim=1536):
        super().__init__()
        self.up = nn.Linear(d_model, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class TransformerBlock(nn.Module):
    """One round of thinking: RMSNorm -> Attention -> + Highway -> RMSNorm -> MLP -> + Highway."""

    def __init__(self, d_model=384, n_heads=6, n_kv_heads=2, mlp_hidden=1536):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GQAAttention(d_model, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLP(d_model, mlp_hidden)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)  # Residual Highway #1
        x = x + self.mlp(self.norm2(x))             # Residual Highway #2
        return x


class TinyGPT(nn.Module):
    """~28.7M-parameter GPT built from scratch."""

    def __init__(
        self,
        vocab_size=50257,
        d_model=384,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        mlp_hidden=1536,
        max_seq_len=256,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.head_dim = d_model // n_heads

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, n_kv_heads, mlp_hidden) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share the exact same table for input embeddings and next-word scores
        self.lm_head.weight = self.tok_emb.weight

        # 100% random initialization (small numbers near 0)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        _, seq_len = idx.shape
        x = self.tok_emb(idx)
        cos, sin = build_rope_cache(seq_len, self.head_dim, idx.device)

        for block in self.blocks:
            x = block(x, cos, sin)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=50, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)
        self.train()
        return idx


# =============================================================================
# 2. Learning Rate Schedule: Linear Warmup + Cosine Decay
# =============================================================================

def get_lr(step, warmup_steps, total_steps, max_lr, min_lr):
    """
    1. Warmup (step < warmup_steps): ramp linearly from near 0 up to max_lr.
    2. Cosine Decay (step >= warmup_steps): glide smoothly from max_lr down to min_lr.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_factor * (max_lr - min_lr)


# =============================================================================
# 3. Data Loader: Stream Fresh TinyStories Tokens (~16.4M tokens)
# =============================================================================

def load_tinystories_tokens(target_tokens=16_500_000):
    """Stream TinyStories and tokenize with GPT-2's fixed 50,257-word dictionary."""
    import subprocess
    import sys

    for pkg in ("datasets", "tiktoken"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token  # 50256 = <|endoftext|>

    print(f"Streaming TinyStories until we collect {target_tokens:,} fresh tokens...")
    t0 = time.time()
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    token_list = []
    story_count = 0
    for row in ds:
        ids = enc.encode_ordinary(row["text"])
        ids.append(eot)
        token_list.extend(ids)
        story_count += 1
        if len(token_list) >= target_tokens:
            break

    tokens = torch.tensor(token_list[:target_tokens], dtype=torch.int32)
    print(f"Loaded {story_count:,} stories -> {len(tokens):,} tokens in {time.time() - t0:.1f}s\n")
    return tokens, enc


def get_batch(tokens, step, batch_size, seq_len, device):
    """Slice fresh non-overlapping chunks so every step sees brand-new stories."""
    tokens_per_step = batch_size * seq_len
    start = (step * tokens_per_step) % (len(tokens) - tokens_per_step - 1)
    chunk = tokens[start : start + tokens_per_step + 1].long()
    x = chunk[:-1].view(batch_size, seq_len).to(device)
    y = chunk[1:].view(batch_size, seq_len).to(device)
    return x, y


def sample_text(model, enc, prompt, device, max_new_tokens=50):
    ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)
    return enc.decode(out[0].tolist()).replace("\n", " ")


def print_param_breakdown(model):
    emb = model.tok_emb.weight.numel()
    attn = sum(p.numel() for b in model.blocks for p in b.attn.parameters())
    mlp = sum(p.numel() for b in model.blocks for p in b.mlp.parameters())
    norm = sum(p.numel() for b in model.blocks for p in list(b.norm1.parameters()) + list(b.norm2.parameters()))
    norm += sum(p.numel() for p in model.final_norm.parameters())
    total = emb + attn + mlp + norm
    print("Tiny GPT Parameter Breakdown (tied embeddings counted once):")
    print(f"  Embeddings (50,257 x 384): {emb / 1e6:5.2f}M ({100 * emb / total:4.1f}%)")
    print(f"  6x GQA Attention:          {attn / 1e6:5.2f}M ({100 * attn / total:4.1f}%)")
    print(f"  6x Feed-Forward MLP:       {mlp / 1e6:5.2f}M ({100 * mlp / total:4.1f}%)")
    print(f"  RMSNorm scales:            {norm / 1e6:5.4f}M")
    print(f"  TOTAL:                     {total / 1e6:5.2f}M parameters\n")


# =============================================================================
# 4. Training Loop
# =============================================================================

def train_run(
    name,
    tokens,
    enc,
    device,
    total_steps=1000,
    batch_size=64,
    seq_len=256,
    max_lr=1e-3,
    min_lr=1e-4,
    warmup_steps=100,
    grad_clip=1.0,
    log_every=50,
    sample_steps=(0, 250, 500, 1000),
):
    print("=" * 72)
    print(f"RUN: {name}")
    print(
        f"steps={total_steps} | batch={batch_size}x{seq_len} ({batch_size * seq_len:,} tok/step) | "
        f"max_lr={max_lr} | warmup={warmup_steps} | grad_clip={grad_clip}"
    )
    print("=" * 72)

    torch.manual_seed(42)
    model = TinyGPT(max_seq_len=seq_len).to(device)
    if name.startswith("Healthy"):
        print_param_breakdown(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    history = {"steps": [], "losses": [], "lrs": []}
    prompt = "Once upon a time"

    if 0 in sample_steps:
        print(f'[Step    0 sample] "{sample_text(model, enc, prompt, device)}"\n')

    t_start = time.time()
    for step in range(total_steps):
        lr = get_lr(step, warmup_steps, total_steps, max_lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(tokens, step, batch_size, seq_len, device)
        optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)

        loss_val = loss.item()
        history["steps"].append(step + 1)
        history["losses"].append(loss_val)
        history["lrs"].append(lr)

        if math.isnan(loss_val) or math.isinf(loss_val):
            print(f"Step {step + 1:4d} | LOSS EXPLODED TO {loss_val}! Stopping run.")
            break

        loss.backward()
        if grad_clip is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
        else:
            grad_norm = math.sqrt(
                sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None)
            )
        optimizer.step()

        if (step + 1) % log_every == 0 or step == 0:
            elapsed = time.time() - t_start
            tok_per_sec = ((step + 1) * batch_size * seq_len) / max(elapsed, 1e-6)
            print(
                f"Step {step + 1:4d}/{total_steps} | loss: {loss_val:6.3f} | "
                f"lr: {lr:.6f} | grad_norm: {grad_norm:6.2f} | {tok_per_sec:,.0f} tok/s"
            )

        if (step + 1) in sample_steps:
            print(f'\n[Step {step + 1:4d} sample] "{sample_text(model, enc, prompt, device)}"\n')

    print(f"Finished {name} in {time.time() - t_start:.1f}s\n")
    return history


def plot_results(healthy, broken, out_path="pretrain_loss_curve.png"):
    """Save a crisp white-background comparison chart of loss and LR schedule."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="white")

    # Left: Training Loss (Healthy vs Broken)
    ax1.set_facecolor("white")
    ax1.plot(healthy["steps"], healthy["losses"], color="#0f766e", linewidth=2, label="Healthy (Warmup + Cosine + Clip)")
    ax1.plot(broken["steps"], broken["losses"], color="#dc2626", linewidth=2, linestyle="--", label="Broken (50x LR, No Warmup/Clip)")
    ax1.axhline(10.82, color="#64748b", linestyle=":", linewidth=1.2, label="Random guessing (10.82)")
    ax1.set_title("Training Loss: Healthy vs. Exploding", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Cross-Entropy Loss (lower = better)")
    ax1.set_ylim(0, min(25, max(12, max(l for l in broken["losses"] if math.isfinite(l)) * 1.1)))
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=9)

    # Right: Healthy Learning Rate Schedule
    ax2.set_facecolor("white")
    ax2.plot(healthy["steps"], healthy["lrs"], color="#2563eb", linewidth=2.2)
    ax2.set_title("Learning Rate Schedule (Warmup + Cosine Decay)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Learning Rate")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor="white")
    print(f"Saved chart -> {out_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    tokens, enc = load_tinystories_tokens(target_tokens=16_500_000)

    # Experiment 1: Healthy pretraining (100% random -> readable English)
    healthy = train_run(
        name="Healthy Run (AdamW + Warmup + Cosine + Grad Clip)",
        tokens=tokens,
        enc=enc,
        device=device,
        total_steps=1000,
        batch_size=64,
        seq_len=256,
        max_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=100,
        grad_clip=1.0,
        log_every=50,
        sample_steps=(0, 250, 500, 1000),
    )

    # Experiment 2: Break it on purpose (50x LR, no warmup, no clipping)
    broken = train_run(
        name="Broken Run (50x LR, No Warmup, No Clipping)",
        tokens=tokens,
        enc=enc,
        device=device,
        total_steps=100,
        batch_size=64,
        seq_len=256,
        max_lr=5e-2,
        min_lr=5e-2,
        warmup_steps=0,
        grad_clip=None,
        log_every=10,
        sample_steps=(100,),
    )

    plot_results(healthy, broken)


if __name__ == "__main__":
    main()
