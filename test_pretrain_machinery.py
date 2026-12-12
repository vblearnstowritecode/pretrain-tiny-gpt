"""
Unit tests for Day 7 Pretraining Machinery — runs locally on CPU in ~1 second!

Verifies every hand-worked example from our Teach Mode session:
  1. Adam update: weight=10.0, lr=0.1, grad=12.0, old Box 1=2.0, old Box 2=24.0 -> 9.95
  2. RMSNorm: [10.0, 70.0] -> RMS=50.0 -> [0.2, 1.4]
  3. Gradient Clipping (ceiling 1.0):
       - Calm batch [0.3, 0.4] (size 0.5) -> untouched
       - Freak spike [3.0, 4.0] (size 5.0) -> clipped to [0.6, 0.8]
  4. LR Schedule (Warmup + Cosine Decay):
       - Linear ramp up during warmup (steps 0..99)
       - Smooth cosine curve down (gentle top, steep middle, gentle landing)
  5. (If PyTorch is installed) TinyGPT exact param count (~28.7M) & Step-0 random loss (~10.82)
"""

import math


def get_lr(step, warmup_steps, total_steps, max_lr, min_lr):
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_factor * (max_lr - min_lr)


def rms_norm_1d(vec):
    rms = math.sqrt(sum(v * v for v in vec) / len(vec))
    return [v / rms for v in vec], rms


def clip_grads(grads, max_norm=1.0):
    total_norm = math.sqrt(sum(g * g for g in grads))
    if total_norm <= max_norm:
        return list(grads), total_norm
    scale = max_norm / total_norm
    return [g * scale for g in grads], total_norm


def adam_step(weight, grad, box1, box2, lr=0.1, beta1=0.9, beta2=0.9):
    new_box1 = beta1 * box1 + (1 - beta1) * grad
    new_box2 = beta2 * box2 + (1 - beta2) * (grad * grad)
    new_weight = weight - lr * (new_box1 / math.sqrt(new_box2))
    return new_weight, new_box1, new_box2


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    # 1. Exact hand-worked Adam trace (Parts 1-4)
    w, b1, b2 = adam_step(weight=10.0, grad=12.0, box1=2.0, box2=24.0, lr=0.1)
    tests.append(run_test(f"Adam Box 1 = 3.0 (got {b1:.2f})", math.isclose(b1, 3.0, abs_tol=1e-6)))
    tests.append(run_test(f"Adam Box 2 = 36.0 (got {b2:.2f})", math.isclose(b2, 36.0, abs_tol=1e-6)))
    tests.append(run_test(f"Adam new weight = 9.95 (got {w:.4f})", math.isclose(w, 9.95, abs_tol=1e-6)))

    # 2. Exact hand-worked RMSNorm trace ([10, 70] -> [0.2, 1.4])
    normed, rms = rms_norm_1d([10.0, 70.0])
    tests.append(run_test(f"RMSNorm RMS = 50.0 (got {rms:.2f})", math.isclose(rms, 50.0, abs_tol=1e-6)))
    tests.append(
        run_test(
            f"RMSNorm [10, 70] -> [0.2, 1.4] (got {[round(v, 2) for v in normed]})",
            math.isclose(normed[0], 0.2, abs_tol=1e-6) and math.isclose(normed[1], 1.4, abs_tol=1e-6),
        )
    )

    # 3. Exact hand-worked Gradient Clipping (calm untouched, spike clipped)
    calm_out, calm_norm = clip_grads([0.3, 0.4], max_norm=1.0)
    spike_out, spike_norm = clip_grads([3.0, 4.0], max_norm=1.0)
    tests.append(
        run_test(
            f"Calm batch [0.3, 0.4] (norm {calm_norm:.1f}) untouched",
            calm_out == [0.3, 0.4],
        )
    )
    tests.append(
        run_test(
            f"Spike batch [3.0, 4.0] (norm {spike_norm:.1f}) -> [0.6, 0.8]",
            math.isclose(spike_out[0], 0.6, abs_tol=1e-6) and math.isclose(spike_out[1], 0.8, abs_tol=1e-6),
        )
    )

    # 4. Warmup + Cosine Decay shape
    lr_start = get_lr(0, warmup_steps=100, total_steps=1000, max_lr=1e-3, min_lr=1e-4)
    lr_peak = get_lr(99, warmup_steps=100, total_steps=1000, max_lr=1e-3, min_lr=1e-4)
    lr_mid = get_lr(550, warmup_steps=100, total_steps=1000, max_lr=1e-3, min_lr=1e-4)
    lr_end = get_lr(1000, warmup_steps=100, total_steps=1000, max_lr=1e-3, min_lr=1e-4)
    tests.append(
        run_test(
            f"Warmup ramps 0.00001 -> 0.001 (got {lr_start:.5f} -> {lr_peak:.5f})",
            math.isclose(lr_start, 1e-5, abs_tol=1e-9) and math.isclose(lr_peak, 1e-3, abs_tol=1e-9),
        )
    )
    tests.append(
        run_test(
            f"Cosine decays 0.001 -> 0.00055 -> 0.0001 (got {lr_mid:.5f} -> {lr_end:.5f})",
            math.isclose(lr_mid, 5.5e-4, abs_tol=1e-6) and math.isclose(lr_end, 1e-4, abs_tol=1e-9),
        )
    )

    # 5. Optional PyTorch smoke test if torch is installed locally
    try:
        import importlib.util
        import torch

        spec = importlib.util.spec_from_file_location("pretrain", "train_tiny_gpt.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        torch.manual_seed(0)
        model = mod.TinyGPT(max_seq_len=32)
        unique_params = sum(p.numel() for p in set(model.parameters()))
        tests.append(
            run_test(
                f"TinyGPT param count ~28.7M (got {unique_params / 1e6:.2f}M)",
                28_000_000 < unique_params < 29_500_000,
            )
        )
        x = torch.randint(0, 50257, (2, 16))
        y = torch.randint(0, 50257, (2, 16))
        _, loss = model(x, y)
        tests.append(
            run_test(
                f"Step-0 random loss ~10.82 (got {loss.item():.2f})",
                10.3 < loss.item() < 11.4,
            )
        )
    except ImportError:
        print("[SKIP] PyTorch not installed locally — run 09_pretrain_tiny_gpt.py on Colab A100.")

    print(f"\nResult: {sum(tests)}/{len(tests)} passed.")
    assert all(tests), "Some tests failed!"


if __name__ == "__main__":
    main()
