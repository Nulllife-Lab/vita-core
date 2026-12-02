"""Stage 2D Benchmark: Reptile Meta-Learned System-1/2 Prior on Held-Out Official ARC-AGI Evaluation.

Strict zero-leakage split:
  - Meta-train ONLY on official ARC-AGI `training` tasks (with color-permutation augmentation).
  - Evaluate Cold Random Init vs. Meta-Learned Prior θ_meta on 80 strictly held-out
    official ARC-AGI `evaluation` tasks across:
      1. Full few-shot adaptation speed curve (0, 5, 15, 40, 100 gradient steps)
      2. 1-Shot generalization (ONLY 1 training example per held-out evaluation task!)
  - Dissect θ_meta's learned 14-dim color-equivariant prior & W1 sense-group energy!

Saves:
  - data/meta_prior_arc.npz
  - outputs/13_stage2d_meta_prior.png
  - outputs/13_stage2d_meta_prior_summary.json
"""

from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.foundations.arc_agi_hybrid import ARCSystem2NeuralCore, ARCObs, onehot_grid, softmax
from src.foundations.meta_prior import (
    MetaPriorWeights,
    adapt_core_steps,
    load_arc_same_size_split,
    meta_train_reptile,
    precompute_task_tensors,
)


EQUIV_NAMES = [
    "self_cur", "self_inp", "mir_lr", "mir_tb", "rot180", "transp", "periodic",
    "ray_card", "ray_diag", "row_x_col", "sum4_nbr", "sum8_nbr", "above", "below",
]

W1_GROUPS = [
    ("Self (cur+inp)", 0, 20),
    ("Neighbors (sum4/8+UDLR)", 20, 80),
    ("Cardinal Rays", 80, 120),
    ("Ray Align+RxC", 120, 150),
    ("Object Morphogens", 150, 160),
    ("Enclosure", 160, 162),
    ("Symmetry+Periodic", 162, 192),
    ("Coords/Borders", 192, 198),
]


def evaluate_init_curve(
    eval_tasks: list[dict],
    prior: MetaPriorWeights | None,
    step_budgets: list[int],
    one_shot: bool = False,
) -> dict:
    """Evaluate Cold (prior=None) or Meta-Prior across adaptation step budgets on held-out eval tasks."""
    rng = np.random.default_rng(123)
    # Precompute tensors once per eval task
    precomp = []
    for t in eval_tasks:
        tr_sub = t["train"][:1] if one_shot else t["train"]
        Xd, Xe, Y = precompute_task_tensors(tr_sub, rng)
        # Precompute test inputs
        test_obs = [(ARCObs(x, onehot_grid(x)), y) for x, y in t["test"]]
        precomp.append((t["id"], Xd, Xe, Y, test_obs))

    curve = {}
    for steps in step_budgets:
        pix_accs, ce_losses, exact_cnt, times_ms = [], [], 0, []
        for tid, Xd, Xe, Y, test_obs in precomp:
            core = ARCSystem2NeuralCore(hidden_dim=64, damping=0.85, seed=7)
            if prior is not None:
                prior.apply_to(core)

            t0 = time.perf_counter()
            if steps > 0:
                adapt_core_steps(core, Xd, Xe, Y, steps=steps, lr=8e-3, wd=2e-3, seed=42)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            all_exact = True
            t_pix, t_ce = [], []
            for obs, gt in test_obs:
                probs = core.system1_propose(obs)
                pred = np.argmax(probs, axis=-1)
                t_pix.append(float(np.mean(pred == gt)))
                gt_oh = onehot_grid(gt)
                t_ce.append(float(-np.mean(np.sum(gt_oh * np.log(probs + 1e-8), axis=-1))))
                if not np.array_equal(pred, gt):
                    all_exact = False
            pix_accs.append(float(np.mean(t_pix)))
            ce_losses.append(float(np.mean(t_ce)))
            exact_cnt += int(all_exact)

        curve[str(steps)] = {
            "pixel_acc": float(np.mean(pix_accs)),
            "test_ce": float(np.mean(ce_losses)),
            "exact_count": exact_cnt,
            "exact_rate": exact_cnt / len(eval_tasks),
            "mean_ms": float(np.mean(times_ms)),
        }
    return curve


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("=" * 84)
    print("STAGE 2D: META-LEARNED SYSTEM-1/2 PRIOR (REPTILE, ZERO EVAL LEAKAGE)")
    print("=" * 84)
    t0 = time.perf_counter()
    prior, meta_hist = meta_train_reptile(
        n_meta_iters=140,
        meta_batch=6,
        inner_steps=25,
        inner_lr=8e-3,
        outer_lr=0.25,
        hidden_dim=64,
        seed=2026,
    )
    meta_s = time.perf_counter() - t0
    prior_path = Path("data/meta_prior_arc.npz")
    prior.save(prior_path)
    print(f"Saved meta-learned prior ({prior_path.stat().st_size/1024:.1f} KB) in {meta_s:.1f}s -> {prior_path}")

    # Dissect what θ_meta actually learned!
    print("\n=== Dissection of Meta-Learned Color-Equivariant Prior (w_eq) ===")
    for name, val in zip(EQUIV_NAMES, prior.w_eq):
        print(f"  {name:12s}: {val:+.3f}")

    # W1 per-feature mean squared weight by sense group
    cold_ref = ARCSystem2NeuralCore(hidden_dim=64, seed=7)
    group_ratios = []
    print("\n=== Dissection of Meta-Learned W1 Attention (Mean Squared Weight per Feature) ===")
    for gname, s_i, e_i in W1_GROUPS:
        meta_e = float(np.mean(prior.w1[s_i:e_i] ** 2))
        cold_e = float(np.mean(cold_ref.w1[s_i:e_i] ** 2))
        group_ratios.append((gname, meta_e, cold_e))
        print(f"  {gname:24s}: meta={meta_e:.5f} vs cold={cold_e:.5f} ({meta_e/cold_e:.2f}x)")

    # Load 80 strictly held-out official ARC-AGI EVALUATION tasks!
    eval_tasks = load_arc_same_size_split("evaluation", limit=80)
    print(f"\n=== Controlled Benchmark on {len(eval_tasks)} Strictly Held-Out Official ARC-AGI Evaluation Tasks ===")

    budgets = [0, 5, 15, 40, 100]
    cold_full = evaluate_init_curve(eval_tasks, prior=None, step_budgets=budgets, one_shot=False)
    meta_full = evaluate_init_curve(eval_tasks, prior=prior, step_budgets=budgets, one_shot=False)

    print("\n  [A] Full Few-Shot Adaptation Speed Curve (Held-Out Official ARC-AGI Eval):")
    print(f"  {'Steps':>5s} | {'Cold Pix%':>9s} {'Cold CE':>8s} {'Cold Ex':>7s} | {'Meta Pix%':>9s} {'Meta CE':>8s} {'Meta Ex':>7s} | {'ΔPix':>7s} {'Time':>6s}")
    for b in budgets:
        c, m = cold_full[str(b)], meta_full[str(b)]
        print(
            f"  {b:5d} | {100*c['pixel_acc']:8.2f}% {c['test_ce']:8.3f} {c['exact_count']:7d} | "
            f"{100*m['pixel_acc']:8.2f}% {m['test_ce']:8.3f} {m['exact_count']:7d} | "
            f"{100*(m['pixel_acc']-c['pixel_acc']):+6.2f}% {m['mean_ms']:5.1f}ms"
        )

    budgets_1s = [0, 5, 15, 40]
    cold_1s = evaluate_init_curve(eval_tasks, prior=None, step_budgets=budgets_1s, one_shot=True)
    meta_1s = evaluate_init_curve(eval_tasks, prior=prior, step_budgets=budgets_1s, one_shot=True)

    print("\n  [B] Ultra-Low-Shot (1-Shot ONLY!) on Held-Out Official ARC-AGI Eval:")
    print(f"  {'Steps':>5s} | {'Cold Pix%':>9s} {'Cold CE':>8s} | {'Meta Pix%':>9s} {'Meta CE':>8s} | {'ΔPix':>7s} {'ΔCE':>8s}")
    for b in budgets_1s:
        c, m = cold_1s[str(b)], meta_1s[str(b)]
        print(
            f"  {b:5d} | {100*c['pixel_acc']:8.2f}% {c['test_ce']:8.3f} | "
            f"{100*m['pixel_acc']:8.2f}% {m['test_ce']:8.3f} | "
            f"{100*(m['pixel_acc']-c['pixel_acc']):+6.2f}% {m['test_ce']-c['test_ce']:+8.3f}"
        )

    # --- Plot 4-Panel Stage 2D Dashboard ---
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))

    # (0,0) Full Few-Shot Adaptation Speed Curve (Pixel Acc)
    axes[0, 0].plot(budgets, [100 * cold_full[str(b)]["pixel_acc"] for b in budgets], "o--", color="#E45756", lw=2, label="Cold Random Init")
    axes[0, 0].plot(budgets, [100 * meta_full[str(b)]["pixel_acc"] for b in budgets], "s-", color="#54A24B", lw=2.5, label="Meta-Learned Prior θ_meta")
    axes[0, 0].set_xlabel("Inner Adaptation Gradient Steps")
    axes[0, 0].set_ylabel("Held-Out Eval Pixel Accuracy (%)")
    axes[0, 0].set_title("Few-Shot Adaptation Speed (80 Held-Out Official ARC Eval Tasks)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # (0,1) 1-Shot Generalization (Test Cross-Entropy & Pixel Acc)
    axes[0, 1].plot(budgets_1s, [100 * cold_1s[str(b)]["pixel_acc"] for b in budgets_1s], "o--", color="#E45756", lw=2, label="Cold Random Init (1-Shot)")
    axes[0, 1].plot(budgets_1s, [100 * meta_1s[str(b)]["pixel_acc"] for b in budgets_1s], "s-", color="#4C78A8", lw=2.5, label="Meta-Learned Prior (1-Shot)")
    axes[0, 1].set_xlabel("Inner Adaptation Gradient Steps")
    axes[0, 1].set_ylabel("Held-Out Eval Pixel Accuracy (%)")
    axes[0, 1].set_title("1-Shot Generalization (ONLY 1 Example per Held-Out Eval Task!)")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # (1,0) Dissected 14-Dim Meta-Learned Color-Equivariant Prior w_eq
    colors_eq = ["#54A24B" if v >= 0 else "#E45756" for v in prior.w_eq]
    axes[1, 0].barh(EQUIV_NAMES, prior.w_eq, color=colors_eq)
    axes[1, 0].axvline(0, color="black", lw=0.8)
    axes[1, 0].set_xlabel("Meta-Learned Weight w_eq")
    axes[1, 0].set_title("Dissected Meta-Prior: 14 Color-Equivariant Channels")
    axes[1, 0].grid(alpha=0.25, axis="x")

    # (1,1) Dissected W1 Sense-Group Energy (Meta vs Cold)
    gnames = [g[0] for g in group_ratios]
    ratios = [g[1] / g[2] for g in group_ratios]
    axes[1, 1].barh(gnames, ratios, color="#F58518")
    axes[1, 1].axvline(1.0, color="gray", ls="--", lw=1, label="Cold Init = 1.0x")
    axes[1, 1].set_xlabel("Relative W1 Weight Energy vs. Cold Random Init")
    axes[1, 1].set_title("Where Meta-Learning Concentrated Visual Attention (W1)")
    axes[1, 1].legend(fontsize=8.5)
    axes[1, 1].grid(alpha=0.25, axis="x")

    plt.suptitle("Stage 2D — Reptile Meta-Learned System-1/2 Prior (Trained ONLY on ARC Train, Tested on Held-Out Eval)", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(out_dir / "13_stage2d_meta_prior.png", dpi=150)
    plt.close()

    summary = {
        "meta_train_seconds": meta_s,
        "meta_loss_start": meta_hist[0],
        "meta_loss_end": meta_hist[-1],
        "w_eq": {n: float(v) for n, v in zip(EQUIV_NAMES, prior.w_eq)},
        "w1_group_ratios": {g[0]: g[1] / g[2] for g in group_ratios},
        "eval_full_fewshot": {"cold": cold_full, "meta": meta_full},
        "eval_one_shot": {"cold": cold_1s, "meta": meta_1s},
    }
    (out_dir / "13_stage2d_meta_prior_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved outputs/13_stage2d_meta_prior.png and outputs/13_stage2d_meta_prior_summary.json")


if __name__ == "__main__":
    main()
