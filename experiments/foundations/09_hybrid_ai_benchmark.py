"""Prototype B Benchmark: Optimized Hybrid AI on 6 Unknown Visual World-Model Tasks.

Each task gives ONLY 3 (input, output) example grids — zero task-specific code!
Compares 3 systems head-to-head on unseen test grids:
  1. Baseline 1 (raw_3x3):        Pure local 3x3 neural MLP, 1 step (no known senses, no S2)
  2. Baseline 2 (hybrid_s1_only): Known universal senses + few-shot neural core, 1 step only
  3. Full Hybrid AI (hybrid_full):Known universal senses + few-shot neural core + contractive
                                  wound-triggered sparse System 2!

Also tests LIVE SHOCK REPAIR on every task:
  - Corrupt/erase a 4x4 patch (or drop a new falling block in gravity!) on a solved test grid
    and watch the wound sensor localize and heal it via sparse System 2.
"""

from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.foundations.arc_tasks import build_benchmark_suite
from src.foundations.cognitive_engine import MorphogeneticCognitiveEngine
from src.foundations.hybrid_visual_core import HybridVisualKnowledgeCore, VisualObs, _onehot_grid


# Standard crisp ARC-style 10-color palette (0 = dark slate background)
ARC_COLORS = [
    "#111318",  # 0: empty background
    "#2563EB",  # 1: blue
    "#DC2626",  # 2: red
    "#16A34A",  # 3: green
    "#FACC15",  # 4: yellow
    "#9CA3AF",  # 5: gray platform
    "#D946EF",  # 6: magenta beacon
    "#F97316",  # 7: orange falling block
    "#06B6D4",  # 8: cyan laser beam
    "#7C3AED",  # 9: purple
]
ARC_CMAP = ListedColormap(ARC_COLORS)


def draw_grid(ax, grid: np.ndarray, title: str = "") -> None:
    ax.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9, interpolation="nearest")
    H, W = grid.shape
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="#272A34", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if title:
        ax.set_title(title, fontsize=8.5)


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    suite = build_benchmark_suite(n_train=3, n_test=8, size=12, seed=2026)
    modes = ["raw_3x3", "hybrid_s1_only", "hybrid_full"]

    all_results = []
    visual_demos = []
    shock_demos = []

    print("=" * 92)
    print("PROTOTYPE B: OPTIMIZED HYBRID AI (Known Universal Engine + 3-Shot Learned Knowledge Core)")
    print("=" * 92)
    print(f"{'Task':18s} | {'Raw 3x3':>12s} | {'Hybrid S1':>12s} | {'Hybrid S1+S2':>14s} | {'Adapt':>7s} | {'S2 Steps':>8s} | {'Sparse':>7s} | {'ShockHeal':>9s}")
    print("-" * 92)

    for task in suite:
        mode_metrics = {}
        full_core = None
        full_engine = None
        sample_preds = {}

        for mode in modes:
            t0 = time.perf_counter()
            core = HybridVisualKnowledgeCore(name=task.name, mode=mode, hidden_dim=64, damping=0.9, seed=7)
            core.fit_few_shot(task.train_pairs, epochs=180, seed=42)
            adapt_ms = (time.perf_counter() - t0) * 1000.0
            engine = MorphogeneticCognitiveEngine(core, max_s2_steps=20, plateau_window=4, plateau_eps=1e-3)

            pix_accs, exact_ok, steps_l, sparse_l = [], 0, [], []
            for i, (inp, gt) in enumerate(task.test_pairs):
                obs = VisualObs(inp, _onehot_grid(inp))
                tr = engine.solve(obs)
                pred = core.readout_grid(tr.final_state)
                pix_accs.append(float(np.mean(pred == gt)))
                exact_ok += int(np.array_equal(pred, gt))
                steps_l.append(tr.s2_steps)
                sparse_l.append(tr.sparse_compute_ratio)
                if i == 0:
                    sample_preds[mode] = (inp, gt, pred, tr)

            n = len(task.test_pairs)
            mode_metrics[mode] = {
                "pixel_acc": float(np.mean(pix_accs)),
                "exact_acc": exact_ok / n,
                "adapt_ms": adapt_ms,
                "n_params": core.n_params,
                "mean_s2_steps": float(np.mean(steps_l)),
                "mean_sparse": float(np.mean(sparse_l)),
            }
            if mode == "hybrid_full":
                full_core = core
                full_engine = engine

        # Live Occlusion / Shock Healing Test on hybrid_full!
        rng_sh = np.random.default_rng(123)
        shock_exact = 0
        shock_pix = []
        shock_sparse = []
        demo_sh = None
        for i, (inp, gt) in enumerate(task.test_pairs):
            obs = VisualObs(inp, _onehot_grid(inp))
            tr_clean = full_engine.solve(obs)
            solved_grid = full_core.readout_grid(tr_clean.final_state)

            # Inject a live 4x4 erasure/corruption shock into the solved output!
            shocked_grid = solved_grid.copy()
            if full_core.is_multistep_transport:
                # For gravity: drop 2 brand-new orange blocks at the top of the solved world!
                new_gt = solved_grid.copy()
                placed = 0
                for x in range(2, 10, 3):
                    if shocked_grid[0, x] == 0 and placed < 2:
                        shocked_grid[0, x] = 7
                        new_gt[0, x] = 7
                        placed += 1
                # Compute exact new gravity equilibrium
                moved = True
                while moved:
                    moved = False
                    for y in range(10, -1, -1):
                        for x in range(12):
                            if new_gt[y, x] == 7 and new_gt[y + 1, x] == 0:
                                new_gt[y + 1, x] = 7
                                new_gt[y, x] = 0
                                moved = True
                target_after_shock = new_gt
            else:
                # Erase a central 4x4 patch of the solved output!
                shocked_grid[4:8, 4:8] = 0
                target_after_shock = gt

            shocked_state = _onehot_grid(shocked_grid)
            w_sh = full_core.compute_wound(shocked_state, obs)
            tr_sh = full_engine.repair_after_shock(shocked_state, obs)
            healed_grid = full_core.readout_grid(tr_sh.final_state)
            shock_pix.append(float(np.mean(healed_grid == target_after_shock)))
            shock_exact += int(np.array_equal(healed_grid, target_after_shock))
            shock_sparse.append(tr_sh.sparse_compute_ratio)
            if i == 0:
                demo_sh = (task.name, solved_grid, shocked_grid, w_sh, healed_grid, target_after_shock, tr_sh)

        sh_res = {
            "pixel_acc": float(np.mean(shock_pix)),
            "exact_acc": shock_exact / len(task.test_pairs),
            "mean_sparse": float(np.mean(shock_sparse)),
        }
        m_raw = mode_metrics["raw_3x3"]
        m_s1 = mode_metrics["hybrid_s1_only"]
        m_full = mode_metrics["hybrid_full"]
        print(
            f"{task.name:18s} | {100*m_raw['exact_acc']:4.0f}% ({100*m_raw['pixel_acc']:4.1f}) "
            f"| {100*m_s1['exact_acc']:4.0f}% ({100*m_s1['pixel_acc']:4.1f}) "
            f"| {100*m_full['exact_acc']:4.0f}% ({100*m_full['pixel_acc']:5.1f}) "
            f"| {m_full['adapt_ms']:5.0f}ms | {m_full['mean_s2_steps']:8.1f} "
            f"| {100*m_full['mean_sparse']:6.1f}% | {100*sh_res['exact_acc']:4.0f}% ({100*sh_res['pixel_acc']:4.1f})"
        )

        all_results.append({"task": task.name, "category": task.category, "modes": mode_metrics, "shock": sh_res})
        visual_demos.append((task.name, task.category, sample_preds))
        shock_demos.append(demo_sh)

    # Overall mean summary
    print("-" * 92)
    for m_key, label in [("raw_3x3", "Raw 3x3 Baseline"), ("hybrid_s1_only", "Hybrid System 1 Only"), ("hybrid_full", "Full Hybrid (S1 + Sparse S2)")]:
        ex_m = float(np.mean([r["modes"][m_key]["exact_acc"] for r in all_results]))
        px_m = float(np.mean([r["modes"][m_key]["pixel_acc"] for r in all_results]))
        print(f"  MEAN {label:28s}: Exact Grid = {100*ex_m:5.1f}% | Pixel Acc = {100*px_m:5.1f}%")
    sh_ex_m = float(np.mean([r["shock"]["exact_acc"] for r in all_results]))
    sh_px_m = float(np.mean([r["shock"]["pixel_acc"] for r in all_results]))
    sh_sp_m = float(np.mean([r["shock"]["mean_sparse"] for r in all_results]))
    print(f"  MEAN Live Shock Healing           : Exact Grid = {100*sh_ex_m:5.1f}% | Pixel Acc = {100*sh_px_m:5.1f}% | Sparse = {100*sh_sp_m:4.1f}%")

    # --- Figure 1: Visual 6-Task Gallery (Input -> Raw 3x3 -> Hybrid S1 -> Wound -> Hybrid S1+S2 -> Ground Truth) ---
    fig, axes = plt.subplots(len(visual_demos), 6, figsize=(15.5, 2.35 * len(visual_demos)))
    col_headers = [
        "Unseen Test Input",
        "Raw 3×3 Neural\n(No Known Senses)",
        "Hybrid System 1\n(1 Forward Pass)",
        "Learned Wound Map\n(Triggers S2)",
        "Full Hybrid S1+S2\n(Final Healed Grid)",
        "Ground Truth",
    ]
    for r, (tname, cat, sp) in enumerate(visual_demos):
        inp, gt, pred_raw, _ = sp["raw_3x3"]
        _, _, pred_s1, _ = sp["hybrid_s1_only"]
        _, _, pred_full, tr_full = sp["hybrid_full"]

        draw_grid(axes[r, 0], inp, col_headers[0] if r == 0 else "")
        axes[r, 0].set_ylabel(f"{tname}\n({cat})", fontsize=8.5, rotation=0, labelpad=58, va="center")
        draw_grid(axes[r, 1], pred_raw, col_headers[1] if r == 0 else "")
        draw_grid(axes[r, 2], pred_s1, col_headers[2] if r == 0 else "")
        axes[r, 3].imshow(tr_full.s1_wound, cmap="magma", vmin=0, vmax=max(0.5, float(tr_full.s1_wound.max())))
        if r == 0:
            axes[r, 3].set_title(col_headers[3], fontsize=8.5)
        axes[r, 3].set_xticks([])
        axes[r, 3].set_yticks([])
        axes[r, 3].set_xlabel(f"S2={tr_full.s2_steps} stp, {100*tr_full.sparse_compute_ratio:.0f}%", fontsize=7.5)
        draw_grid(axes[r, 4], pred_full, col_headers[4] if r == 0 else "")
        draw_grid(axes[r, 5], gt, col_headers[5] if r == 0 else "")

    plt.suptitle("Prototype B: 3-Shot Unknown Visual Rules — Raw Neural vs. Hybrid S1 vs. Full Hybrid S1+S2", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "09_hybrid_ai_gallery.png", dpi=150)
    plt.close()

    # --- Figure 2: Quantitative Bar Chart + Live Shock Healing Showcase ---
    fig = plt.figure(figsize=(15.5, 7.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0])

    ax_bar = fig.add_subplot(gs[0, :4])
    tnames = [r["task"] for r in all_results]
    xi = np.arange(len(tnames))
    w = 0.25
    ax_bar.bar(xi - w, [100 * r["modes"]["raw_3x3"]["exact_acc"] for r in all_results], width=w, label="Raw 3×3 Baseline", color="#E45756")
    ax_bar.bar(xi, [100 * r["modes"]["hybrid_s1_only"]["exact_acc"] for r in all_results], width=w, label="Hybrid System 1 Only", color="#F58518")
    ax_bar.bar(xi + w, [100 * r["modes"]["hybrid_full"]["exact_acc"] for r in all_results], width=w, label="Full Hybrid (S1 + Sparse S2)", color="#54A24B")
    ax_bar.set_xticks(xi)
    ax_bar.set_xticklabels(tnames, rotation=15, fontsize=8.5)
    ax_bar.set_ylabel("Exact Full-Grid Solve Rate (%)")
    ax_bar.set_ylim(0, 115)
    ax_bar.set_title("3-Shot Generalization on Unseen Test Grids (Exact Full-Grid Accuracy)")
    ax_bar.legend(fontsize=8.5)
    ax_bar.grid(alpha=0.25, axis="y")

    ax_sp = fig.add_subplot(gs[0, 4:])
    ax_sp.barh(xi, [r["modes"]["hybrid_full"]["mean_s2_steps"] for r in all_results], color="#4C78A8")
    ax_sp.set_yticks(xi)
    ax_sp.set_yticklabels(tnames, fontsize=8.5)
    ax_sp.set_xlabel("Mean System 2 Steps (0 = S1 Halt)")
    ax_sp.set_title("Adaptive Compute by Task Complexity")
    ax_sp.grid(alpha=0.25, axis="x")

    # Bottom row: 2 Live Shock Healing visual examples (gravity new-block drop + pattern/cavity 4x4 erasure)
    chosen_shocks = [shock_demos[4], shock_demos[5]]  # gravity_fall & pattern_repair
    for idx_s, (tname, solved_g, shocked_g, w_sh, healed_g, tgt_g, tr_sh) in enumerate(chosen_shocks):
        base_c = idx_s * 3
        ax0 = fig.add_subplot(gs[1, base_c])
        ax1 = fig.add_subplot(gs[1, base_c + 1])
        ax2 = fig.add_subplot(gs[1, base_c + 2])
        draw_grid(ax0, shocked_g, f"{tname}: Live Shock")
        ax1.imshow(w_sh, cmap="magma", vmin=0, vmax=max(0.5, float(w_sh.max())))
        ax1.set_title(f"Shock Wound (S2={tr_sh.s2_steps} stp)", fontsize=8.5)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ok_txt = "EXACT" if np.array_equal(healed_g, tgt_g) else f"{100*np.mean(healed_g==tgt_g):.0f}%"
        draw_grid(ax2, healed_g, f"Sparse S2 Healed ({ok_txt})")

    plt.suptitle("Prototype B: Known Universal Engine + Compact Few-Shot Learned Core — Ablation & Live Repair", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "09_hybrid_ai_summary.png", dpi=150)
    plt.close()

    (out_dir / "09_hybrid_ai_summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved outputs/09_hybrid_ai_gallery.png, outputs/09_hybrid_ai_summary.png, outputs/09_hybrid_ai_summary.json")


if __name__ == "__main__":
    main()
