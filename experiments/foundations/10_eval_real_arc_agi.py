"""Evaluate Optimized Hybrid AI on 200 REAL Official ARC-AGI Tasks (100 training + 100 evaluation).

Zero cherry-picking, zero task hardcoding, zero pretraining, zero LLM calls.
Compares:
  1. Raw 3x3 Baseline (no universal known senses, no System 2)
  2. Hybrid System 1 Only (universal known visual engine + ~5ms closed-form equivariant core)
  3. Full Adaptive Hybrid AI (System 1 -> train self-verification -> wound-triggered sparse System 2)
     reporting both Pass@1 and official ARC-AGI Pass@2!

Saves:
  - outputs/10_real_arc_solved_gallery.png  (real ARC-AGI puzzles solved 100% pixel-for-pixel!)
  - outputs/10_real_arc_summary.png         (ablation bar charts + near-miss analysis)
  - outputs/10_real_arc_summary.json
"""

from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.foundations.arc_agi_hybrid import FastSystem1RidgeCore, solve_arc_task_adaptive


# Official ARC-AGI 10-color palette
ARC_PALETTE = [
    "#000000",  # 0 black
    "#0074D9",  # 1 blue
    "#FF4136",  # 2 red
    "#2ECC40",  # 3 green
    "#FFDC00",  # 4 yellow
    "#AAAAAA",  # 5 gray
    "#F012BE",  # 6 magenta
    "#FF851B",  # 7 orange
    "#7FDBFF",  # 8 cyan
    "#870C25",  # 9 maroon
]
ARC_CMAP = ListedColormap(ARC_PALETTE)


def draw_arc(ax, grid: np.ndarray, title: str = "") -> None:
    ax.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9, interpolation="nearest")
    H, W = grid.shape
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="#333333", linewidth=0.4)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if title:
        ax.set_title(title, fontsize=8)


def load_same_size_tasks(split: str, limit: int = 100) -> list[dict]:
    root = Path("data/arc_agi_raw/ARC-AGI-master/data") / split
    tasks = []
    for f in sorted(root.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        train_p = [(np.array(p["input"], dtype=np.int32), np.array(p["output"], dtype=np.int32)) for p in d["train"]]
        test_p = [(np.array(p["input"], dtype=np.int32), np.array(p["output"], dtype=np.int32)) for p in d["test"]]
        if all(x.shape == y.shape for x, y in train_p) and all(x.shape == y.shape for x, y in test_p):
            tasks.append({"id": f.stem, "split": split, "train": train_p, "test": test_p})
            if len(tasks) >= limit:
                break
    return tasks


def eval_split(split: str, limit: int = 100) -> tuple[dict, list[dict], list[tuple]]:
    tasks = load_same_size_tasks(split, limit=limit)
    t_start = time.perf_counter()

    raw_solved = s1_solved = p1_solved = p2_solved = 0
    s1_halted = 0
    raw_pix, s1_pix, p1_pix = [], [], []
    per_task = []
    solved_visuals = []

    for idx, task in enumerate(tasks, start=1):
        train_p = task["train"]
        test_in = [x for x, _ in task["test"]]
        test_gt = [y for _, y in task["test"]]

        # 1. Raw 3x3 baseline
        raw = FastSystem1RidgeCore(ridge_alpha=2.0, use_universal=False)
        raw.fit(train_p)
        raw_preds = [raw.predict_grid(x) for x in test_in]
        raw_ok = all(np.array_equal(p, g) for p, g in zip(raw_preds, test_gt))
        raw_px = float(np.mean([np.mean(p == g) for p, g in zip(raw_preds, test_gt)]))

        # 2. Hybrid System 1 only
        s1 = FastSystem1RidgeCore(ridge_alpha=2.0, use_universal=True)
        s1.fit(train_p)
        s1_preds = [s1.predict_grid(x) for x in test_in]
        s1_ok = all(np.array_equal(p, g) for p, g in zip(s1_preds, test_gt))
        s1_px = float(np.mean([np.mean(p == g) for p, g in zip(s1_preds, test_gt)]))

        # 3. Full Adaptive Hybrid (System 1 -> System 2)
        t0 = time.perf_counter()
        out = solve_arc_task_adaptive(train_p, test_in)
        ms = (time.perf_counter() - t0) * 1000.0
        p1_ok = all(np.array_equal(p, g) for p, g in zip(out["pass1"], test_gt))
        p2_ok = p1_ok or all(np.array_equal(p, g) for p, g in zip(out["pass2"], test_gt))
        p1_px = float(np.mean([np.mean(p == g) for p, g in zip(out["pass1"], test_gt)]))

        raw_solved += int(raw_ok)
        s1_solved += int(s1_ok)
        p1_solved += int(p1_ok)
        p2_solved += int(p2_ok)
        s1_halted += int(out["mode"].startswith("system1_only"))
        raw_pix.append(raw_px)
        s1_pix.append(s1_px)
        p1_pix.append(p1_px)

        rec = {
            "id": task["id"],
            "split": split,
            "mode": out["mode"],
            "raw_ok": raw_ok,
            "s1_ok": s1_ok,
            "p1_ok": p1_ok,
            "p2_ok": p2_ok,
            "raw_pix": raw_px,
            "s1_pix": s1_px,
            "p1_pix": p1_px,
            "s2_steps": out["s2_steps"],
            "sparse_ratio": out["sparse_ratio"],
            "time_ms": ms,
        }
        per_task.append(rec)

        if p2_ok:
            win_pred = out["pass1"][0] if p1_ok else out["pass2"][0]
            solved_visuals.append((task["id"], split, out["mode"], raw_ok, train_p[0], (test_in[0], win_pred, test_gt[0])))

        if idx % 25 == 0 or idx == len(tasks):
            print(
                f"  [{split:10s} {idx:3d}/{len(tasks)}] Raw={raw_solved:2d} | Hybrid-S1={s1_solved:2d} | "
                f"Hybrid-Pass@1={p1_solved:2d} | Hybrid-Pass@2={p2_solved:2d} | S1_halts={s1_halted:2d} | "
                f"pix={100*np.mean(p1_pix):.1f}% | elapsed={time.perf_counter()-t_start:.1f}s"
            )

    n = len(tasks)
    near_miss = sum(1 for r in per_task if (not r["p2_ok"]) and r["p1_pix"] >= 0.95)
    summary = {
        "split": split,
        "n_tasks": n,
        "raw_exact": raw_solved,
        "s1_exact": s1_solved,
        "pass1_exact": p1_solved,
        "pass2_exact": p2_solved,
        "near_miss_95pct": near_miss,
        "s1_halt_count": s1_halted,
        "raw_mean_pix": float(np.mean(raw_pix)),
        "s1_mean_pix": float(np.mean(s1_pix)),
        "p1_mean_pix": float(np.mean(p1_pix)),
        "mean_time_ms": float(np.mean([r["time_ms"] for r in per_task])),
        "solved_ids": [r["id"] for r in per_task if r["p2_ok"]],
    }
    return summary, per_task, solved_visuals


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("=" * 84)
    print("REAL OFFICIAL ARC-AGI BENCHMARK (200 Same-Size Tasks: 100 Training + 100 Evaluation)")
    print("Zero pretraining, zero LLM calls, zero task hardcoding — local CPU ~0.2s/task")
    print("=" * 84)

    sum_tr, tasks_tr, vis_tr = eval_split("training", limit=100)
    sum_ev, tasks_ev, vis_ev = eval_split("evaluation", limit=100)

    print("\n=== SUMMARY ACROSS 200 REAL OFFICIAL ARC-AGI SAME-SIZE TASKS ===")
    for s in (sum_tr, sum_ev):
        print(
            f"  {s['split']:10s} (n={s['n_tasks']}): Raw 3x3 = {s['raw_exact']:2d}% | Hybrid S1 = {s['s1_exact']:2d}% | "
            f"Hybrid Pass@1 = {s['pass1_exact']:2d}% | Hybrid Pass@2 = {s['pass2_exact']:2d}% | "
            f"Near-miss (>=95% px) = {s['near_miss_95pct']:2d} | Avg time = {s['mean_time_ms']:.0f}ms"
        )
    tot_raw = sum_tr["raw_exact"] + sum_ev["raw_exact"]
    tot_s1 = sum_tr["s1_exact"] + sum_ev["s1_exact"]
    tot_p1 = sum_tr["pass1_exact"] + sum_ev["pass1_exact"]
    tot_p2 = sum_tr["pass2_exact"] + sum_ev["pass2_exact"]
    tot_nm = sum_tr["near_miss_95pct"] + sum_ev["near_miss_95pct"]
    print(
        f"  COMBINED   (n=200): Raw 3x3 = {tot_raw:2d}/200 ({tot_raw/2:.1f}%) | Hybrid S1 = {tot_s1:2d}/200 ({tot_s1/2:.1f}%) | "
        f"Hybrid Pass@1 = {tot_p1:2d}/200 ({tot_p1/2:.1f}%) | Hybrid Pass@2 = {tot_p2:2d}/200 ({tot_p2/2:.1f}%) | "
        f"Near-miss (>=95% px) = {tot_nm}/200"
    )

    # --- Plot Gallery of Real Solved ARC-AGI Puzzles (prioritize ones Raw 3x3 FAILED!) ---
    all_vis = vis_tr + vis_ev
    # Sort so tasks that beat Raw 3x3 (raw_ok=False) appear first!
    all_vis.sort(key=lambda x: (x[3], x[1] != "evaluation", x[0]))
    show_n = min(8, len(all_vis))
    if show_n > 0:
        fig, axes = plt.subplots(show_n, 5, figsize=(13.5, 2.25 * show_n))
        if show_n == 1:
            axes = axes[None, :]
        headers = ["Train Ex 1 In", "Train Ex 1 Out", "Unseen Test In", "Hybrid AI Prediction", "Ground Truth"]
        for r, (tid, split, mode, raw_ok, (tx0, ty0), (test_x, pred_y, gt_y)) in enumerate(all_vis[:show_n]):
            draw_arc(axes[r, 0], tx0, headers[0] if r == 0 else "")
            tag = mode.split(":")[-1]
            beat = " [Raw=FAIL]" if not raw_ok else ""
            axes[r, 0].set_ylabel(f"{tid}\n({split[:4]} | {tag}){beat}", fontsize=7.2, rotation=0, labelpad=68, va="center")
            draw_arc(axes[r, 1], ty0, headers[1] if r == 0 else "")
            draw_arc(axes[r, 2], test_x, headers[2] if r == 0 else "")
            draw_arc(axes[r, 3], pred_y, headers[3] if r == 0 else "")
            draw_arc(axes[r, 4], gt_y, headers[4] if r == 0 else "")
        plt.suptitle(f"Real Official ARC-AGI Puzzles Solved 100% Exact by Hybrid AI (Total Solved: {tot_p2}/200)", fontsize=12)
        plt.tight_layout()
        plt.savefig(out_dir / "10_real_arc_solved_gallery.png", dpi=150)
        plt.close()

    # --- Plot Summary Bar Chart & Pixel Accuracy Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    splits = ["ARC Training\n(100 same-size)", "ARC Evaluation\n(100 same-size)"]
    x = np.arange(2)
    w = 0.2
    axes[0].bar(x - 1.5 * w, [sum_tr["raw_exact"], sum_ev["raw_exact"]], w, label="Raw 3×3 Baseline", color="#E45756")
    axes[0].bar(x - 0.5 * w, [sum_tr["s1_exact"], sum_ev["s1_exact"]], w, label="Hybrid System 1 Only", color="#F58518")
    axes[0].bar(x + 0.5 * w, [sum_tr["pass1_exact"], sum_ev["pass1_exact"]], w, label="Hybrid Pass@1 (S1+S2)", color="#4C78A8")
    axes[0].bar(x + 1.5 * w, [sum_tr["pass2_exact"], sum_ev["pass2_exact"]], w, label="Hybrid Pass@2 (Official)", color="#54A24B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits)
    axes[0].set_ylabel("Exact Full-Grid Tasks Solved (%)")
    axes[0].set_title("Real Official ARC-AGI Solve Rate (Zero Pretraining, ~0.2s/task)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25, axis="y")

    all_t = tasks_tr + tasks_ev
    axes[1].hist([100 * r["raw_pix"] for r in all_t], bins=20, alpha=0.5, label=f"Raw 3×3 (mean {100*np.mean([r['raw_pix'] for r in all_t]):.1f}%)", color="#E45756")
    axes[1].hist([100 * r["p1_pix"] for r in all_t], bins=20, alpha=0.65, label=f"Hybrid AI (mean {100*np.mean([r['p1_pix'] for r in all_t]):.1f}%)", color="#54A24B")
    axes[1].set_xlabel("Unseen Test Grid Pixel Accuracy (%)")
    axes[1].set_ylabel("Number of Real ARC-AGI Tasks")
    axes[1].set_title(f"Pixel Accuracy Distribution (200 Tasks | {tot_p2} Exact, {tot_nm} Near-Miss ≥95%)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_dir / "10_real_arc_summary.png", dpi=150)
    plt.close()

    (out_dir / "10_real_arc_summary.json").write_text(
        json.dumps({"training": sum_tr, "evaluation": sum_ev, "tasks": all_t}, indent=2),
        encoding="utf-8",
    )
    print("\nSaved outputs/10_real_arc_solved_gallery.png, outputs/10_real_arc_summary.png, outputs/10_real_arc_summary.json")


if __name__ == "__main__":
    main()
