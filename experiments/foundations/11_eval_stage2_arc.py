"""Stage 2 Unfiltered Real Official ARC-AGI Benchmark (300 Tasks: 150 Training + 150 Evaluation).

Zero filtering (includes BOTH same-size AND size-changing tasks!), zero pretraining,
zero LLM calls, zero task hardcoding — runs 100% locally on CPU.

Saves:
  - outputs/11_stage2_arc_gallery.png  (newly solved size-changing & 2-step compositional real ARC tasks)
  - outputs/11_stage2_arc_summary.png  (All-shapes score + Same-Size vs Size-Changing + Tier attribution)
  - outputs/11_stage2_arc_summary.json
"""

from collections import Counter
from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.foundations.arc_stage2 import solve_arc_stage2


ARC_PALETTE = [
    "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
    "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
]
ARC_CMAP = ListedColormap(ARC_PALETTE)


def draw_arc(ax, grid: np.ndarray, title: str = "") -> None:
    ax.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9, interpolation="nearest")
    H, W = grid.shape
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="#333333", linewidth=0.35)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if title:
        ax.set_title(title, fontsize=8)


def load_unfiltered_tasks(split: str, limit: int = 150) -> list[dict]:
    root = Path("data/arc_agi_raw/ARC-AGI-master/data") / split
    tasks = []
    for f in sorted(root.glob("*.json"))[:limit]:
        d = json.loads(f.read_text(encoding="utf-8"))
        tr = [(np.array(p["input"], dtype=np.int32), np.array(p["output"], dtype=np.int32)) for p in d["train"]]
        te = [(np.array(p["input"], dtype=np.int32), np.array(p["output"], dtype=np.int32)) for p in d["test"]]
        same_sz = all(x.shape == y.shape for x, y in tr) and all(x.shape == y.shape for x, y in te)
        tasks.append({"id": f.stem, "split": split, "same_size": same_sz, "train": tr, "test": te})
    return tasks


def eval_split(split: str, limit: int = 150) -> tuple[dict, list[dict], list[tuple]]:
    tasks = load_unfiltered_tasks(split, limit=limit)
    t_start = time.perf_counter()

    p1_ok_tot = p2_ok_tot = 0
    same_tot = same_p2 = diff_tot = diff_p2 = 0
    per_task = []
    solved_vis = []

    for idx, task in enumerate(tasks, start=1):
        train_p = task["train"]
        test_in = [x for x, _ in task["test"]]
        test_gt = [y for _, y in task["test"]]

        t0 = time.perf_counter()
        out = solve_arc_stage2(train_p, test_in)
        ms = (time.perf_counter() - t0) * 1000.0

        p1_ok = all(p.shape == g.shape and np.array_equal(p, g) for p, g in zip(out["pass1"], test_gt))
        p2_ok = p1_ok or all(p.shape == g.shape and np.array_equal(p, g) for p, g in zip(out["pass2"], test_gt))

        p1_ok_tot += int(p1_ok)
        p2_ok_tot += int(p2_ok)
        if task["same_size"]:
            same_tot += 1
            same_p2 += int(p2_ok)
        else:
            diff_tot += 1
            diff_p2 += int(p2_ok)

        rec = {
            "id": task["id"],
            "split": split,
            "same_size": task["same_size"],
            "mode": out["mode"],
            "p1_ok": p1_ok,
            "p2_ok": p2_ok,
            "time_ms": ms,
        }
        per_task.append(rec)

        if p2_ok:
            win_pred = out["pass1"][0] if p1_ok else out["pass2"][0]
            solved_vis.append((task["id"], split, task["same_size"], out["mode"], train_p[0], (test_in[0], win_pred, test_gt[0])))

        if idx % 30 == 0 or idx == len(tasks):
            print(
                f"  [{split:10s} {idx:3d}/{len(tasks)}] All-Shapes Pass@1={p1_ok_tot:2d} Pass@2={p2_ok_tot:2d} ({100*p2_ok_tot/idx:4.1f}%) "
                f"| SameSz={same_p2:2d}/{same_tot:2d} | DiffSz={diff_p2:2d}/{diff_tot:2d} | elapsed={time.perf_counter()-t_start:.1f}s"
            )

    summary = {
        "split": split,
        "n_tasks": len(tasks),
        "pass1_exact": p1_ok_tot,
        "pass2_exact": p2_ok_tot,
        "same_size_total": same_tot,
        "same_size_solved": same_p2,
        "diff_size_total": diff_tot,
        "diff_size_solved": diff_p2,
        "mean_time_ms": float(np.mean([r["time_ms"] for r in per_task])),
        "tier_counts": dict(Counter(r["mode"].split(":")[0] for r in per_task if r["p2_ok"])),
        "detailed_modes": dict(Counter(r["mode"] for r in per_task if r["p2_ok"])),
        "solved_ids": [r["id"] for r in per_task if r["p2_ok"]],
    }
    return summary, per_task, solved_vis


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("=" * 90)
    print("STAGE 2 UNFILTERED OFFICIAL ARC-AGI BENCHMARK (300 Tasks: 150 Training + 150 Evaluation)")
    print("ALL grid shapes (Same-Size + Size-Changing), zero pretraining, zero LLM calls")
    print("=" * 90)

    sum_tr, tasks_tr, vis_tr = eval_split("training", limit=150)
    sum_ev, tasks_ev, vis_ev = eval_split("evaluation", limit=150)

    print("\n=== STAGE 2 SUMMARY (300 UNFILTERED OFFICIAL ARC-AGI TASKS) ===")
    for s in (sum_tr, sum_ev):
        print(
            f"  {s['split']:10s} (n={s['n_tasks']}): Pass@1={s['pass1_exact']:2d} ({100*s['pass1_exact']/s['n_tasks']:4.1f}%) | "
            f"Pass@2={s['pass2_exact']:2d} ({100*s['pass2_exact']/s['n_tasks']:4.1f}%) | "
            f"SameSz={s['same_size_solved']:2d}/{s['same_size_total']} ({100*s['same_size_solved']/max(1,s['same_size_total']):4.1f}%) | "
            f"DiffSz={s['diff_size_solved']:2d}/{s['diff_size_total']} ({100*s['diff_size_solved']/max(1,s['diff_size_total']):4.1f}%) | "
            f"Avg={s['mean_time_ms']:.0f}ms"
        )
    tot_p1 = sum_tr["pass1_exact"] + sum_ev["pass1_exact"]
    tot_p2 = sum_tr["pass2_exact"] + sum_ev["pass2_exact"]
    tot_same_s = sum_tr["same_size_solved"] + sum_ev["same_size_solved"]
    tot_same_t = sum_tr["same_size_total"] + sum_ev["same_size_total"]
    tot_diff_s = sum_tr["diff_size_solved"] + sum_ev["diff_size_solved"]
    tot_diff_t = sum_tr["diff_size_total"] + sum_ev["diff_size_total"]
    print(
        f"  COMBINED   (n=300): Pass@1={tot_p1:2d}/300 ({100*tot_p1/300:4.1f}%) | Pass@2={tot_p2:2d}/300 ({100*tot_p2/300:4.1f}%) | "
        f"SameSz={tot_same_s}/{tot_same_t} ({100*tot_same_s/tot_same_t:4.1f}%) | "
        f"DiffSz={tot_diff_s}/{tot_diff_t} ({100*tot_diff_s/tot_diff_t:4.1f}%)"
    )

    all_tasks = tasks_tr + tasks_ev
    solved_all = [r for r in all_tasks if r["p2_ok"]]
    stage2_new = [r for r in solved_all if r["mode"].startswith("stage2_")]
    print(f"\n  New Stage-2-exclusive solves (Shape / Panel / 2-Step Compose): {len(stage2_new)}/{len(solved_all)}")
    print("  Stage-2 winning mechanisms:", dict(Counter(r["mode"] for r in stage2_new)))

    # --- Gallery of New Stage-2 Solves (Size-Changing + 2-Step Compositional!) ---
    all_vis = vis_tr + vis_ev
    # Prioritize stage2_ solves (especially evaluation & size-changing!)
    all_vis.sort(key=lambda x: (not x[3].startswith("stage2_"), x[1] != "evaluation", x[2], x[0]))
    show_n = min(8, len(all_vis))
    if show_n > 0:
        fig, axes = plt.subplots(show_n, 5, figsize=(14.0, 2.35 * show_n))
        if show_n == 1:
            axes = axes[None, :]
        headers = ["Train Ex 1 In", "Train Ex 1 Out", "Unseen Test In", "Stage 2 Prediction", "Ground Truth"]
        for r, (tid, split, same_sz, mode, (tx0, ty0), (test_x, pred_y, gt_y)) in enumerate(all_vis[:show_n]):
            draw_arc(axes[r, 0], tx0, headers[0] if r == 0 else "")
            short_m = mode.replace("stage2_", "").replace("system1_only:", "").replace("system2_escalated:", "")
            sz_tag = "Same" if same_sz else f"{test_x.shape[0]}x{test_x.shape[1]}->{gt_y.shape[0]}x{gt_y.shape[1]}"
            axes[r, 0].set_ylabel(f"{tid} ({split[:4]})\n{sz_tag}\n{short_m}", fontsize=7.0, rotation=0, labelpad=74, va="center")
            draw_arc(axes[r, 1], ty0, headers[1] if r == 0 else "")
            draw_arc(axes[r, 2], test_x, headers[2] if r == 0 else "")
            draw_arc(axes[r, 3], pred_y, headers[3] if r == 0 else "")
            draw_arc(axes[r, 4], gt_y, headers[4] if r == 0 else "")
        plt.suptitle(f"Stage 2 Real Official ARC-AGI Solves — All Shapes & 2-Step Composition (Total: {tot_p2}/300)", fontsize=12)
        plt.tight_layout()
        plt.savefig(out_dir / "11_stage2_arc_gallery.png", dpi=150)
        plt.close()

    # --- Summary Dashboard ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    groups = ["Training\n(150 unfiltered)", "Evaluation\n(150 unfiltered)", "Combined\n(300 unfiltered)"]
    x = np.arange(3)
    w = 0.25
    same_rates = [
        100 * sum_tr["same_size_solved"] / max(1, sum_tr["same_size_total"]),
        100 * sum_ev["same_size_solved"] / max(1, sum_ev["same_size_total"]),
        100 * tot_same_s / max(1, tot_same_t),
    ]
    diff_rates = [
        100 * sum_tr["diff_size_solved"] / max(1, sum_tr["diff_size_total"]),
        100 * sum_ev["diff_size_solved"] / max(1, sum_ev["diff_size_total"]),
        100 * tot_diff_s / max(1, tot_diff_t),
    ]
    all_rates = [
        100 * sum_tr["pass2_exact"] / sum_tr["n_tasks"],
        100 * sum_ev["pass2_exact"] / sum_ev["n_tasks"],
        100 * tot_p2 / 300.0,
    ]
    axes[0].bar(x - w, same_rates, w, label="Same-Size Tasks", color="#4C78A8")
    axes[0].bar(x, diff_rates, w, label="Size-Changing Tasks (Stage 2A)", color="#F58518")
    axes[0].bar(x + w, all_rates, w, label="All-Shapes Official Pass@2", color="#54A24B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups)
    axes[0].set_ylabel("Exact Full-Grid Solve Rate (%)")
    axes[0].set_title("Stage 2 Unfiltered Official ARC-AGI Performance")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25, axis="y")

    # Right: Mechanism Attribution across all solved tasks
    cat_counts = Counter()
    for r in solved_all:
        m = r["mode"]
        if m.startswith("stage2_shape:panel"):
            cat_counts["2A: Panel Algebra"] += 1
        elif m.startswith("stage2_shape:") or m.startswith("stage2_compose:"):
            cat_counts["2A: Shape/Crop/Fractal"] += 1
        elif m.startswith("stage2_2step:"):
            cat_counts["2B: 2-Step Composition"] += 1
        elif "tier2_" in m:
            cat_counts["AI-4: Object Graph"] += 1
        elif "tier0_" in m or "tier1_" in m or "tier3_" in m:
            cat_counts["S1: Equiv/Local/Univ"] += 1
        else:
            cat_counts["S2: Contractive Neural"] += 1
    labels_c = list(cat_counts.keys())
    vals_c = [cat_counts[k] for k in labels_c]
    axes[1].barh(labels_c, vals_c, color="#54A24B")
    axes[1].set_xlabel("Real Official ARC-AGI Tasks Solved Exact")
    axes[1].set_title(f"Mechanism Attribution ({len(solved_all)} Solved out of 300 Unfiltered)")
    axes[1].grid(alpha=0.25, axis="x")

    plt.tight_layout()
    plt.savefig(out_dir / "11_stage2_arc_summary.png", dpi=150)
    plt.close()

    (out_dir / "11_stage2_arc_summary.json").write_text(
        json.dumps({"training": sum_tr, "evaluation": sum_ev, "tasks": all_tasks}, indent=2),
        encoding="utf-8",
    )
    print("\nSaved outputs/11_stage2_arc_gallery.png, outputs/11_stage2_arc_summary.png, outputs/11_stage2_arc_summary.json")


if __name__ == "__main__":
    main()
