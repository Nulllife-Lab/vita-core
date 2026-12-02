"""Prototype A Benchmark: Wound-Triggered System 1 / System 2 Morphogenetic AI.

Trains and benchmarks TWO compact neural Knowledge Cores on the EXACT SAME
universal MorphogeneticCognitiveEngine:
  1. Maze World Model (2D Navigation + Hazards + Live Wall-Block & Shortcut Shocks)
  2. 9x9 Sudoku Symbolic Reasoner (Easy/Medium/Hard + Live Corruption Healing)

Outputs:
  - outputs/07_protoA_maze_worldmodel.png
  - outputs/07_protoA_sudoku_reasoner.png
  - outputs/07_protoA_summary.json
"""

from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.foundations.cognitive_engine import MorphogeneticCognitiveEngine
from src.foundations.core_maze import (
    MazeWorld,
    MazeWorldKnowledgeCore,
    V_INF,
    exact_dijkstra,
    generate_maze_world,
    trace_policy,
)
from src.foundations.core_sudoku import (
    SudokuKnowledgeCore,
    SudokuPuzzle,
    board_from_state,
    generate_sudoku_puzzle,
    is_valid_solution,
)


def benchmark_maze(out_dir: Path) -> dict:
    print("=" * 72)
    print("DOMAIN 1: SELF-HEALING MAZE WORLD MODEL (Trained Knowledge Core)")
    print("=" * 72)
    core = MazeWorldKnowledgeCore(hidden_dim=64, damping=0.95, seed=7)
    t0 = time.perf_counter()
    loss_hist = core.train(n_worlds=240, size=16, epochs=80, seed=42)
    train_s = time.perf_counter() - t0
    print(f"Trained Maze Knowledge Core ({core.n_params} params) in {train_s:.2f}s | loss {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f}")

    engine = MorphogeneticCognitiveEngine(core, max_s2_steps=80, plateau_window=8, plateau_eps=1e-4)
    rng = np.random.default_rng(2026)

    stats = {}
    demo_easy = None
    demo_hard = None

    for diff in ("easy", "medium", "hard"):
        s1_ok = s2_ok = s2_opt = s1_halts = 0
        s2_steps_list, sparse_ratios, s1_mae_list, s2_mae_list = [], [], [], []
        n_eval = 12
        for i in range(n_eval):
            w = generate_maze_world(size=16, difficulty=diff, rng=rng)
            gt = exact_dijkstra(w)
            free = (~w.walls) & (gt < V_INF - 1.0)
            tr = engine.solve(w, record_snaps=(i == 0))

            ok1, _ = trace_policy(tr.s1_state, w)
            ok2, path2 = trace_policy(tr.final_state, w)
            cost2 = sum(float(w.step_cost()[y, x]) for y, x in path2[:-1]) if ok2 else 1e9
            is_opt = ok2 and (abs(cost2 - float(gt[w.start])) < 0.5)

            s1_ok += int(ok1)
            s2_ok += int(ok2)
            s2_opt += int(is_opt)
            s1_halts += int(tr.mode == "system1_only")
            s2_steps_list.append(tr.s2_steps)
            sparse_ratios.append(tr.sparse_compute_ratio)
            s1_mae_list.append(float(np.mean(np.abs(tr.s1_state[free] - gt[free]))))
            s2_mae_list.append(float(np.mean(np.abs(tr.final_state[free] - gt[free]))))

            if diff == "easy" and i == 0:
                demo_easy = (w, gt, tr)
            if diff == "hard" and i == 0:
                demo_hard = (w, gt, tr)

        stats[diff] = {
            "s1_path_acc": s1_ok / n_eval,
            "s2_path_acc": s2_ok / n_eval,
            "s2_optimal_acc": s2_opt / n_eval,
            "s1_halt_rate": s1_halts / n_eval,
            "mean_s2_steps": float(np.mean(s2_steps_list)),
            "mean_sparse_ratio": float(np.mean(sparse_ratios)),
            "s1_val_mae": float(np.mean(s1_mae_list)),
            "s2_val_mae": float(np.mean(s2_mae_list)),
        }
        s = stats[diff]
        print(
            f"  [{diff:6s}] S1_acc={s['s1_path_acc']:.0%} -> S1+S2_acc={s['s2_path_acc']:.0%} (opt={s['s2_optimal_acc']:.0%}) | "
            f"S1_halt={s['s1_halt_rate']:.0%} | S2_steps={s['mean_s2_steps']:4.1f} | "
            f"sparse_compute={s['mean_sparse_ratio']:.1%} | V_MAE {s['s1_val_mae']:.2f}->{s['s2_val_mae']:.3f}"
        )

    # --- Online World-Shock Repair Benchmark (Shortcut Punch & New Blocking Wall) ---
    shock_cut_ratios, shock_cut_steps, shock_cut_opt = [], [], 0
    shock_wall_ratios, shock_wall_steps, shock_wall_opt = [], [], 0
    demo_shock = None

    for i in range(10):
        w = generate_maze_world(size=16, difficulty="hard", rng=rng)
        tr_base = engine.solve(w)
        # Shock A: Punch a shortcut hole in an interior horizontal barrier wall
        interior_walls = np.argwhere(w.walls[2:-2, 2:-2]) + 2
        if len(interior_walls) > 0:
            wy, wx = interior_walls[int(rng.integers(len(interior_walls)))]
            w_cut = w.copy()
            w_cut.walls[wy, wx] = False
            tr_cut = engine.repair_after_shock(tr_base.final_state, w_cut, record_snaps=(i == 0))
            gt_cut = exact_dijkstra(w_cut)
            ok_c, p_c = trace_policy(tr_cut.final_state, w_cut)
            cost_c = sum(float(w_cut.step_cost()[y, x]) for y, x in p_c[:-1]) if ok_c else 1e9
            shock_cut_opt += int(ok_c and abs(cost_c - float(gt_cut[w_cut.start])) < 0.5)
            shock_cut_steps.append(tr_cut.s2_steps)
            shock_cut_ratios.append(tr_cut.sparse_compute_ratio)
            if i == 0:
                demo_shock = (w, tr_base.final_state, w_cut, tr_cut, (wy, wx))

        # Shock B: Drop a new blocking wall on the midpoint of the current shortest path (if alternate route exists)
        ok_b, path_b = trace_policy(tr_base.final_state, w)
        if ok_b and len(path_b) > 4:
            # Try adding a wall near the path that leaves the goal still reachable
            for cand_y, cand_x in path_b[2:-2]:
                w_blk = w.copy()
                w_blk.walls[cand_y, cand_x] = True
                gt_blk = exact_dijkstra(w_blk)
                if gt_blk[w_blk.start] < V_INF - 1.0:
                    tr_blk = engine.repair_after_shock(tr_base.final_state, w_blk)
                    ok_bl, p_bl = trace_policy(tr_blk.final_state, w_blk)
                    cost_bl = sum(float(w_blk.step_cost()[y, x]) for y, x in p_bl[:-1]) if ok_bl else 1e9
                    shock_wall_opt += int(ok_bl and abs(cost_bl - float(gt_blk[w_blk.start])) < 0.5)
                    shock_wall_steps.append(tr_blk.s2_steps)
                    shock_wall_ratios.append(tr_blk.sparse_compute_ratio)
                    break

    stats["shock_shortcut"] = {
        "optimal_rate": shock_cut_opt / max(len(shock_cut_steps), 1),
        "mean_steps": float(np.mean(shock_cut_steps)),
        "mean_sparse_ratio": float(np.mean(shock_cut_ratios)),
    }
    stats["shock_new_wall"] = {
        "optimal_rate": shock_wall_opt / max(len(shock_wall_steps), 1),
        "mean_steps": float(np.mean(shock_wall_steps)) if shock_wall_steps else 0.0,
        "mean_sparse_ratio": float(np.mean(shock_wall_ratios)) if shock_wall_ratios else 0.0,
    }
    print(
        f"  [Shock: Shortcut] optimal={stats['shock_shortcut']['optimal_rate']:.0%} | "
        f"steps={stats['shock_shortcut']['mean_steps']:.1f} | sparse_compute={stats['shock_shortcut']['mean_sparse_ratio']:.1%} "
        f"(saved {1 - stats['shock_shortcut']['mean_sparse_ratio']:.1%}!)"
    )
    if shock_wall_steps:
        print(
            f"  [Shock: New Wall] optimal={stats['shock_new_wall']['optimal_rate']:.0%} | "
            f"steps={stats['shock_new_wall']['mean_steps']:.1f} | sparse_compute={stats['shock_new_wall']['mean_sparse_ratio']:.1%} "
            f"(saved {1 - stats['shock_new_wall']['mean_sparse_ratio']:.1%}!)"
        )

    # --- Plot Maze Storyboard ---
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8))

    def draw_maze_field(ax, V, world: MazeWorld, title: str, show_path: bool = True, cmap: str = "viridis"):
        disp = np.ma.masked_where(world.walls, V)
        im = ax.imshow(disp, cmap=cmap, vmin=0, vmax=max(25.0, float(np.nanmax(disp)) if disp.count() else 25.0))
        # Draw walls in dark charcoal
        wall_rgb = np.zeros((*world.shape, 4), dtype=np.float32)
        wall_rgb[world.walls] = [0.15, 0.15, 0.18, 1.0]
        ax.imshow(wall_rgb)
        if show_path:
            ok, path = trace_policy(V, world)
            if len(path) > 1:
                py, px = zip(*path)
                ax.plot(px, py, color="lime" if ok else "red", lw=2.2)
        ax.scatter([world.start[1]], [world.start[0]], c="cyan", s=55, marker="o", edgecolors="black", zorder=5)
        ax.scatter([world.goal[1]], [world.goal[0]], c="gold", s=90, marker="*", edgecolors="black", zorder=5)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    # Row 1: Easy System 1 halt + Hard System 1 -> Wound -> System 2 Healed
    w_e, _, tr_e = demo_easy
    w_h, _, tr_h = demo_hard
    draw_maze_field(axes[0, 0], tr_e.final_state, w_e, f"Easy World: System 1 Halt\n(S2 steps={tr_e.s2_steps}, mode={tr_e.mode})")
    draw_maze_field(axes[0, 1], tr_h.s1_state, w_h, "Hard Maze: System 1 Draft\n(1 forward pass, red=stuck)")
    im_w = axes[0, 2].imshow(tr_h.s1_wound, cmap="magma")
    axes[0, 2].set_title(f"Local Bellman Wound Map\n(max={tr_h.s1_wound.max():.1f}, triggers S2)")
    axes[0, 2].axis("off")
    draw_maze_field(
        axes[0, 3],
        tr_h.final_state,
        w_h,
        f"System 2 Healed World\n({tr_h.s2_steps} steps, sparse={tr_h.sparse_compute_ratio:.0%})",
    )

    # Row 2: Online World-Shock (Shortcut punched into solved hard maze!)
    w0, v0, w_cut, tr_cut, (sy, sx) = demo_shock
    draw_maze_field(axes[1, 0], v0, w0, "Pre-Shock Persistent World\n(Solved Steady State)")
    axes[1, 1].imshow(tr_cut.s1_wound, cmap="magma")
    axes[1, 1].scatter([sx], [sy], c="cyan", s=70, marker="x", lw=2)
    axes[1, 1].set_title(f"Live Tunnel Shock Wound\n(Only affected seam fires!)")
    axes[1, 1].axis("off")
    draw_maze_field(
        axes[1, 2],
        tr_cut.final_state,
        w_cut,
        f"Online Sparse S2 Repair\n({tr_cut.s2_steps} steps, {tr_cut.sparse_compute_ratio:.0%} cells active)",
    )
    # Active cell compute curve
    ax_c = axes[1, 3]
    ax_c.plot(range(1, len(tr_h.active_frac_history) + 1), [100 * f for f in tr_h.active_frac_history], "o-", ms=3, label="Hard Initial Solve")
    if tr_cut.active_frac_history:
        ax_c.plot(range(1, len(tr_cut.active_frac_history) + 1), [100 * f for f in tr_cut.active_frac_history], "s-", ms=4, label="Live Wall-Shock Repair")
    ax_c.axhline(100, color="gray", ls="--", lw=1, label="Dense Full-Grid Baseline")
    ax_c.set_xlabel("System 2 Step")
    ax_c.set_ylabel("Active Cells Computing (%)")
    ax_c.set_title("Sparse Adaptive Compute per Step")
    ax_c.legend(fontsize=8)
    ax_c.grid(alpha=0.3)

    plt.suptitle("Prototype A — Domain 1: Self-Healing Maze World Model (System 1 + Sparse System 2)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "07_protoA_maze_worldmodel.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / '07_protoA_maze_worldmodel.png'}")
    return {"train_s": train_s, "n_params": core.n_params, "stats": stats}


def benchmark_sudoku(out_dir: Path) -> dict:
    print("\n" + "=" * 72)
    print("DOMAIN 2: SYSTEM 1 / SYSTEM 2 SUDOKU LOGIC REASONER (Trained Knowledge Core)")
    print("=" * 72)
    core = SudokuKnowledgeCore(hidden_dim=96, seed=7)
    t0 = time.perf_counter()
    loss_hist = core.train(n_boards=500, epochs=110, seed=42)
    train_s = time.perf_counter() - t0
    print(f"Trained Sudoku Knowledge Core ({core.n_params} params) in {train_s:.2f}s | CE loss {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f}")

    engine = MorphogeneticCognitiveEngine(core, max_s2_steps=40, plateau_window=3, plateau_eps=1e-4, max_macro_nodes=128)
    rng = np.random.default_rng(2026)

    stats = {}
    demo_hard_trace = None
    demo_hard_puzzle = None

    for diff in ("easy", "medium", "hard"):
        s1_board_ok = s2_board_ok = 0
        s1_cell_accs = []
        modes = {"system1_only": 0, "system2_local": 0, "system2_macro": 0}
        steps_list, branches_list, sparse_list = [], [], []
        n_eval = 15

        for i in range(n_eval):
            puz = generate_sudoku_puzzle(difficulty=diff, rng=rng)
            tr = engine.solve(puz, record_snaps=(i == 0))

            b1 = board_from_state(tr.s1_state)
            b2 = board_from_state(tr.final_state)
            ok1 = is_valid_solution(b1, puz.clues)
            ok2 = is_valid_solution(b2, puz.clues)
            empty = puz.clues == 0
            s1_cell_acc = float(np.mean(b1[empty] == puz.solution[empty])) if puz.solution is not None else 0.0

            s1_board_ok += int(ok1)
            s2_board_ok += int(ok2)
            s1_cell_accs.append(s1_cell_acc)
            modes[tr.mode] = modes.get(tr.mode, 0) + 1
            steps_list.append(tr.s2_steps)
            branches_list.append(tr.macro_branches)
            sparse_list.append(tr.sparse_compute_ratio)

            if diff == "hard" and demo_hard_trace is None and tr.mode == "system2_macro" and ok2:
                demo_hard_trace = tr
                demo_hard_puzzle = puz

        stats[diff] = {
            "s1_cell_acc": float(np.mean(s1_cell_accs)),
            "s1_board_acc": s1_board_ok / n_eval,
            "s2_board_acc": s2_board_ok / n_eval,
            "modes": modes,
            "mean_s2_steps": float(np.mean(steps_list)),
            "mean_macro_branches": float(np.mean(branches_list)),
            "mean_sparse_ratio": float(np.mean(sparse_list)),
        }
        s = stats[diff]
        print(
            f"  [{diff:6s}] S1_cell={s['s1_cell_acc']:.1%} S1_board={s['s1_board_acc']:.0%} -> S1+S2_board={s['s2_board_acc']:.0%} | "
            f"modes={s['modes']} | S2_steps={s['mean_s2_steps']:4.1f} | macro={s['mean_macro_branches']:4.1f} | "
            f"sparse={s['mean_sparse_ratio']:.1%}"
        )

    # --- Live Board Corruption & Erasure Healing Test ---
    heal_ok = 0
    heal_steps, heal_sparse = [], []
    demo_corrupt = None
    for i in range(10):
        puz = generate_sudoku_puzzle(difficulty="medium", rng=rng)
        tr_clean = engine.solve(puz)
        solved_state = tr_clean.final_state.copy()

        # Corrupt 4 non-clue cells with WRONG digits AND erase 10 non-clue cells!
        non_clues = np.argwhere(puz.clues == 0)
        chosen = non_clues[rng.choice(len(non_clues), size=min(14, len(non_clues)), replace=False)]
        corrupted = solved_state.copy()
        for r, c in chosen[:4]:
            cur_d = int(np.argmax(corrupted[r, c]))
            wrong_d = (cur_d + int(rng.integers(1, 9))) % 9
            corrupted[r, c] = 0.0
            corrupted[r, c, wrong_d] = 1.0
        for r, c in chosen[4:]:
            corrupted[r, c] = 0.0  # erased!

        w_before = core.compute_wound(corrupted, puz)
        tr_heal = engine.repair_after_shock(corrupted, puz, record_snaps=(i == 0))
        ok_h = is_valid_solution(board_from_state(tr_heal.final_state), puz.clues)
        heal_ok += int(ok_h)
        heal_steps.append(tr_heal.s2_steps)
        heal_sparse.append(tr_heal.sparse_compute_ratio)
        if i == 0:
            demo_corrupt = (w_before, tr_heal)

    stats["corruption_heal"] = {
        "valid_rate": heal_ok / 10.0,
        "mean_steps": float(np.mean(heal_steps)),
        "mean_sparse_ratio": float(np.mean(heal_sparse)),
    }
    print(
        f"  [Live Corruption+Erasure Heal] valid={stats['corruption_heal']['valid_rate']:.0%} | "
        f"steps={stats['corruption_heal']['mean_steps']:.1f} | sparse={stats['corruption_heal']['mean_sparse_ratio']:.1%}"
    )

    # --- Plot Sudoku Dashboard ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    # (0,0) Accuracy: System 1 vs System 1+2
    diffs = ["easy", "medium", "hard"]
    x = np.arange(len(diffs))
    w = 0.26
    axes[0, 0].bar(x - w, [100 * stats[d]["s1_cell_acc"] for d in diffs], width=w, label="System 1 Cell Acc")
    axes[0, 0].bar(x, [100 * stats[d]["s1_board_acc"] for d in diffs], width=w, label="System 1 Full Board")
    axes[0, 0].bar(x + w, [100 * stats[d]["s2_board_acc"] for d in diffs], width=w, label="System 1+2 Full Board")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(["Easy\n(70 clues)", "Medium\n(46 clues)", "Hard\n(25 clues)"])
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[0, 0].set_ylim(0, 112)
    axes[0, 0].set_title("System 1 Intuition vs. Wound-Triggered System 2")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25, axis="y")

    # (0,1) Adaptive Mode Escalation Breakdown
    m_s1 = [stats[d]["modes"]["system1_only"] for d in diffs]
    m_s2l = [stats[d]["modes"]["system2_local"] for d in diffs]
    m_s2m = [stats[d]["modes"]["system2_macro"] for d in diffs]
    axes[0, 1].bar(x, m_s1, label="System 1 Only (0 S2 steps)", color="#54A24B")
    axes[0, 1].bar(x, m_s2l, bottom=m_s1, label="System 2 Local Repair", color="#4C78A8")
    axes[0, 1].bar(x, m_s2m, bottom=np.array(m_s1) + np.array(m_s2l), label="System 2 Macro Escalation", color="#F58518")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(["Easy", "Medium", "Hard"])
    axes[0, 1].set_ylabel("Puzzles (out of 15)")
    axes[0, 1].set_title("Native Adaptive Compute Escalation")
    axes[0, 1].legend(fontsize=8)

    # (0,2) Sparse Compute Fraction across difficulties & corruption repair
    labels_sp = ["Easy", "Medium", "Hard", "Corrupt\nHeal"]
    vals_sp = [100 * stats[d]["mean_sparse_ratio"] for d in diffs] + [100 * stats["corruption_heal"]["mean_sparse_ratio"]]
    axes[0, 2].bar(labels_sp, vals_sp, color=["#54A24B", "#4C78A8", "#F58518", "#E45756"])
    axes[0, 2].axhline(100, color="gray", ls="--", lw=1, label="Dense 100%")
    axes[0, 2].set_ylabel("Active Cell Updates (% of Dense)")
    axes[0, 2].set_ylim(0, 115)
    axes[0, 2].set_title("Sparse Compute Ratio (Lower = More Savings)")
    axes[0, 2].grid(alpha=0.25, axis="y")

    # Row 2: Corruption wound before -> after + Hard puzzle wound collapse
    w_before, tr_heal = demo_corrupt
    im0 = axes[1, 0].imshow(w_before, cmap="magma", vmin=0, vmax=max(3.0, float(w_before.max())))
    axes[1, 0].set_title(f"Live Corruption + Erasure Wound\n(4 wrong digits + 10 erased)")
    axes[1, 0].set_xticks(range(9))
    axes[1, 0].set_yticks(range(9))
    plt.colorbar(im0, ax=axes[1, 0], fraction=0.046)

    im1 = axes[1, 1].imshow(tr_heal.final_wound, cmap="magma", vmin=0, vmax=max(3.0, float(w_before.max())))
    axes[1, 1].set_title(f"After Sparse System 2 Healing\n({tr_heal.s2_steps} steps, max wound={tr_heal.final_wound.max():.3f})")
    axes[1, 1].set_xticks(range(9))
    axes[1, 1].set_yticks(range(9))
    plt.colorbar(im1, ax=axes[1, 1], fraction=0.046)

    ax_w = axes[1, 2]
    if demo_hard_trace is not None:
        ax_w.plot(demo_hard_trace.wound_history, "o-", label=f"Hard Puzzle (macro={demo_hard_trace.macro_branches})")
    ax_w.plot(tr_heal.wound_history, "s-", label=f"Corruption Heal ({tr_heal.s2_steps} steps)")
    ax_w.set_xlabel("System 2 Relaxation Step")
    ax_w.set_ylabel("Total Board Wound Energy")
    ax_w.set_title("Wound Energy Collapse to Fixed Point (0)")
    ax_w.legend(fontsize=8)
    ax_w.grid(alpha=0.3)

    plt.suptitle("Prototype A — Domain 2: 9×9 Sudoku Wound-Triggered System 1 / System 2 Reasoner", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "07_protoA_sudoku_reasoner.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / '07_protoA_sudoku_reasoner.png'}")
    return {"train_s": train_s, "n_params": core.n_params, "stats": stats}


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    maze_res = benchmark_maze(out_dir)
    sudoku_res = benchmark_sudoku(out_dir)
    (out_dir / "07_protoA_summary.json").write_text(
        json.dumps({"maze": maze_res, "sudoku": sudoku_res}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_dir / '07_protoA_summary.json'}")


if __name__ == "__main__":
    main()
