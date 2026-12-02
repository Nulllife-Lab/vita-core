"""End-to-End Learned System 2 Benchmark & ex1 vs ex3 Ablation (Prototype A-v2).

ZERO hand-coded Bellman equations and ZERO hand-coded Sudoku elimination rules!
Trains and compares:
  - ex1-style Learned S2: unconstrained residual, short rollout, no pool/shocks
  - ex3-style Learned S2: contractive J_id=-diag(γ) < 0 + sample pool + shock augmentation

Measures:
  1. Unseen accuracy across Easy / Medium / Hard mazes & Sudoku puzzles
  2. Long-horizon persistence stability (t=150 Maze, t=50 Sudoku) + J_id max real eig
  3. Live shock / corruption repair using ONLY the learned neural wound ||Δs||
  4. Sparse compute savings vs. dense full-grid neural iteration
  5. Mechanistic dissection of the learned weights (did Sudoku S2 rediscover peer inhibition?)
"""

from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.foundations.cognitive_engine import MorphogeneticCognitiveEngine
from src.foundations.core_maze import MazeWorldKnowledgeCore, V_INF, exact_dijkstra, generate_maze_world, trace_policy
from src.foundations.core_sudoku import generate_sudoku_puzzle, is_valid_solution
from src.foundations.learned_s2_maze import LearnedMazeS2Core, VAL_SCALE
from src.foundations.learned_s2_sudoku import C_SUD, LearnedSudokuS2Core, _peer_sum_and_max, _sigmoid


def eval_maze_core(core: LearnedMazeS2Core, label: str, test_worlds: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    engine = MorphogeneticCognitiveEngine(core, max_s2_steps=70, plateau_window=6, plateau_eps=1e-4)
    res = {}
    demos = {}

    for diff, worlds in test_worlds.items():
        s1_ok = s2_ok = s2_near_opt = 0
        steps_l, sparse_l, mae_l, drift_l = [], [], [], []
        for i, w in enumerate(worlds):
            gt = exact_dijkstra(w)
            free = (~w.walls) & (gt < V_INF - 1.0)
            tr = engine.solve(w, record_snaps=(i == 0))
            v1 = core.readout_value(tr.s1_state)
            v2 = core.readout_value(tr.final_state)
            ok1, _ = trace_policy(v1, w)
            ok2, path2 = trace_policy(v2, w)
            cost2 = sum(float(w.step_cost()[y, x]) for y, x in path2[:-1]) if ok2 else 1e9
            near_opt = ok2 and (cost2 <= float(gt[w.start]) + 2.0)

            s1_ok += int(ok1)
            s2_ok += int(ok2)
            s2_near_opt += int(near_opt)
            steps_l.append(tr.s2_steps)
            sparse_l.append(tr.sparse_compute_ratio)
            mae_l.append(float(np.mean(np.abs(v2[free] - gt[free]))))

            # Long-horizon persistence test: run 80 MORE dense steps from settled state -> measure drift!
            st_long = tr.final_state.copy()
            all_free = ~w.walls
            all_free[w.goal] = False
            for _ in range(80):
                st_long = core.system2_local_step(st_long, w, all_free)
            v_long = core.readout_value(st_long)
            drift_l.append(float(np.mean(np.abs(v_long[free] - v2[free]))))

            if i == 0:
                demos[diff] = (w, gt, tr, st_long)

        n = len(worlds)
        res[diff] = {
            "s1_acc": s1_ok / n,
            "s2_acc": s2_ok / n,
            "s2_near_opt": s2_near_opt / n,
            "mean_steps": float(np.mean(steps_l)),
            "mean_sparse": float(np.mean(sparse_l)),
            "val_mae": float(np.mean(mae_l)),
            "long_drift_80": float(np.mean(drift_l)),
        }
        r = res[diff]
        print(
            f"  [{label:14s} | {diff:6s}] S1={r['s1_acc']:.0%} -> S2={r['s2_acc']:.0%} (nearOpt={r['s2_near_opt']:.0%}) "
            f"| MAE={r['val_mae']:.2f} | drift+80={r['long_drift_80']:.3f} | steps={r['mean_steps']:4.1f} | sparse={r['mean_sparse']:.1%}"
        )

    # Live tunnel shock test on hard mazes
    sh_ok = 0
    sh_steps, sh_sparse = [], []
    demo_shock = None
    for i, w in enumerate(test_worlds["hard"][:8]):
        tr_b = engine.solve(w)
        interior_walls = np.argwhere(w.walls[2:-2, 2:-2]) + 2
        if len(interior_walls) == 0:
            continue
        wy, wx = interior_walls[int(rng.integers(len(interior_walls)))]
        w_cut = w.copy()
        w_cut.walls[wy, wx] = False
        tr_c = engine.repair_after_shock(tr_b.final_state, w_cut)
        ok_c, _ = trace_policy(core.readout_value(tr_c.final_state), w_cut)
        sh_ok += int(ok_c)
        sh_steps.append(tr_c.s2_steps)
        sh_sparse.append(tr_c.sparse_compute_ratio)
        if i == 0:
            demo_shock = (w, tr_b.final_state, w_cut, tr_c, (wy, wx))

    res["shock_tunnel"] = {
        "acc": sh_ok / max(len(sh_steps), 1),
        "mean_steps": float(np.mean(sh_steps)),
        "mean_sparse": float(np.mean(sh_sparse)),
    }
    w0, _, tr0, _ = demos["hard"]
    res["j_id_max_eig"] = core.estimate_local_jacobian_max_eig(tr0.final_state, w0)
    print(
        f"  [{label:14s} | shock ] acc={res['shock_tunnel']['acc']:.0%} | "
        f"steps={res['shock_tunnel']['mean_steps']:.1f} | sparse={res['shock_tunnel']['mean_sparse']:.1%} | "
        f"J_id_max_eig={res['j_id_max_eig']:+.3f}"
    )
    demos["shock"] = demo_shock
    return res, demos


def run_maze_experiment(out_dir: Path) -> dict:
    print("=" * 78)
    print("DOMAIN 1: FULLY LEARNED SYSTEM 2 MAZE WORLD MODEL (0 Hand-Coded Bellman!)")
    print("=" * 78)
    s1 = MazeWorldKnowledgeCore(hidden_dim=64, damping=0.95, seed=7)
    s1.train(n_worlds=200, size=16, epochs=70, seed=42)

    t0 = time.perf_counter()
    core_ex1 = LearnedMazeS2Core(hidden_dim=64, contractive=False, s1_core=s1, seed=11)
    hist_ex1 = core_ex1.train(n_iters=220, batch_size=16, size=16, use_pool_and_shocks=False, lr=4e-3, seed=11)
    t_ex1 = time.perf_counter() - t0
    print(f"Trained ex1 Unconstrained S2 ({core_ex1.n_params} params) in {t_ex1:.1f}s | loss {hist_ex1[0]:.3f} -> {hist_ex1[-1]:.4f}")

    t0 = time.perf_counter()
    core_ex3 = LearnedMazeS2Core(hidden_dim=64, contractive=True, s1_core=s1, seed=11)
    hist_ex3 = core_ex3.train(n_iters=280, batch_size=16, size=16, use_pool_and_shocks=True, lr=5e-3, seed=11)
    t_ex3 = time.perf_counter() - t0
    print(
        f"Trained ex3 Contractive+Pool S2 ({core_ex3.n_params} params) in {t_ex3:.1f}s | "
        f"loss {hist_ex3[0]:.3f} -> {hist_ex3[-1]:.4f} | learned gamma={np.round(core_ex3.gamma, 2).tolist()}"
    )

    rng_eval = np.random.default_rng(777)
    test_worlds = {d: [generate_maze_world(size=16, difficulty=d, rng=rng_eval) for _ in range(10)] for d in ("easy", "medium", "hard")}

    res_ex1, demos_ex1 = eval_maze_core(core_ex1, "ex1_unconstr", test_worlds, np.random.default_rng(99))
    res_ex3, demos_ex3 = eval_maze_core(core_ex3, "ex3_contract", test_worlds, np.random.default_rng(99))

    # --- Plot Maze Learned S2 Dashboard ---
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8))

    def draw_v(ax, V, w, title):
        disp = np.ma.masked_where(w.walls, V)
        ax.imshow(disp, cmap="viridis", vmin=0, vmax=max(26.0, float(np.nanmax(disp)) if disp.count() else 26.0))
        w_rgb = np.zeros((*w.shape, 4), dtype=np.float32)
        w_rgb[w.walls] = [0.15, 0.15, 0.18, 1.0]
        ax.imshow(w_rgb)
        ok, path = trace_policy(V, w)
        if len(path) > 1:
            py, px = zip(*path)
            ax.plot(px, py, color="lime" if ok else "red", lw=2.1)
        ax.scatter([w.start[1]], [w.start[0]], c="cyan", s=50, edgecolors="black", zorder=5)
        ax.scatter([w.goal[1]], [w.goal[0]], c="gold", s=85, marker="*", edgecolors="black", zorder=5)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    # Row 1: Hard maze — Ground Truth vs ex1 (+80 long run) vs ex3 Learned S2 vs Learned Wound
    w_h, gt_h, tr3, st3_long = demos_ex3["hard"]
    _, _, tr1, st1_long = demos_ex1["hard"]
    draw_v(axes[0, 0], gt_h, w_h, "Ground-Truth Optimal V*\n(Never given Bellman to S2!)")
    draw_v(axes[0, 1], core_ex1.readout_value(st1_long), w_h, f"ex1 Unconstrained @ +80\n(drift={res_ex1['hard']['long_drift_80']:.2f}, maxEig={res_ex1['j_id_max_eig']:+.2f})")
    draw_v(axes[0, 2], core_ex3.readout_value(st3_long), w_h, f"ex3 Contractive @ +80\n(drift={res_ex3['hard']['long_drift_80']:.3f}, maxEig={res_ex3['j_id_max_eig']:+.2f})")
    axes[0, 3].imshow(tr3.s1_wound, cmap="magma")
    axes[0, 3].set_title(f"PURELY LEARNED Wound |Δs|\n(Triggers sparse S2: {tr3.sparse_compute_ratio:.0%})")
    axes[0, 3].axis("off")

    # Row 2: Live Shock + Learned Emergent Hidden Morphogen Channels + Ablation Bar Chart
    w0, s0, w_cut, tr_cut, (sy, sx) = demos_ex3["shock"]
    axes[1, 0].imshow(tr_cut.s1_wound, cmap="magma")
    axes[1, 0].scatter([sx], [sy], c="cyan", s=65, marker="x", lw=2)
    axes[1, 0].set_title("Learned Shock Wound |Δs|\n(Tunnel punched live!)")
    axes[1, 0].axis("off")

    draw_v(axes[1, 1], core_ex3.readout_value(tr_cut.final_state), w_cut, f"Learned S2 Online Repair\n({tr_cut.s2_steps} steps, {tr_cut.sparse_compute_ratio:.0%} active)")

    # Emergent hidden morphogen ch 1 discovered by BPTT!
    h1 = np.ma.masked_where(w_h.walls, tr3.final_state[..., 1])
    axes[1, 2].imshow(h1, cmap="RdBu_r")
    axes[1, 2].set_title("Emergent Hidden Channel H1\n(Self-organized by BPTT)")
    axes[1, 2].axis("off")

    # Summary bar chart: ex1 vs ex3 across Hard Acc, Shock Acc, Stability
    ax_b = axes[1, 3]
    cats = ["Hard\nPath Acc", "Tunnel\nShock Acc", "Sparse\nSavings"]
    v1_bars = [100 * res_ex1["hard"]["s2_acc"], 100 * res_ex1["shock_tunnel"]["acc"], 100 * (1 - res_ex1["shock_tunnel"]["mean_sparse"])]
    v3_bars = [100 * res_ex3["hard"]["s2_acc"], 100 * res_ex3["shock_tunnel"]["acc"], 100 * (1 - res_ex3["shock_tunnel"]["mean_sparse"])]
    xi = np.arange(len(cats))
    ax_b.bar(xi - 0.18, v1_bars, 0.35, label="ex1 Unconstrained", color="#F58518")
    ax_b.bar(xi + 0.18, v3_bars, 0.35, label="ex3 Contractive+Pool", color="#54A24B")
    ax_b.set_xticks(xi)
    ax_b.set_xticklabels(cats, fontsize=8)
    ax_b.set_ylim(0, 115)
    ax_b.set_ylabel("%")
    ax_b.set_title("Ablation: ex1 vs. ex3 Learned S2")
    ax_b.legend(fontsize=8)
    ax_b.grid(alpha=0.25, axis="y")

    plt.suptitle("Prototype A-v2 — Domain 1: Fully Learned Contractive System 2 Maze World Model", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "08_learned_s2_maze.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / '08_learned_s2_maze.png'}")
    return {"ex1": res_ex1, "ex3": res_ex3, "ex3_gamma": core_ex3.gamma.tolist()}


def eval_sudoku_core(core: LearnedSudokuS2Core, label: str, test_puzzles: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    engine = MorphogeneticCognitiveEngine(core, max_s2_steps=30, plateau_window=4, plateau_eps=1e-3, max_macro_nodes=32)
    res = {}
    demos = {}

    for diff, puzzles in test_puzzles.items():
        s1_cell, s2_local_cell, s2_full_cell = [], [], []
        s1_board = s2_local_board = s2_full_board = 0
        steps_l, sparse_l, drift_l = [], [], []

        for i, puz in enumerate(puzzles):
            empty = puz.clues == 0
            # 1-step System 1
            s1_st = core.system1_propose(puz)
            b1 = core.readout_board(s1_st)
            s1_cell.append(float(np.mean(b1[empty] == puz.solution[empty])))
            s1_board += int(is_valid_solution(b1, puz.clues))

            # Pure local learned S2 (0 macro branching!)
            st_loc, w_loc, stp_loc, upd_loc, _, _, _ = engine._relax_locally(s1_st, puz, max_steps=25)
            b_loc = core.readout_board(st_loc)
            s2_local_cell.append(float(np.mean(b_loc[empty] == puz.solution[empty])))
            s2_local_board += int(is_valid_solution(b_loc, puz.clues))

            # Full engine (learned S2 + macro escalation on plateaus)
            tr = engine.solve(puz)
            b_full = core.readout_board(tr.final_state)
            s2_full_cell.append(float(np.mean(b_full[empty] == puz.solution[empty])))
            s2_full_board += int(is_valid_solution(b_full, puz.clues))
            steps_l.append(tr.s2_steps)
            sparse_l.append(tr.sparse_compute_ratio)

            # Long-horizon stability: run 30 MORE dense steps from settled state -> measure logit drift!
            st_long = st_loc.copy()
            for _ in range(30):
                st_long = core.system2_local_step(st_long, puz, empty)
            drift_l.append(float(np.mean(np.abs(st_long[empty, :9] - st_loc[empty, :9]))))

            if i == 0:
                demos[diff] = (puz, tr, st_loc)

        n = len(puzzles)
        res[diff] = {
            "s1_cell_acc": float(np.mean(s1_cell)),
            "s2_local_cell_acc": float(np.mean(s2_local_cell)),
            "s2_full_cell_acc": float(np.mean(s2_full_cell)),
            "s1_board_acc": s1_board / n,
            "s2_local_board_acc": s2_local_board / n,
            "s2_full_board_acc": s2_full_board / n,
            "mean_steps": float(np.mean(steps_l)),
            "mean_sparse": float(np.mean(sparse_l)),
            "long_drift_30": float(np.mean(drift_l)),
        }
        r = res[diff]
        print(
            f"  [{label:14s} | {diff:6s}] cell: S1={r['s1_cell_acc']:.1%} -> S2loc={r['s2_local_cell_acc']:.1%} -> Full={r['s2_full_cell_acc']:.1%} "
            f"| board: {r['s1_board_acc']:.0%}->{r['s2_local_board_acc']:.0%}->{r['s2_full_board_acc']:.0%} "
            f"| drift+30={r['long_drift_30']:.3f} | sparse={r['mean_sparse']:.1%}"
        )

    # Live digit corruption test (ZERO hand-coded conflict detector!)
    corrupt_cell_rec, corrupt_board_rec = [], 0
    corrupt_sparse = []
    demo_corrupt = None
    for i, puz in enumerate(test_puzzles["medium"][:10]):
        # Build true solved state
        solved_st = np.full((9, 9, C_SUD), -4.0, dtype=np.float32)
        for r in range(9):
            for c in range(9):
                solved_st[r, c, puz.solution[r, c] - 1] = 4.0
                solved_st[r, c, 9:] = 1.0
        # Corrupt 3 random non-clue cells with WRONG digits!
        non_cl = np.argwhere(puz.clues == 0)
        pick = non_cl[rng.choice(len(non_cl), size=3, replace=False)]
        corrupted = solved_st.copy()
        for r, c in pick:
            wrong = (int(puz.solution[r, c]) + int(rng.integers(0, 8))) % 9
            corrupted[r, c, :9] = -4.0
            corrupted[r, c, wrong] = 4.0
        w_before = core.compute_wound(corrupted, puz)
        tr_h = engine.repair_after_shock(corrupted, puz)
        bh = core.readout_board(tr_h.final_state)
        corrupt_cell_rec.append(float(np.mean([bh[r, c] == puz.solution[r, c] for r, c in pick])))
        corrupt_board_rec += int(is_valid_solution(bh, puz.clues))
        corrupt_sparse.append(tr_h.sparse_compute_ratio)
        if i == 0:
            demo_corrupt = (pick, w_before, tr_h)

    res["corruption_heal"] = {
        "corrupted_cell_recovery": float(np.mean(corrupt_cell_rec)),
        "board_valid_rate": corrupt_board_rec / 10.0,
        "mean_sparse": float(np.mean(corrupt_sparse)),
    }
    p0, tr0, st0 = demos["medium"]
    res["j_id_max_eig"] = core.estimate_local_jacobian_max_eig(st0, p0)
    print(
        f"  [{label:14s} | corrupt] cell_rec={res['corruption_heal']['corrupted_cell_recovery']:.1%} | "
        f"board_valid={res['corruption_heal']['board_valid_rate']:.0%} | "
        f"sparse={res['corruption_heal']['mean_sparse']:.1%} | J_id_max_eig={res['j_id_max_eig']:+.3f}"
    )
    demos["corrupt"] = demo_corrupt
    return res, demos


def inspect_learned_sudoku_inhibition(core: LearnedSudokuS2Core, puz) -> np.ndarray:
    """Measure effective 9x9 peer-to-self Jacobian: d(Δs_digit_j) / d(peer_max_digit_i)."""
    st = core.system1_propose(puz)
    a = _sigmoid(st[None, ...])
    peer_f, _ = _peer_sum_and_max(a)
    x = peer_f if core.contractive else np.concatenate([peer_f, a], axis=-1)
    pre_h = x.reshape(81, core.in_dim) @ core.w1 + core.b1
    mean_act = (pre_h > 0).mean(axis=0)  # (hidden,)
    # Average over row_max, col_max, box_max slices (indices 3*12..6*12, digit channels 0..8)
    J_eff = np.zeros((9, 9), dtype=np.float32)
    for block in (3, 4, 5):
        s_idx = block * C_SUD
        w1_blk = core.w1[s_idx : s_idx + 9]  # (9_in, hidden)
        w2_dig = core.w2[:, :9]  # (hidden, 9_out)
        # J[out, in] = sum_h w2[h, out] * mean_act[h] * w1[in, h]
        J_eff += (w2_dig.T * mean_act[None, :]) @ w1_blk.T
    return J_eff / 3.0


def run_sudoku_experiment(out_dir: Path) -> dict:
    print("\n" + "=" * 78)
    print("DOMAIN 2: FULLY LEARNED SYSTEM 2 SUDOKU REASONER (0 Hand-Coded Logic Rules!)")
    print("=" * 78)

    t0 = time.perf_counter()
    core_ex1 = LearnedSudokuS2Core(hidden_dim=96, contractive=False, seed=11)
    hist_ex1 = core_ex1.train(n_iters=280, batch_size=24, use_pool_and_shocks=False, lr=5e-3, seed=11)
    t_ex1 = time.perf_counter() - t0
    print(f"Trained ex1 Unconstrained S2 ({core_ex1.n_params} params) in {t_ex1:.1f}s | CE {hist_ex1[0]:.3f} -> {hist_ex1[-1]:.4f}")

    t0 = time.perf_counter()
    core_ex3 = LearnedSudokuS2Core(hidden_dim=96, contractive=True, seed=11)
    hist_ex3 = core_ex3.train(n_iters=360, batch_size=24, use_pool_and_shocks=True, lr=5e-3, seed=11)
    t_ex3 = time.perf_counter() - t0
    print(
        f"Trained ex3 Contractive+Pool S2 ({core_ex3.n_params} params) in {t_ex3:.1f}s | "
        f"CE {hist_ex3[0]:.3f} -> {hist_ex3[-1]:.4f} | learned gamma_digits_mean={core_ex3.gamma[:9].mean():.2f}"
    )

    rng_eval = np.random.default_rng(777)
    test_puzzles = {d: [generate_sudoku_puzzle(d, rng=rng_eval) for _ in range(12)] for d in ("easy", "medium", "hard")}

    res_ex1, demos_ex1 = eval_sudoku_core(core_ex1, "ex1_unconstr", test_puzzles, np.random.default_rng(99))
    res_ex3, demos_ex3 = eval_sudoku_core(core_ex3, "ex3_contract", test_puzzles, np.random.default_rng(99))

    # Mechanistic Dissection: Did the learned S2 core independently rediscover diagonal peer inhibition?
    J_peer = inspect_learned_sudoku_inhibition(core_ex3, test_puzzles["medium"][0])
    diag_mean = float(np.mean(np.diag(J_peer)))
    off_mean = float(np.mean(J_peer[~np.eye(9, dtype=bool)]))
    print(f"\n  [Learned Rule Dissection] Peer-to-Self Effective Coupling J_peer:")
    print(f"    Same-digit diagonal mean = {diag_mean:+.3f} (INHIBITION!) vs off-diagonal = {off_mean:+.3f}")

    # --- Plot Sudoku Learned S2 Dashboard ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    # (0,0) Cell Accuracy progression: S1 -> Pure Learned S2 (ex1 vs ex3)
    diffs = ["easy", "medium", "hard"]
    x = np.arange(len(diffs))
    w = 0.25
    axes[0, 0].bar(x - w, [100 * res_ex3[d]["s1_cell_acc"] for d in diffs], width=w, label="1-Step System 1")
    axes[0, 0].bar(x, [100 * res_ex1[d]["s2_local_cell_acc"] for d in diffs], width=w, label="ex1 Learned S2 (no rules)")
    axes[0, 0].bar(x + w, [100 * res_ex3[d]["s2_local_cell_acc"] for d in diffs], width=w, label="ex3 Contractive S2 (no rules)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(["Easy (70)", "Medium (46)", "Hard (25)"])
    axes[0, 0].set_ylabel("Empty-Cell Accuracy (%)")
    axes[0, 0].set_ylim(0, 112)
    axes[0, 0].set_title("Pure Neural S1 vs. Multi-Step Learned S2")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25, axis="y")

    # (0,1) Long-Horizon Stability & Corruption Recovery: ex1 vs ex3
    ax_s = axes[0, 1]
    cats = ["Corrupt Cell\nRecovery (%)", "Corrupt Board\nValid (%)", "Medium Board\nSolved (%)"]
    v1 = [100 * res_ex1["corruption_heal"]["corrupted_cell_recovery"], 100 * res_ex1["corruption_heal"]["board_valid_rate"], 100 * res_ex1["medium"]["s2_local_board_acc"]]
    v3 = [100 * res_ex3["corruption_heal"]["corrupted_cell_recovery"], 100 * res_ex3["corruption_heal"]["board_valid_rate"], 100 * res_ex3["medium"]["s2_local_board_acc"]]
    xi = np.arange(len(cats))
    ax_s.bar(xi - 0.18, v1, 0.35, label=f"ex1 Unconstr (drift={res_ex1['medium']['long_drift_30']:.2f})", color="#F58518")
    ax_s.bar(xi + 0.18, v3, 0.35, label=f"ex3 Contract (drift={res_ex3['medium']['long_drift_30']:.3f})", color="#54A24B")
    ax_s.set_xticks(xi)
    ax_s.set_xticklabels(cats, fontsize=8)
    ax_s.set_ylim(0, 115)
    ax_s.set_ylabel("%")
    ax_s.set_title("ex1 vs. ex3: Corruption Healing & Generalization")
    ax_s.legend(fontsize=8)
    ax_s.grid(alpha=0.25, axis="y")

    # (0,2) Dissected Learned Peer Inhibition Matrix (9x9)!!
    vlim = float(np.abs(J_peer).max())
    im_j = axes[0, 2].imshow(J_peer, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    axes[0, 2].set_title(f"Rediscovered Peer Inhibition (9×9)\n(diag={diag_mean:+.2f}, off={off_mean:+.2f})")
    axes[0, 2].set_xlabel("Peer Digit (1..9)")
    axes[0, 2].set_ylabel("Self Δlogit Digit (1..9)")
    axes[0, 2].set_xticks(range(9))
    axes[0, 2].set_xticklabels(range(1, 10))
    axes[0, 2].set_yticks(range(9))
    axes[0, 2].set_yticklabels(range(1, 10))
    plt.colorbar(im_j, ax=axes[0, 2], fraction=0.046)

    # Row 2: Live Corruption Wound spotted purely by learned weights -> healed!
    pick, w_before, tr_h = demos_ex3["corrupt"]
    im0 = axes[1, 0].imshow(w_before, cmap="magma", vmin=0, vmax=max(2.0, float(w_before.max())))
    axes[1, 0].scatter(pick[:, 1], pick[:, 0], c="cyan", s=80, marker="x", lw=2, label="Corrupted cells")
    axes[1, 0].set_title("Learned Wound ||Δs|| on 3 Wrong Digits\n(Cyan X = injected corruptions)")
    axes[1, 0].legend(fontsize=8, loc="upper right")
    plt.colorbar(im0, ax=axes[1, 0], fraction=0.046)

    im1 = axes[1, 1].imshow(tr_h.final_wound, cmap="magma", vmin=0, vmax=max(2.0, float(w_before.max())))
    axes[1, 1].set_title(f"After Pure Learned S2 Healing\n({tr_h.s2_steps} steps, sparse={tr_h.sparse_compute_ratio:.0%})")
    plt.colorbar(im1, ax=axes[1, 1], fraction=0.046)

    # Training curves comparison
    axes[1, 2].plot(hist_ex1, alpha=0.8, label="ex1 Unconstrained CE", color="#F58518")
    axes[1, 2].plot(hist_ex3, alpha=0.85, label="ex3 Contractive+Pool+Shock CE", color="#54A24B")
    axes[1, 2].set_xlabel("BPTT Training Step")
    axes[1, 2].set_ylabel("Cross-Entropy Loss")
    axes[1, 2].set_title("Unrolled BPTT Training Convergence")
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].grid(alpha=0.3)

    plt.suptitle("Prototype A-v2 — Domain 2: Fully Learned Contractive System 2 Sudoku Reasoner", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "08_learned_s2_sudoku.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / '08_learned_s2_sudoku.png'}")
    return {
        "ex1": res_ex1,
        "ex3": res_ex3,
        "learned_inhibition": {"diag_mean": diag_mean, "off_diag_mean": off_mean},
    }


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    maze_res = run_maze_experiment(out_dir)
    sudoku_res = run_sudoku_experiment(out_dir)
    (out_dir / "08_learned_s2_summary.json").write_text(
        json.dumps({"maze": maze_res, "sudoku": sudoku_res}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_dir / '08_learned_s2_summary.json'}")


if __name__ == "__main__":
    main()
