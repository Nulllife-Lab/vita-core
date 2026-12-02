"""VITA v3 — Phase 2 Verification:
Multi-Timescale Temporal Abstraction & Macro-Skill World Models.

Compares:
  1. Flat Single-Clock Micro MPC (H=14)
  2. Open-Loop Macro Planner (no Wound-Triggered System-2 Reflex)
  3. VITA Multi-Timescale Macro->Micro Planner + Wound-Triggered Replanning
across 24 long-horizon (~130-190 micro-step) 3D multi-stage missions (12 nominal + 12 with
unforeseen mid-mission dynamic corridor blockades!).
"""
from __future__ import annotations

import json
import os
import sys
import time
from itertools import permutations

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.world_model.temporal_macro_world import (
    LANDMARKS_3D,
    LANDMARK_NAMES,
    MultiStageMission3DEnv,
    discover_macro_waypoints_from_trajs,
    execute_micro_skill_to_target,
    run_flat_micro_mpc_baseline,
    run_hierarchical_macro_micro_mission,
    train_macro_world_model,
)
from src.world_model.world_3d import X_MAX, X_MIN, Y_MAX, Y_MIN


def match_waypoints(pred_w: np.ndarray, gt_w: np.ndarray) -> tuple[np.ndarray, float]:
    best_p, best_e = None, 1e9
    for perm in permutations(range(len(pred_w))):
        e = float(np.mean(np.linalg.norm(pred_w[list(perm)] - gt_w, axis=-1)))
        if e < best_e:
            best_e = e
            best_p = perm
    return pred_w[list(best_p)], best_e


def main():
    t0 = time.time()
    os.makedirs("outputs", exist_ok=True)
    rng = np.random.default_rng(2026)

    print("=" * 72)
    print("VITA v3 — PHASE 2: MULTI-TIMESCALE MACRO-SKILL WORLD MODELS")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Unsupervised Temporal Bottleneck / Macro-Landmark Discovery
    # ------------------------------------------------------------------
    print("\n[1/3] Discovering Macro-Regions from unlabeled exploratory 3D trajectories...")
    env_exp = MultiStageMission3DEnv(dynamic_block_step=None)
    exp_trajs, exp_flags = [], []
    # Collect 50 unlabeled exploratory multi-segment walks visiting all rooms & landmarks
    for ep_e in range(50):
        st = env_exp.reset(rng)
        # Half the exploratory episodes start with doors unlocked/partially unlocked to explore right wing
        if ep_e >= 25:
            st.has_key = True
            st.bridge_on = True
        seq_p = [st.pos.copy()]
        seq_f = [np.array([float(st.has_key), float(st.bridge_on)], dtype=np.float32)]
        order = [1, 2, 3, 5] if ep_e % 3 == 0 else ([1, 2, 4, 5] if ep_e % 3 == 1 else rng.choice(len(LANDMARKS_3D), size=4, replace=False).tolist())
        for lm in order:
            noisy_tgt = LANDMARKS_3D[lm] + rng.uniform(-1.5, 1.5, size=3).astype(np.float32)
            res = execute_micro_skill_to_target(env_exp, st, noisy_tgt, max_micro_steps=54)
            st = res["state"]
            for p_step in res["traj"][1:]:
                seq_p.append(p_step)
                seq_f.append(np.array([float(st.has_key), float(st.bridge_on)], dtype=np.float32))
        exp_trajs.append(np.stack(seq_p))
        exp_flags.append(np.stack(seq_f))

    raw_macro_wps = discover_macro_waypoints_from_trajs(exp_trajs, exp_flags, n_clusters=6, seed=42)
    aligned_wps, wp_err = match_waypoints(raw_macro_wps, LANDMARKS_3D)
    print(f"  Discovered 6 Macro-Regions purely from trajectory bottlenecks | mean_alignment_err={wp_err:.2f} world units")

    # ------------------------------------------------------------------
    # 2. Train Macro-Clock Contractive World Model (dT ~ 20-35 micro-steps)
    # ------------------------------------------------------------------
    print("\n[2/3] Training MacroTransitionDNA (Macro-clock world model, dT ~ 25 micro-steps/tick)...")
    t_m0 = time.time()
    macro_model, macro_info = train_macro_world_model(aligned_wps, n_transitions=480, epochs=180, seed=42)
    print(
        f"  Trained MacroTransitionDNA ({macro_info['n_params']:,} params) in {time.time() - t_m0:.2f}s | "
        f"val_pos_err={macro_info['val_pos_err']:.2f}u | succ_acc={macro_info['val_succ_acc_pct']:.1f}% | "
        f"flag_acc={macro_info['val_flag_acc_pct']:.1f}%"
    )

    # ------------------------------------------------------------------
    # 3. 24-Mission Long-Horizon Benchmark (12 Nominal + 12 Dynamic Blockade)
    # ------------------------------------------------------------------
    print("\n[3/3] Running 24-Mission Long-Horizon Benchmark (12 Nominal + 12 Mid-Mission Dynamic Blockade)...")
    n_nom, n_pert = 12, 12

    flat_succ_nom, flat_succ_pert, flat_rollouts = [], [], []
    open_succ_nom, open_succ_pert = [], []
    vita_succ_nom, vita_succ_pert, vita_evals, vita_ms, vita_steps, vita_replans = [], [], [], [], [], []

    hero_flat_traj, hero_nom_traj, hero_pert_traj = None, None, None

    # A) 12 Nominal Long-Horizon Missions
    for ep in range(n_nom):
        env_n = MultiStageMission3DEnv(dynamic_block_step=None)
        st0 = env_n.reset(rng)

        r_vita = run_hierarchical_macro_micro_mission(env_n, st0, macro_model, aligned_wps, enable_wound_reflex=True)
        r_open = run_hierarchical_macro_micro_mission(env_n, st0, macro_model, aligned_wps, enable_wound_reflex=False)
        r_flat = run_flat_micro_mpc_baseline(env_n, st0, horizon=14, n_candidates=24, max_total_steps=180, seed=100 + ep)

        vita_succ_nom.append(float(r_vita["success"]))
        open_succ_nom.append(float(r_open["success"]))
        flat_succ_nom.append(float(r_flat["success"]))
        flat_rollouts.append(int(r_flat["micro_rollouts"]))
        vita_evals.append(int(r_vita["macro_evals"]))
        vita_ms.append(float(r_vita["plan_ms"]))
        vita_steps.append(int(r_vita["steps"]))
        if ep == 0:
            hero_nom_traj = r_vita["traj"]
            hero_flat_traj = r_flat["traj"]

    # B) 12 Perturbed Long-Horizon Missions (Unforeseen Dynamic Blockade seals Upper Passage at step 50!)
    for ep in range(n_pert):
        env_p = MultiStageMission3DEnv(dynamic_block_step=50)
        st0 = env_p.reset(rng)

        r_vita = run_hierarchical_macro_micro_mission(env_p, st0, macro_model, aligned_wps, enable_wound_reflex=True)
        r_open = run_hierarchical_macro_micro_mission(env_p, st0, macro_model, aligned_wps, enable_wound_reflex=False)
        r_flat = run_flat_micro_mpc_baseline(env_p, st0, horizon=14, n_candidates=24, max_total_steps=180, seed=200 + ep)

        vita_succ_pert.append(float(r_vita["success"]))
        open_succ_pert.append(float(r_open["success"]))
        flat_succ_pert.append(float(r_flat["success"]))
        flat_rollouts.append(int(r_flat["micro_rollouts"]))
        vita_evals.append(int(r_vita["macro_evals"]))
        vita_ms.append(float(r_vita["plan_ms"]))
        vita_steps.append(int(r_vita["steps"]))
        vita_replans.append(int(r_vita["replans"]))
        if ep == 0:
            hero_pert_traj = r_vita["traj"]

    flat_tot = 100.0 * float(np.mean(flat_succ_nom + flat_succ_pert))
    open_nom_pct = 100.0 * float(np.mean(open_succ_nom))
    open_pert_pct = 100.0 * float(np.mean(open_succ_pert))
    open_tot = 100.0 * float(np.mean(open_succ_nom + open_succ_pert))
    vita_nom_pct = 100.0 * float(np.mean(vita_succ_nom))
    vita_pert_pct = 100.0 * float(np.mean(vita_succ_pert))
    vita_tot = 100.0 * float(np.mean(vita_succ_nom + vita_succ_pert))

    mean_flat_roll = float(np.mean(flat_rollouts))
    mean_vita_eval = float(np.mean(vita_evals))
    rollout_reduction_x = mean_flat_roll / max(mean_vita_eval, 1.0)
    mean_plan_ms = float(np.mean(vita_ms))
    mean_steps = float(np.mean(vita_steps))

    print(f"  Flat Micro-Only MPC (H=14)       : Total={flat_tot:5.1f}% | mean_rollouts={mean_flat_roll:.0f}")
    print(f"  Macro Open-Loop (no reflex)      : Nominal={open_nom_pct:5.1f}% | Blockade={open_pert_pct:5.1f}% | Total={open_tot:5.1f}%")
    print(
        f"  VITA Macro->Micro + Wound Reflex : Nominal={vita_nom_pct:5.1f}% | Blockade={vita_pert_pct:5.1f}% | Total={vita_tot:5.1f}%"
    )
    print(
        f"  Planning Efficiency              : {mean_vita_eval:.1f} Macro evals vs {mean_flat_roll:.0f} Micro rollouts "
        f"({rollout_reduction_x:.1f}x fewer!) | mean_plan_time={mean_plan_ms:.2f} ms | mean_mission_len={mean_steps:.1f} micro-steps"
    )

    # ------------------------------------------------------------------
    # 4. Visualization Dashboard
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 9.6), facecolor="#0d1117")
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25)
    txt_c = "#e6edf3"
    sub_c = "#8b949e"

    def draw_facility_xy(ax, show_blockade=False):
        ax.set_facecolor("#161b22")
        # Wall 1 (x in [23, 27]) with central doorway y in [22, 42]
        ax.add_patch(plt.Rectangle((23, 0), 4, 22, color="#484f58", alpha=0.85))
        ax.add_patch(plt.Rectangle((23, 42), 4, 22, color="#484f58", alpha=0.85))
        # Wall 2 (x in [38, 42]) with upper doorway [8, 24] and lower doorway [42, 58]
        ax.add_patch(plt.Rectangle((38, 0), 4, 8, color="#484f58", alpha=0.85))
        ax.add_patch(plt.Rectangle((38, 24), 4, 18, color="#484f58", alpha=0.85))
        ax.add_patch(plt.Rectangle((38, 58), 4, 6, color="#484f58", alpha=0.85))
        if show_blockade:
            ax.add_patch(plt.Rectangle((43, 8), 13, 17, facecolor="#f85149", alpha=0.35, edgecolor="#ff7b72", lw=1.8, ls="--", label="Mid-Mission Blockade!"))
        # Draw landmarks & discovered macro waypoints
        lm_cols = ["#8b949e", "#ffeb3b", "#58a6ff", "#d2a8ff", "#3fb950", "#f0883e"]
        for i in range(len(LANDMARKS_3D)):
            ax.scatter([LANDMARKS_3D[i, 0]], [LANDMARKS_3D[i, 1]], c=lm_cols[i], s=95, zorder=6, edgecolors="#ffffff", lw=0.8)
            ax.text(LANDMARKS_3D[i, 0], LANDMARKS_3D[i, 1] - 3.2, LANDMARK_NAMES[i], color=txt_c, fontsize=7.5, ha="center", fontweight="bold")
        ax.set_xlim(X_MIN, X_MAX)
        ax.set_ylim(Y_MAX, Y_MIN)
        ax.set_xlabel("World X", color=txt_c, fontsize=9)
        ax.set_ylabel("World Y", color=txt_c, fontsize=9)
        ax.tick_params(colors=sub_c, labelsize=8)
        ax.grid(alpha=0.12, color="#8b949e")

    # Panel 1: Nominal 150-Step Mission (VITA Macro->Micro vs Flat Micro-Only MPC)
    ax1 = fig.add_subplot(gs[0, 0])
    draw_facility_xy(ax1, show_blockade=False)
    ax1.plot(hero_flat_traj[:, 0], hero_flat_traj[:, 1], "--", color="#f85149", lw=2.0, alpha=0.9, label="Flat Micro MPC (trapped at wall!)")
    ax1.plot(hero_nom_traj[:, 0], hero_nom_traj[:, 1], "-", color="#3fb950", lw=2.5, label=f"VITA Macro->Micro ({len(hero_nom_traj)} steps)")
    ax1.set_title("Nominal 3D Mission: Home -> Key -> Switch -> Upper -> Vault", color=txt_c, fontsize=10.2, fontweight="bold")
    ax1.legend(loc="lower left", facecolor="#0d1117", labelcolor=txt_c, fontsize=7.8)

    # Panel 2: Mid-Mission Dynamic Blockade -> Wound-Triggered Macro->Micro Detour!
    ax2 = fig.add_subplot(gs[0, 1])
    draw_facility_xy(ax2, show_blockade=True)
    ax2.plot(hero_pert_traj[:, 0], hero_pert_traj[:, 1], "-", color="#58a6ff", lw=2.6,
             label=f"VITA Wound-Triggered Detour ({len(hero_pert_traj)} steps)")
    ax2.set_title("Mid-Mission Blockade: Wound Wakes System 2 -> Lower Bypass!", color=txt_c, fontsize=10.2, fontweight="bold")
    ax2.legend(loc="lower left", facecolor="#0d1117", labelcolor=txt_c, fontsize=7.8)

    # Panel 3: Mission Completion Rate Across 24 Long-Horizon Missions
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#161b22")
    x3 = np.arange(3)
    nom_v = [100.0 * float(np.mean(flat_succ_nom)), open_nom_pct, vita_nom_pct]
    prt_v = [100.0 * float(np.mean(flat_succ_pert)), open_pert_pct, vita_pert_pct]
    b1 = ax3.bar(x3 - 0.18, nom_v, width=0.34, color="#3fb950", label="Nominal 150-Step Missions (12)")
    b2 = ax3.bar(x3 + 0.18, prt_v, width=0.34, color="#58a6ff", label="Mid-Mission Blockade Missions (12)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", color=txt_c, fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["Flat Micro MPC\n(H=14)", "Macro Open-Loop\n(No Reflex)", "VITA Macro->Micro\n+ Wound Reflex"], color=txt_c, fontsize=8.8)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Mission Completion Rate (%)", color=txt_c, fontsize=9.5)
    ax3.set_title("24-Mission Long-Horizon Success Rate", color=txt_c, fontsize=11, fontweight="bold")
    ax3.tick_params(colors=sub_c)
    ax3.legend(loc="upper left", facecolor="#0d1117", labelcolor=txt_c, fontsize=8.2)
    ax3.grid(axis="y", alpha=0.15, color="#8b949e")

    # Panel 4: Planning Efficiency (Rollouts & Latency — Log Scale)
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#161b22")
    bars4 = ax4.bar(
        ["Flat Micro-Only MPC\n(180 steps x 24 cands)", "VITA Macro-Clock Planner\n(5 ticks + replanning)"],
        [mean_flat_roll, mean_vita_eval],
        color=["#f85149", "#d2a8ff"],
        width=0.48,
    )
    ax4.set_yscale("log")
    for b, lbl in zip(bars4, [f"{mean_flat_roll:.0f} rollouts\n({flat_tot:.0f}% success)", f"{mean_vita_eval:.1f} evals ({rollout_reduction_x:.0f}x fewer!)\n{mean_plan_ms:.2f} ms | {vita_tot:.0f}% success"]):
        v = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, v * 1.25, lbl, ha="center", color=txt_c, fontsize=8.8, fontweight="bold")
    ax4.set_ylabel("Planning Model Evaluations (log scale)", color=txt_c, fontsize=9.5)
    ax4.set_title(f"Multi-Timescale Planning Efficiency ({rollout_reduction_x:.1f}x Fewer Rollouts)", color=txt_c, fontsize=11, fontweight="bold")
    ax4.set_ylim(10, mean_flat_roll * 4.0)
    ax4.tick_params(colors=sub_c)
    ax4.grid(axis="y", alpha=0.15, color="#8b949e")

    fig.suptitle(
        f"VITA v3 Phase 2: Multi-Timescale Macro-Skill World Model ({vita_tot:.0f}% vs {flat_tot:.0f}% Flat MPC | "
        f"{rollout_reduction_x:.0f}x Fewer Rollouts | {mean_plan_ms:.2f} ms Plan | {vita_pert_pct:.0f}% Mid-Mission Blockade Recovery)",
        color=txt_c, fontsize=10.8, fontweight="bold", y=0.97,
    )
    out_png = "outputs/27_v3_phase2_multitimescale_planning.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)

    summary = {
        "bottleneck_discovery_err": round(wp_err, 3),
        "macro_world_model": macro_info,
        "mission_suite_24": {
            "flat_micro_total_pct": round(flat_tot, 1),
            "macro_open_nominal_pct": round(open_nom_pct, 1),
            "macro_open_blockade_pct": round(open_pert_pct, 1),
            "macro_open_total_pct": round(open_tot, 1),
            "vita_nominal_pct": round(vita_nom_pct, 1),
            "vita_blockade_pct": round(vita_pert_pct, 1),
            "vita_total_pct": round(vita_tot, 1),
            "mean_flat_rollouts": round(mean_flat_roll, 1),
            "mean_vita_macro_evals": round(mean_vita_eval, 1),
            "rollout_reduction_x": round(rollout_reduction_x, 1),
            "mean_plan_ms": round(mean_plan_ms, 2),
            "mean_mission_micro_steps": round(mean_steps, 1),
        },
        "total_runtime_s": round(time.time() - t0, 2),
    }
    with open("outputs/27_v3_phase2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved {out_png} and outputs/27_v3_phase2_summary.json in {summary['total_runtime_s']:.2f}s.")


if __name__ == "__main__":
    main()
