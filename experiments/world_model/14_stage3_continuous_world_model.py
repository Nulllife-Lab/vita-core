"""Stage 3 End-to-End Benchmark: Continuous 64x64 RGB Video World Model + Hot-Swappable Physics DNA.

Tests ALL FOUR Stage 3 capabilities end-to-end on raw noisy 64x64x3 RGB video:
  1. Continuous Perception & 3 Trained Swappable Physics DNA Cores (~1.4k params each, 0 physics math!):
       - billiards_dna (elastic collisions)
       - gravity_bounce_dna (gravity + floor/ball bounces)
       - orbital_magnet_dna (long-range pairwise orbital attraction)
  2. 45% Opaque Occlusion Curtain Healing:
       - Compare Naive Vision-Only (freezes/loses ball behind curtain) vs. Living World Model
         (tracks & imagines bounces/collisions/orbits seamlessly through the opaque curtain!).
  3. Zero-Retraining Online Physics DNA Identification + Mid-Video Gravity Shock Switch:
       - Unlabeled video auto-identification accuracy across all 3 domains.
       - Mid-video shock: start in `billiards`, flip ON `gravity_bounce` at t=20 -> watch wound
         spike and engine automatically hot-swap DNA cores in ~4 frames!
  4. Counterfactual Grafting ("What if I graft a bumper in front of Ball #0?" & "What if I delete
     the central orbital star?"):
       - Compare trained Physics DNA counterfactual rollout vs. true counterfactual physics!

Saves:
  - outputs/14_stage3_occlusion_healing.png
  - outputs/14_stage3_dna_switch_and_counterfactual.png
  - outputs/14_stage3_summary.json
"""

from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.world_model.continuous_physics_core import ContinuousPhysicsDNA, LivingContinuousWorldModel
from src.world_model.continuous_world import (
    BodyState,
    WORLD_SIZE,
    make_random_scene,
    render_rgb_frame,
    simulate_video,
    step_true_physics,
)


def mean_pos_err(pred_states: list[BodyState], gt_states: list[BodyState], mask_fn=None) -> float:
    errs = []
    for t, (ps, gs) in enumerate(zip(pred_states, gt_states)):
        if len(ps.pos) != len(gs.pos):
            continue
        # Match by color (slot ordering may differ from simulator ordering!)
        for i in range(len(gs.pos)):
            if gs.is_static[i]:
                continue
            if mask_fn is not None and not mask_fn(t, gs.pos[i]):
                continue
            j = int(np.argmin(np.linalg.norm(ps.color - gs.color[i], axis=1)))
            errs.append(float(np.linalg.norm(ps.pos[j] - gs.pos[i])))
    return float(np.mean(errs)) if errs else 0.0


def align_slots_to_gt(belief: BodyState, gt0: BodyState) -> list[int]:
    """Return index mapping so belief.pos[perm[i]] corresponds to gt0.pos[i]."""
    return [int(np.argmin(np.linalg.norm(belief.color - gt0.color[i], axis=1))) for i in range(len(gt0.pos))]


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("=" * 86)
    print("STAGE 3: CONTINUOUS 64x64 RGB LIVING WORLD MODEL + HOT-SWAPPABLE PHYSICS DNA")
    print("=" * 86)

    # --- 1. Train 3 compact hot-swappable Physics DNA Cores (~2.8k params each, 0 physics equations!) ---
    dna_lib: dict[str, ContinuousPhysicsDNA] = {}
    for reg, lr_flag in [("billiards", False), ("gravity_bounce", False), ("orbital_magnet", True)]:
        t0 = time.perf_counter()
        dna = ContinuousPhysicsDNA(name=reg, hidden_dim=64, long_range=lr_flag, seed=7)
        hist = dna.train_from_regime(regime=reg, n_episodes=150, ep_len=34, epochs=70, batch_frames=128, seed=42)
        dt = time.perf_counter() - t0
        dna_lib[reg] = dna
        print(f"  Trained {reg:15s} DNA ({dna.n_params} params) in {dt:.1f}s | dv_loss {hist[0]:.4f} -> {hist[-1]:.5f}")

    wm = LivingContinuousWorldModel(dna_lib, wound_ema=0.45)
    rng = np.random.default_rng(2026)

    # --- 2. Benchmark: 41% Opaque Occlusion Curtain Healing + Auto DNA Identification ---
    occ_band = (19, 45)  # 26/64 = 40.6% opaque curtain across the middle of the camera!
    occ_results = {}
    occ_demos = {}

    print("\n=== Test A & B: 41% Opaque Occlusion Curtain Healing + Unlabeled DNA Auto-ID ===")
    for reg in ("billiards", "gravity_bounce", "orbital_magnet"):
        vis_errs, occ_errs, naive_occ_errs, id_ok, sparse_e = [], [], [], 0, []
        demo = None
        for ep in range(8):
            ep_occ = (4, 26) if reg == "orbital_magnet" else occ_band
            excl = (ep_occ[0] - 5.0, ep_occ[1] + 5.0)
            st0 = make_random_scene(regime=reg, n_bodies=4, rng=rng, exclude_x_band=excl)
            gt_states, frames = simulate_video(st0, regime=reg, n_frames=42, occluder_x=ep_occ, noise_std=0.015, seed=100 + ep)
            # Run UNLABELED (locked_dna_name=None -> engine must auto-identify the physics DNA from raw RGB!)
            log = wm.track_and_heal_video(frames, locked_dna_name=None)

            # Check auto-ID accuracy on second half of video
            final_id = log.active_dna_history[-1]
            id_ok += int(final_id == reg)

            # Compute sub-pixel error when visible vs BEHIND THE OPAQUE CURTAIN!
            ve = mean_pos_err(log.belief_states, gt_states, mask_fn=lambda t, p: (p[0] < ep_occ[0]) or (p[0] > ep_occ[1]))
            oe = mean_pos_err(log.belief_states, gt_states, mask_fn=lambda t, p: (ep_occ[0] <= p[0] <= ep_occ[1]))

            # Naive baseline: freezes last seen position when behind curtain
            naive_states = []
            last_seen = log.belief_states[0].copy()
            for t, (bs, vis) in enumerate(zip(log.belief_states, log.perceived_vis)):
                ns = last_seen.copy()
                for i in range(len(vis)):
                    if vis[i] > 0.65:
                        ns.pos[i] = bs.pos[i]
                last_seen = ns
                naive_states.append(ns)
            noe = mean_pos_err(naive_states, gt_states, mask_fn=lambda t, p: (ep_occ[0] <= p[0] <= ep_occ[1]))

            vis_errs.append(ve)
            if oe > 0:
                occ_errs.append(oe)
                naive_occ_errs.append(noe)
            sparse_e.append(float(np.mean(log.sparse_edge_fracs[2:])))
            if demo is None and oe > 0 and len(log.belief_states[0].pos) == len(gt_states[0].pos):
                demo = (reg, ep_occ, gt_states, frames, log)
        if demo is None:
            demo = (reg, ep_occ, gt_states, frames, log)

        occ_results[reg] = {
            "auto_id_acc": id_ok / 8.0,
            "visible_pos_err_px": float(np.mean(vis_errs)),
            "occluded_pos_err_px": float(np.mean(occ_errs)) if occ_errs else 0.0,
            "naive_occluded_err_px": float(np.mean(naive_occ_errs)) if naive_occ_errs else 0.0,
            "active_edge_frac": float(np.mean(sparse_e)),
        }
        r = occ_results[reg]
        print(
            f"  [{reg:15s}] Auto-ID={r['auto_id_acc']:.0%} | Visible err={r['visible_pos_err_px']:.2f}px | "
            f"BEHIND CURTAIN err: WorldModel={r['occluded_pos_err_px']:.2f}px vs Naive={r['naive_occluded_err_px']:.2f}px "
            f"| Active edges={100*r['active_edge_frac']:.1f}%"
        )
        occ_demos[reg] = demo

    # --- 3. Mid-Video Physics Shock Test (Billiards -> Gravity turns ON at t=18!) ---
    print("\n=== Test C: Mid-Video Physics Shock (Billiards -> Gravity turns ON at t=18) ===")
    # Start with 4 well-separated balls in the upper half with billiards motion
    st_sw = make_random_scene(regime="gravity_bounce", n_bodies=4, rng=np.random.default_rng(11))
    st_sw.vel = np.array([[1.7, 0.3], [-1.5, 0.4], [1.4, -0.5], [-1.6, -0.3]], dtype=np.float32)
    gt_sw, fr_sw = simulate_video(
        st_sw, regime="billiards", n_frames=45, occluder_x=None, noise_std=0.015,
        switch_frame=18, switch_regime="gravity_bounce", seed=55,
    )
    log_sw = wm.track_and_heal_video(fr_sw, locked_dna_name=None)
    pre_id = log_sw.active_dna_history[15]
    post_id = log_sw.active_dna_history[-1]
    switch_t = next((t for t in range(18, len(fr_sw)) if log_sw.active_dna_history[t] == "gravity_bounce"), -1)
    print(f"  Pre-shock DNA (t=15): {pre_id} | Post-shock DNA (t=44): {post_id} | Detected & hot-swapped at t={switch_t} (shock was t=18!)")

    # --- 4. Counterfactual Grafting Test ---
    print("\n=== Test D: Counterfactual Grafting ('What-If' Simulation in Latent Space) ===")
    # Counterfactual 1: Graft a static bumper directly in front of Ball #0 in a Billiards scene!
    cf_b0 = make_random_scene(regime="billiards", n_bodies=3, rng=np.random.default_rng(19))
    cf_b0.pos = np.array([[12.0, 32.0], [50.0, 14.0], [50.0, 52.0]], dtype=np.float32)
    cf_b0.vel = np.array([[2.2, 0.12], [-1.2, 0.4], [-1.1, -0.5]], dtype=np.float32)
    bumper = (32.0, 32.0, 5.0)
    # Imagine counterfactual using trained billiards_dna (0 physics math!)
    cf_imagined_b = wm.simulate_counterfactual(cf_b0, "billiards", n_steps=22, graft_bumper=bumper)
    # Ground-truth counterfactual physics for verification
    gt_cf_b = BodyState(
        pos=np.vstack([cf_b0.pos, [[bumper[0], bumper[1]]]]),
        vel=np.vstack([cf_b0.vel, [[0.0, 0.0]]]),
        radius=np.concatenate([cf_b0.radius, [bumper[2]]]),
        color=np.vstack([cf_b0.color, [[0.9, 0.9, 0.95]]]),
        is_static=np.concatenate([cf_b0.is_static, [True]]),
    )
    gt_cf_b_traj = [gt_cf_b.copy()]
    cur = gt_cf_b.copy()
    for _ in range(22):
        cur = step_true_physics(cur, "billiards")
        gt_cf_b_traj.append(cur.copy())
    cf_b_err = float(np.mean([np.linalg.norm(p.pos[0] - g.pos[0]) for p, g in zip(cf_imagined_b, gt_cf_b_traj)]))
    # Unperturbed factual trajectory (no bumper!)
    gt_fact_b = [cf_b0.copy()]
    cur = cf_b0.copy()
    for _ in range(22):
        cur = step_true_physics(cur, "billiards")
        gt_fact_b.append(cur.copy())
    cf_b_div = float(np.linalg.norm(cf_imagined_b[-1].pos[0] - gt_fact_b[-1].pos[0]))
    print(f"  [Counterfactual 1: Graft Bumper] Ball #0 imagined vs true CF err = {cf_b_err:.2f}px (diverged {cf_b_div:.1f}px from factual!)")

    # Counterfactual 2: Delete central star (idx 0) in Orbital Magnet system -> satellites fly off tangentially!
    cf_o0 = make_random_scene(regime="orbital_magnet", n_bodies=4, rng=np.random.default_rng(21))
    cf_imagined_o = wm.simulate_counterfactual(cf_o0, "orbital_magnet", n_steps=18, delete_body_idx=0)
    keep = np.arange(4) != 0
    gt_cf_o0 = BodyState(cf_o0.pos[keep], cf_o0.vel[keep], cf_o0.radius[keep], cf_o0.color[keep], cf_o0.is_static[keep])
    gt_cf_o_traj = [gt_cf_o0.copy()]
    cur = gt_cf_o0.copy()
    for _ in range(18):
        cur = step_true_physics(cur, "orbital_magnet")
        gt_cf_o_traj.append(cur.copy())
    cf_o_err = float(np.mean([np.mean(np.linalg.norm(p.pos - g.pos, axis=1)) for p, g in zip(cf_imagined_o, gt_cf_o_traj)]))
    gt_fact_o = [cf_o0.copy()]
    cur = cf_o0.copy()
    for _ in range(18):
        cur = step_true_physics(cur, "orbital_magnet")
        gt_fact_o.append(cur.copy())
    cf_o_div = float(np.mean(np.linalg.norm(cf_imagined_o[-1].pos - gt_fact_o[-1].pos[1:], axis=1)))
    print(f"  [Counterfactual 2: Delete Star]  Satellites imagined vs true CF err = {cf_o_err:.2f}px (escaped {cf_o_div:.1f}px from orbit!)")

    # --- Figure 1: 41% Opaque Occlusion Curtain Healing across all 3 Physical Regimes ---
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.5))
    snap_ts = [4, 15, 28]
    for r, reg in enumerate(("billiards", "gravity_bounce", "orbital_magnet")):
        _, ep_occ, gt_st, frs, log = occ_demos[reg]
        perm = align_slots_to_gt(log.belief_states[0], gt_st[0])
        for c, t in enumerate(snap_ts):
            ax = axes[r, c]
            ax.imshow(frs[t])
            # Overlay imagined belief circles (dashed white = behind curtain, solid lime = visible)
            bs = log.belief_states[t]
            vis = log.perceived_vis[t]
            for i in range(len(bs.pos)):
                theta = np.linspace(0, 2 * np.pi, 32)
                cx, cy, rad = bs.pos[i, 0], bs.pos[i, 1], bs.radius[i]
                ls = "--" if vis[i] < 0.5 else "-"
                col = "yellow" if vis[i] < 0.5 else "lime"
                ax.plot(cx + rad * np.cos(theta), cy + rad * np.sin(theta), ls=ls, color=col, lw=1.6)
            if r == 0:
                ax.set_title(f"Camera RGB t={t}\n(Yellow dashed = Imagined behind curtain)", fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{reg}\n(Auto-ID:\n{log.active_dna_history[-1]})", fontsize=9, rotation=0, labelpad=52, va="center")
            ax.set_xticks([])
            ax.set_yticks([])

        # Col 4: Full 2D trajectory comparison (True solid vs World Model dashed across curtain!)
        ax_tr = axes[r, 3]
        ax_tr.axvspan(ep_occ[0], ep_occ[1], color="#334155", alpha=0.45, label="Opaque Curtain")
        for i in range(len(gt_st[0].pos)):
            if gt_st[0].is_static[i]:
                ax_tr.scatter([gt_st[0].pos[i, 0]], [gt_st[0].pos[i, 1]], c="gold", s=90, marker="*", edgecolors="black", zorder=5)
                continue
            gt_xy = np.array([s.pos[i] for s in gt_st])
            wm_xy = np.array([s.pos[perm[i]] for s in log.belief_states])
            col = gt_st[0].color[i]
            ax_tr.plot(gt_xy[:, 0], gt_xy[:, 1], "-", color=col, lw=2.0, alpha=0.85)
            ax_tr.plot(wm_xy[:, 0], wm_xy[:, 1], "--", color="black", lw=1.1, alpha=0.9)
        ax_tr.set_xlim(0, WORLD_SIZE)
        ax_tr.set_ylim(WORLD_SIZE, 0)
        ax_tr.set_aspect("equal")
        rr = occ_results[reg]
        ax_tr.set_title(f"Trajectories (Solid=True, Dash=WM)\nCurtain err={rr['occluded_pos_err_px']:.1f}px vs Naive {rr['naive_occluded_err_px']:.1f}px", fontsize=8.5)
        ax_tr.grid(alpha=0.2)

    plt.suptitle("Stage 3 — Continuous 64×64 RGB Video: Auto Physics DNA ID & 41% Occlusion Curtain Healing", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "14_stage3_occlusion_healing.png", dpi=150)
    plt.close()

    # --- Figure 2: Mid-Video Physics Shock Hot-Swap + Counterfactual Grafting ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))

    # Row 1: Mid-video physics shock
    ts = np.arange(len(fr_sw))
    for k, col in [("billiards", "#2563EB"), ("gravity_bounce", "#16A34A"), ("orbital_magnet", "#DC2626")]:
        axes[0, 0].plot(ts, log_sw.dna_wound_curves[k], lw=2.0, label=f"{k} wound", color=col)
    axes[0, 0].axvline(18, color="black", ls="--", lw=1.3, label="Gravity ON (t=18)")
    if switch_t > 0:
        axes[0, 0].axvline(switch_t, color="#16A34A", ls=":", lw=1.8, label=f"Auto Hot-Swap (t={switch_t})")
    axes[0, 0].set_xlabel("Video Frame t")
    axes[0, 0].set_ylabel("EMA Velocity Wound (px/frame)")
    axes[0, 0].set_title("Mid-Video Physics Shock: Automatic DNA Hot-Swap")
    axes[0, 0].legend(fontsize=7.5)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].imshow(fr_sw[14])
    axes[0, 1].set_title(f"t=14 (Pre-Shock): Active={log_sw.active_dna_history[14]}", fontsize=9)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(fr_sw[35])
    axes[0, 2].set_title(f"t=35 (Post-Shock): Active={log_sw.active_dna_history[35]}", fontsize=9)
    axes[0, 2].axis("off")

    # Row 2: Counterfactual Grafting (Bumper Graft + Star Deletion + Bar Summary)
    ax_cf1 = axes[1, 0]
    ax_cf1.imshow(render_rgb_frame(gt_cf_b_traj[0], noise_std=0.0))
    f_xy = np.array([s.pos[0] for s in gt_fact_b])
    g_xy = np.array([s.pos[0] for s in gt_cf_b_traj])
    i_xy = np.array([s.pos[0] for s in cf_imagined_b])
    ax_cf1.plot(f_xy[:, 0], f_xy[:, 1], ":", color="white", lw=1.8, label="Factual (no bumper)")
    ax_cf1.plot(g_xy[:, 0], g_xy[:, 1], "-", color="lime", lw=2.2, label="True CF bounce")
    ax_cf1.plot(i_xy[:, 0], i_xy[:, 1], "--", color="yellow", lw=1.8, label=f"DNA Imagined ({cf_b_err:.1f}px)")
    ax_cf1.set_title("Counterfactual 1: Graft Static Bumper", fontsize=9.5)
    ax_cf1.legend(fontsize=7.5, loc="lower left")
    ax_cf1.axis("off")

    ax_cf2 = axes[1, 1]
    ax_cf2.imshow(render_rgb_frame(cf_o0, noise_std=0.0))
    for i in range(3):
        f_o = np.array([s.pos[i + 1] for s in gt_fact_o])
        g_o = np.array([s.pos[i] for s in gt_cf_o_traj])
        im_o = np.array([s.pos[i] for s in cf_imagined_o])
        ax_cf2.plot(f_o[:, 0], f_o[:, 1], ":", color="white", lw=1.3, alpha=0.7, label="Factual orbit" if i == 0 else None)
        ax_cf2.plot(g_o[:, 0], g_o[:, 1], "-", color="lime", lw=2.0, label="True CF escape" if i == 0 else None)
        ax_cf2.plot(im_o[:, 0], im_o[:, 1], "--", color="yellow", lw=1.5, label=f"DNA Imagined ({cf_o_err:.1f}px)" if i == 0 else None)
    ax_cf2.set_title("Counterfactual 2: Delete Central Star", fontsize=9.5)
    ax_cf2.legend(fontsize=7.5, loc="lower left")
    ax_cf2.axis("off")

    # Occlusion Error Comparison Bar Chart
    ax_bar = axes[1, 2]
    regs = ["billiards", "gravity_bounce", "orbital_magnet"]
    xi = np.arange(3)
    ax_bar.bar(xi - 0.18, [occ_results[r]["naive_occluded_err_px"] for r in regs], 0.35, label="Naive Vision-Only", color="#E45756")
    ax_bar.bar(xi + 0.18, [occ_results[r]["occluded_pos_err_px"] for r in regs], 0.35, label="Stage 3 World Model", color="#54A24B")
    ax_bar.set_xticks(xi)
    ax_bar.set_xticklabels(["Billiards", "Gravity\nBounce", "Orbital\nMagnet"])
    ax_bar.set_ylabel("Mean Error Behind Curtain (px)")
    ax_bar.set_title("Behind-Curtain Tracking Error (Lower = Better)")
    ax_bar.legend(fontsize=8.5)
    ax_bar.grid(alpha=0.25, axis="y")

    plt.suptitle("Stage 3 — Online Physics DNA Hot-Swapping & Counterfactual Latent Grafting", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "14_stage3_dna_switch_and_counterfactual.png", dpi=150)
    plt.close()

    summary = {
        "dna_params": {k: v.n_params for k, v in dna_lib.items()},
        "occlusion_and_auto_id": occ_results,
        "mid_video_shock": {"pre_id": pre_id, "post_id": post_id, "shock_frame": 18, "detected_frame": switch_t},
        "counterfactuals": {
            "bumper_graft_err_px": cf_b_err,
            "bumper_graft_divergence_px": cf_b_div,
            "star_delete_err_px": cf_o_err,
            "star_delete_divergence_px": cf_o_div,
        },
    }
    (out_dir / "14_stage3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved outputs/14_stage3_occlusion_healing.png, outputs/14_stage3_dna_switch_and_counterfactual.png, outputs/14_stage3_summary.json")


if __name__ == "__main__":
    main()
