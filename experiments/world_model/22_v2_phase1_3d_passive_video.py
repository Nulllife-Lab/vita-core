"""VITA v2 — Phase 1 Verification:
3D Continuous Open-World Perspective Perception, Passive-Video Observational DNA Distillation,
Zero-Shot 3D Hybrid Composition, and 3D Depth-Occlusion Healing.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.world_model.world_3d import (
    BodyState3D,
    DEFAULT_FOCAL,
    DEFAULT_IMG_SIZE,
    DEFAULT_RADIUS,
    PALETTE_3D,
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    Z_MAX,
    Z_MIN,
    compute_3d_field_accel,
    project_point_3d,
    render_perspective_3d,
    rollout_3d,
    sample_random_state_3d,
)
from src.world_model.perception_3d import (
    ComposedPhysicsDNA3D,
    OnlineMultiDNA3DWorldModel,
    Perspective3DSlotPerceptor,
    train_base_3d_dna,
    train_residual_3d_from_passive_video,
)


def match_slots_to_gt(pred_pos: np.ndarray, gt_pos: np.ndarray) -> np.ndarray:
    """Hungarian-free small-N exact permutation matching for evaluation ONLY."""
    from itertools import permutations
    N = gt_pos.shape[0]
    best_perm = None
    best_err = 1e9
    for perm in permutations(range(pred_pos.shape[0]), N):
        err = float(np.sum(np.linalg.norm(pred_pos[list(perm)] - gt_pos, axis=-1)))
        if err < best_err:
            best_err = err
            best_perm = perm
    return np.array(best_perm, dtype=int)


def main():
    t0 = time.time()
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)
    rng = np.random.default_rng(2026)

    print("=" * 72)
    print("VITA v2 — PHASE 1: 3D PERSPECTIVE PERCEPTION & PASSIVE-VIDEO DNA")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Train Base 3D DNA (inertia + 6-wall bounce + 3D sphere collision)
    # ------------------------------------------------------------------
    print("\n[1/4] Training BasePhysicsDNA3D (3D inertia, 6 walls, 3D collisions)...")
    t_b = time.time()
    base_dna, base_info = train_base_3d_dna(n_episodes=120, steps_per_ep=35, epochs=65, seed=42)
    print(f"  Base 3D DNA trained in {time.time() - t_b:.2f}s | params={base_info['n_params']} | val_dv_rmse={base_info['val_dv_rmse']:.4f}")

    # ------------------------------------------------------------------
    # 2. Benchmark 1: Zero-Seed 3D Perspective Discovery & Depth Lifting
    # ------------------------------------------------------------------
    print("\n[2/4] Benchmark 1: Zero-seed 3D discovery from noisy 128x128x3 perspective RGB...")
    disc_exact = 0
    xy_errs, z_errs, xyz_errs = [], [], []
    n_disc_trials = 20
    for _ in range(n_disc_trials):
        st = sample_random_state_3d(rng, n_bodies=3, avoid_screen_overlap=True)
        frame = render_perspective_3d(st, noise_std=0.014, rng=rng)
        perc = Perspective3DSlotPerceptor()
        ob = perc.discover_slots(frame)
        if perc.n_slots == 3:
            disc_exact += 1
            perm = match_slots_to_gt(ob["pos3d"], st.pos)
            p_matched = ob["pos3d"][perm]
            diff = p_matched - st.pos
            xy_errs.extend(np.linalg.norm(diff[:, :2], axis=-1).tolist())
            z_errs.extend(np.abs(diff[:, 2]).tolist())
            xyz_errs.extend(np.linalg.norm(diff, axis=-1).tolist())

    disc_rate = 100.0 * disc_exact / n_disc_trials
    mean_xy = float(np.mean(xy_errs))
    mean_z = float(np.mean(z_errs))
    mean_xyz = float(np.mean(xyz_errs))
    print(f"  Zero-seed 3D slot discovery: {disc_exact}/{n_disc_trials} ({disc_rate:.1f}%)")
    print(f"  Monocular 3D reconstruction error: XY={mean_xy:.2f} | Depth-Z={mean_z:.2f} | Full-3D={mean_xyz:.2f} world units (arena 64x64x60)")

    # ------------------------------------------------------------------
    # 3. Benchmark 2: Passive Unlabeled Video Distillation of 3D Residual DNA
    # ------------------------------------------------------------------
    print("\n[3/4] Benchmark 2: Distilling 3D Residual DNA cores strictly from unlabeled noisy RGB videos...")
    regimes = {
        "3d_gravity_y": {"gravity_y": 1.0},
        "3d_wind_z": {"wind_z": 1.0},
        "3d_vortex_xy": {"vortex_xy": 1.0},
    }
    composed_dna = ComposedPhysicsDNA3D(base_dna)
    distill_metrics = {}

    # Fixed held-out 3D probe grid (no walls) to measure true force-field fidelity
    gx, gy, gz = np.meshgrid(
        np.linspace(14.0, 50.0, 5),
        np.linspace(14.0, 50.0, 5),
        np.linspace(60.0, 96.0, 4),
    )
    probe_pos = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)
    probe_vel = np.zeros_like(probe_pos)
    probe_static = np.zeros(len(probe_pos), dtype=bool)

    for core_name, w_dict in regimes.items():
        t_c = time.time()
        videos = []
        for _ in range(18):
            st0 = sample_random_state_3d(rng, n_bodies=3, speed_range=(0.8, 1.8), avoid_screen_overlap=True)
            roll = rollout_3d(st0, n_steps=34, weights=w_dict, noise_std=0.012, rng=rng, render=True)
            videos.append(roll["frames"])

        core, info = train_residual_3d_from_passive_video(
            name=core_name,
            videos=videos,
            base_dna=base_dna,
            accel_stride=3,
            epochs=130,
            lr=5e-3,
            seed=101,
        )
        composed_dna.add_core(core_name, core)

        # Evaluate learned passive-video field vs true 3D force law on held-out 3D grid
        gt_acc = compute_3d_field_accel(probe_pos, probe_vel, w_dict, probe_static)
        pred_acc = core.predict_np(probe_pos, probe_vel)
        rmse = float(np.sqrt(np.mean((pred_acc - gt_acc) ** 2)))
        cos_sim = float(
            np.sum(pred_acc * gt_acc) /
            max(float(np.linalg.norm(pred_acc) * np.linalg.norm(gt_acc)), 1e-8)
        )
        info["grid_rmse"] = rmse
        info["grid_cos_sim"] = cos_sim
        info["time_s"] = round(time.time() - t_c, 2)
        distill_metrics[core_name] = info
        print(
            f"  Distilled '{core_name}' in {info['time_s']:.2f}s | video_samples={info['n_samples']} "
            f"| params={info['n_params']} | val_wound: {info['val_before']:.4f} -> {info['val_after']:.4f} "
            f"(-{info['val_gain_pct']:.1f}%) | 3D_field_cos={cos_sim:.3f}, rmse={rmse:.4f}"
        )

    # ------------------------------------------------------------------
    # 4. Benchmark 3: Unseen 3D Hybrid + True 3D Depth-Occlusion Healing
    # ------------------------------------------------------------------
    print("\n[4/4] Benchmark 3: Unseen 3D hybrid (0.8x Gravity-Y + 1.0x Wind-Z) + 3D depth-occlusion healing...")
    hybrid_weights = {"gravity_y": 0.8, "wind_z": 1.0}
    # Opaque 3D pillar placed at z_front = 66: objects with z > 66 vanish behind it, objects with z < 66 pass in front!
    pillar_box = (27.0, 39.0, 12.0, 56.0, 66.0, 74.0)

    def run_occlusion_episode(init_state: BodyState3D, n_steps: int = 38, seed_ep: int = 777):
        ep_rng = np.random.default_rng(seed_ep)
        roll = rollout_3d(
            init_state, n_steps=n_steps, weights=hybrid_weights,
            occluder_box=pillar_box, noise_std=0.012, rng=ep_rng, render=True
        )
        frames = roll["frames"]
        gt_states = roll["states"]
        gt_vis = roll["visibilities"]  # (T, N)

        wm = OnlineMultiDNA3DWorldModel(composed_dna, accel_stride=3)
        out0 = wm.reset_on_frame0(frames[0])
        K = wm.perceptor.n_slots
        gt_pos0 = gt_states[0].pos
        perm = match_slots_to_gt(out0["belief_pos"], gt_pos0)

        T = len(frames)
        N = gt_pos0.shape[0]
        wm_traj = np.zeros((T, N, 3), dtype=np.float32)
        vis_only_traj = np.zeros((T, N, 3), dtype=np.float32)
        gt_traj = np.stack([s.pos for s in gt_states], axis=0)
        det_vis_hist = np.zeros((T, N), dtype=bool)
        w_hist = []

        # Vision-only baseline (same perceptor, holds last clean observed 3D pos when occluded)
        vo_perc = Perspective3DSlotPerceptor()
        vo0 = vo_perc.discover_slots(frames[0])
        vo_perm = match_slots_to_gt(vo0["pos3d"], gt_pos0)
        vo_last = vo0["pos3d"][vo_perm].copy()

        wm_traj[0] = out0["belief_pos"][perm]
        vis_only_traj[0] = vo_last
        det_vis_hist[0] = out0["visible"][perm]
        w_hist.append(dict(out0["weights"]))

        for t in range(1, T):
            out = wm.step(frames[t])
            wm_traj[t] = out["belief_pos"][perm]
            det_vis_hist[t] = out["visible"][perm]
            w_hist.append(dict(out["weights"]))

            vo_ob = vo_perc.observe_frame(frames[t], pred_pos3d=None)
            vo_pos = vo_ob["pos3d"][vo_perm]
            vo_v = vo_ob["visible"][vo_perm]
            for i in range(N):
                if vo_v[i]:
                    vo_last[i] = vo_pos[i]
            vis_only_traj[t] = vo_last.copy()

        # Occlusion error on truly occluded frames (gt_vis < 0.45)
        occ_mask = gt_vis < 0.45
        wm_errs = np.linalg.norm(wm_traj - gt_traj, axis=-1)
        vo_errs = np.linalg.norm(vis_only_traj - gt_traj, axis=-1)
        occ_wm = float(np.mean(wm_errs[occ_mask])) if np.any(occ_mask) else 0.0
        occ_vo = float(np.mean(vo_errs[occ_mask])) if np.any(occ_mask) else 0.0
        vis_wm = float(np.mean(wm_errs[~occ_mask]))
        return {
            "frames": frames,
            "gt_traj": gt_traj,
            "wm_traj": wm_traj,
            "vo_traj": vis_only_traj,
            "gt_vis": gt_vis,
            "det_vis": det_vis_hist,
            "w_hist": w_hist,
            "final_weights": w_hist[-1],
            "occ_count": int(np.sum(occ_mask)),
            "occ_wm_err": occ_wm,
            "occ_vo_err": occ_vo,
            "vis_wm_err": vis_wm,
        }

    # Hero 3D Occlusion Scene:
    #   Body 0 (red): starts left-upper-mid, moves right + deeper through gravity+wind, passes BEHIND the 3D pillar (z > 66)!
    #   Body 1 (green): starts right-upper-near (z=57), moves left IN FRONT of the pillar (z < 66) AND passes in front of Body 2!
    #   Body 2 (blue): starts left-lower-far (z=78), moves right-up BEHIND both the pillar and Body 1!
    hero_state = BodyState3D(
        pos=np.array([
            [11.0, 14.0, 70.0],
            [52.0, 18.0, 58.0],
            [13.0, 36.0, 82.0],
        ], dtype=np.float32),
        vel=np.array([
            [1.65, -0.45, 0.15],
            [-1.55, -0.30, -0.85],
            [1.55, -0.95, 0.05],
        ], dtype=np.float32),
        radius=np.full(3, DEFAULT_RADIUS, dtype=np.float32),
        color=PALETTE_3D[:3].copy(),
        is_static=np.zeros(3, dtype=bool),
    )
    hero_res = run_occlusion_episode(hero_state, n_steps=38, seed_ep=2026)

    # Multi-episode randomized 3D occlusion suite (10 episodes)
    suite_occ_wm, suite_occ_vo, suite_vis_wm = [], [], []
    suite_w_grav, suite_w_wind, suite_w_vort = [], [], []
    for ep in range(10):
        # Guaranteed left-to-right crossers behind the 3D pillar + one foreground body
        st_ep = BodyState3D(
            pos=np.array([
                [rng.uniform(9.0, 15.0), rng.uniform(14.0, 26.0), rng.uniform(69.0, 82.0)],
                [rng.uniform(48.0, 55.0), rng.uniform(14.0, 28.0), rng.uniform(56.0, 61.0)],
                [rng.uniform(10.0, 16.0), rng.uniform(34.0, 44.0), rng.uniform(76.0, 90.0)],
            ], dtype=np.float32),
            vel=np.array([
                [rng.uniform(1.3, 1.8), rng.uniform(-0.8, -0.1), rng.uniform(0.0, 0.4)],
                [rng.uniform(-1.6, -1.1), rng.uniform(-0.6, 0.1), rng.uniform(-0.2, 0.2)],
                [rng.uniform(1.2, 1.7), rng.uniform(-1.1, -0.4), rng.uniform(-0.2, 0.2)],
            ], dtype=np.float32),
            radius=np.full(3, DEFAULT_RADIUS, dtype=np.float32),
            color=PALETTE_3D[:3].copy(),
            is_static=np.zeros(3, dtype=bool),
        )
        res_ep = run_occlusion_episode(st_ep, n_steps=38, seed_ep=3000 + ep)
        if res_ep["occ_count"] > 0:
            suite_occ_wm.append(res_ep["occ_wm_err"])
            suite_occ_vo.append(res_ep["occ_vo_err"])
        suite_vis_wm.append(res_ep["vis_wm_err"])
        suite_w_grav.append(res_ep["final_weights"].get("3d_gravity_y", 0.0))
        suite_w_wind.append(res_ep["final_weights"].get("3d_wind_z", 0.0))
        suite_w_vort.append(res_ep["final_weights"].get("3d_vortex_xy", 0.0))

    mean_occ_wm = float(np.mean(suite_occ_wm))
    mean_occ_vo = float(np.mean(suite_occ_vo))
    occ_gain = 100.0 * (mean_occ_vo - mean_occ_wm) / max(mean_occ_vo, 1e-6)
    print(f"  Hero episode: occluded_obs={hero_res['occ_count']} | World-Model 3D err={hero_res['occ_wm_err']:.2f} vs Vision-Only={hero_res['occ_vo_err']:.2f}")
    print(f"  10-ep unseen hybrid suite:")
    print(f"    3D Occluded Error : World-Model={mean_occ_wm:.2f} vs Vision-Only={mean_occ_vo:.2f} (-{occ_gain:.1f}% error reduction!)")
    print(f"    3D Visible Error  : {float(np.mean(suite_vis_wm)):.2f} world units")
    print(
        f"    Inferred Weights  : grav_y={np.mean(suite_w_grav):.2f} (true 0.80) | "
        f"wind_z={np.mean(suite_w_wind):.2f} (true 1.00) | vortex={np.mean(suite_w_vort):.2f} (true 0.00)"
    )

    # Save Phase 1 models for Phase 4 reuse
    torch.save({
        "base_dna": base_dna.state_dict(),
        "residual_cores": {k: v.state_dict() for k, v in composed_dna.residual_cores.items()},
    }, "data/models/v2_phase1_3d_dna.pt")

    # ------------------------------------------------------------------
    # 5. Visualization Dashboard
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 10), facecolor="#0d1117")
    gs = fig.add_gridspec(2, 4, hspace=0.34, wspace=0.28)
    txt_c = "#e6edf3"
    sub_c = "#8b949e"

    # Top row: 4 perspective RGB snapshots across 3D occlusion with World Model belief overlays
    snap_ts = [0, 11, 18, 28]
    for col, ts in enumerate(snap_ts):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(hero_res["frames"][ts])
        for b in range(3):
            p_gt = hero_res["gt_traj"][ts, b]
            p_wm = hero_res["wm_traj"][ts, b]
            u_gt, v_gt = project_point_3d(p_gt)
            u_wm, v_wm = project_point_3d(p_wm)
            r_px = DEFAULT_FOCAL * DEFAULT_RADIUS / max(float(p_wm[2]), 1.0)
            is_occ = hero_res["gt_vis"][ts, b] < 0.45
            edge_c = "#ffeb3b" if is_occ else "#ffffff"
            ls = "--" if is_occ else "-"
            circ = plt.Circle((u_wm, v_wm), r_px, fill=False, edgecolor=edge_c, lw=1.8, linestyle=ls)
            ax.add_patch(circ)
            if is_occ:
                ax.scatter([u_gt], [v_gt], c="#ff4d6d", marker="x", s=45, linewidths=1.8, zorder=5)
        n_occ_t = int(np.sum(hero_res["gt_vis"][ts] < 0.45))
        tag = f"t={ts} ({n_occ_t} behind 3D pillar)" if n_occ_t > 0 else f"t={ts} (all visible)"
        ax.set_title(tag, color=txt_c, fontsize=10, fontweight="bold")
        ax.axis("off")

    # Bottom-left: Top-down 3D Depth (X vs Z) trajectory showing healing behind 3D pillar!
    ax_xz = fig.add_subplot(gs[1, 0])
    ax_xz.set_facecolor("#161b22")
    x0, x1, _, _, zf, zb = pillar_box
    ax_xz.add_patch(plt.Rectangle((x0, zf), x1 - x0, zb - zf, color="#484f58", alpha=0.85, label="3D Pillar"))
    cols_hex = ["#ff5c5c", "#3ddc84", "#4da6ff"]
    for b in range(3):
        ax_xz.plot(hero_res["gt_traj"][:, b, 0], hero_res["gt_traj"][:, b, 2], "-", color=cols_hex[b], lw=2.2, alpha=0.95, label=f"GT Body {b}" if b == 0 else None)
        ax_xz.plot(hero_res["wm_traj"][:, b, 0], hero_res["wm_traj"][:, b, 2], "--", color="#ffffff", lw=1.4, alpha=0.9, label="VITA 3D WM" if b == 0 else None)
    ax_xz.set_xlim(X_MIN, X_MAX)
    ax_xz.set_ylim(Z_MIN, Z_MAX)
    ax_xz.set_xlabel("World X", color=txt_c, fontsize=9)
    ax_xz.set_ylabel("Depth Z (away from cam)", color=txt_c, fontsize=9)
    ax_xz.set_title("Top-Down 3D (X, Z) Healing Behind Pillar", color=txt_c, fontsize=10, fontweight="bold")
    ax_xz.tick_params(colors=sub_c, labelsize=8)
    ax_xz.legend(loc="lower right", fontsize=7.5, facecolor="#0d1117", labelcolor=txt_c)

    # Bottom-mid-left: Side-view 3D (X vs Y) trajectory
    ax_xy = fig.add_subplot(gs[1, 1])
    ax_xy.set_facecolor("#161b22")
    ax_xy.add_patch(plt.Rectangle((x0, pillar_box[2]), x1 - x0, pillar_box[3] - pillar_box[2], color="#484f58", alpha=0.45))
    for b in range(3):
        ax_xy.plot(hero_res["gt_traj"][:, b, 0], hero_res["gt_traj"][:, b, 1], "-", color=cols_hex[b], lw=2.2)
        ax_xy.plot(hero_res["wm_traj"][:, b, 0], hero_res["wm_traj"][:, b, 1], "--", color="#ffffff", lw=1.4)
        ax_xy.plot(hero_res["vo_traj"][:, b, 0], hero_res["vo_traj"][:, b, 1], ":", color="#ff7b72", lw=1.2, alpha=0.75, label="Vision-Only" if b == 0 else None)
    ax_xy.set_xlim(X_MIN, X_MAX)
    ax_xy.set_ylim(Y_MAX, Y_MIN)
    ax_xy.set_xlabel("World X", color=txt_c, fontsize=9)
    ax_xy.set_ylabel("World Y (Gravity +Y)", color=txt_c, fontsize=9)
    ax_xy.set_title("Front-View 3D (X, Y) vs Vision-Only", color=txt_c, fontsize=10, fontweight="bold")
    ax_xy.tick_params(colors=sub_c, labelsize=8)
    ax_xy.legend(loc="lower right", fontsize=7.5, facecolor="#0d1117", labelcolor=txt_c)

    # Bottom-mid-right: Online DNA Weight Inference from Raw Perspective Video
    ax_w = fig.add_subplot(gs[1, 2])
    ax_w.set_facecolor("#161b22")
    ts_axis = np.arange(len(hero_res["w_hist"]))
    w_g = [w.get("3d_gravity_y", 0.0) for w in hero_res["w_hist"]]
    w_z = [w.get("3d_wind_z", 0.0) for w in hero_res["w_hist"]]
    w_v = [w.get("3d_vortex_xy", 0.0) for w in hero_res["w_hist"]]
    ax_w.plot(ts_axis, w_g, color="#58a6ff", lw=2.2, label="3d_gravity_y (true 0.8)")
    ax_w.axhline(0.8, color="#58a6ff", ls=":", lw=1.2, alpha=0.7)
    ax_w.plot(ts_axis, w_z, color="#3fb950", lw=2.2, label="3d_wind_z (true 1.0)")
    ax_w.axhline(1.0, color="#3fb950", ls=":", lw=1.2, alpha=0.7)
    ax_w.plot(ts_axis, w_v, color="#f778ba", lw=2.0, label="3d_vortex_xy (true 0.0)")
    ax_w.set_xlabel("Video Frame t", color=txt_c, fontsize=9)
    ax_w.set_ylabel("Inferred DNA Weight", color=txt_c, fontsize=9)
    ax_w.set_title("Online 3D Hybrid Weight Inference", color=txt_c, fontsize=10, fontweight="bold")
    ax_w.set_ylim(-0.05, 1.45)
    ax_w.tick_params(colors=sub_c, labelsize=8)
    ax_w.legend(loc="upper left", fontsize=7.5, facecolor="#0d1117", labelcolor=txt_c)

    # Bottom-right: Quantitative Bar Summary (Passive-Video Field Fidelity & Occlusion Error)
    ax_bar = fig.add_subplot(gs[1, 3])
    ax_bar.set_facecolor("#161b22")
    labels = ["Vision-Only\n(3D Occl.)", "VITA 3D WM\n(3D Occl.)", "VITA 3D WM\n(Visible)"]
    vals = [mean_occ_vo, mean_occ_wm, float(np.mean(suite_vis_wm))]
    bar_cols = ["#f85149", "#3fb950", "#58a6ff"]
    bars = ax_bar.bar(labels, vals, color=bar_cols, width=0.56)
    for bar, v in zip(bars, vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2.0, v + 0.25, f"{v:.2f}", ha="center", color=txt_c, fontsize=9, fontweight="bold")
    ax_bar.set_ylabel("Mean 3D Position Error (world units)", color=txt_c, fontsize=9)
    ax_bar.set_title(f"10-Ep 3D Occlusion Healing (-{occ_gain:.1f}%)", color=txt_c, fontsize=10, fontweight="bold")
    ax_bar.set_ylim(0, max(vals) * 1.25)
    ax_bar.tick_params(colors=sub_c, labelsize=8)

    fig.suptitle(
        f"VITA v2 Phase 1: Zero-Seed 3D Perspective Slots ({disc_rate:.0f}% disc., {mean_xyz:.2f} 3D err) | "
        f"Passive-Video DNA Distillation (cos={np.mean([m['grid_cos_sim'] for m in distill_metrics.values()]):.3f}) | "
        f"3D Depth-Occlusion Healing (-{occ_gain:.1f}%)",
        color=txt_c, fontsize=11.5, fontweight="bold", y=0.97,
    )
    out_png = "outputs/22_v2_phase1_3d_perception_and_healing.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)

    summary = {
        "base_3d_dna": base_info,
        "zero_seed_3d_discovery": {
            "exact_rate_pct": disc_rate,
            "mean_xy_err": mean_xy,
            "mean_z_err": mean_z,
            "mean_xyz_err": mean_xyz,
        },
        "passive_video_distillation": distill_metrics,
        "unseen_3d_hybrid_occlusion_suite": {
            "true_weights": hybrid_weights,
            "inferred_weights_mean": {
                "3d_gravity_y": float(np.mean(suite_w_grav)),
                "3d_wind_z": float(np.mean(suite_w_wind)),
                "3d_vortex_xy": float(np.mean(suite_w_vort)),
            },
            "occ_err_world_model": mean_occ_wm,
            "occ_err_vision_only": mean_occ_vo,
            "occ_error_reduction_pct": occ_gain,
            "vis_err_world_model": float(np.mean(suite_vis_wm)),
            "hero_occ_wm_err": hero_res["occ_wm_err"],
            "hero_occ_vo_err": hero_res["occ_vo_err"],
        },
        "total_runtime_s": round(time.time() - t0, 2),
    }
    with open("outputs/22_v2_phase1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved {out_png} and outputs/22_v2_phase1_summary.json in {summary['total_runtime_s']:.2f}s.")


if __name__ == "__main__":
    main()
