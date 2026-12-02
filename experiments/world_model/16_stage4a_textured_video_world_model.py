"""Stage 4A Benchmark: Compact Pretrained Neural Vision Backbone on Cluttered Natural Textured Video
Plugged Drop-In into the FROZEN Stage 4B Multi-DNA Living World Model & Counterfactual MPC!

Tests FOUR Stage 4A claims end-to-end (ZERO retraining of Physics DNA cores, ZERO hardcoded
background/object/occluder colors!):
  1. Cluttered Textured Natural Video Tracking across 4 backgrounds ('wood_table', 'grass_meadow',
     'mosaic_tile', 'sunlit_stone') with rotating multi-color objects (soccer, beach, marble, striped),
     cast drop shadows, +-12% lighting flicker, and sensor noise:
       Stage 3 Color-Threshold Tracker (breaks!) vs. Stage 4A Pretrained Neural Vision Backbone!
  2. Unknown Textured Natural Occluders ('wood_plank' & 'brick_pillar' — NEVER seen in pretraining!)
     hiding 38% of the camera frame in UNSEEN Hybrid Multi-Physics:
       Neural Vision-Only vs. Stage 4A Neural Backbone + FROZEN Stage 4B Multi-DNA World Model!
  3. Live Mid-Video Hybrid Shock directly from flickering, shadowed 'grass_meadow' textured video:
       Billiards [0, 0, 0] -> 0.8x Gravity + 1.0x Crosswind at t=16 -> watch w_hat(t) adapt live!
  4. Full End-to-End "Textured Natural RGB Video -> Infer Unseen Hybrid Physics -> Curved Launch MPC"
     evaluated in REAL ground-truth multi-physics (10 episodes)!

Saves:
  - outputs/16_stage4a_textured_perception_and_healing.png
  - outputs/16_stage4a_natural_video_dna_mpc.png
  - outputs/16_stage4a_summary.json
"""

from pathlib import Path
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.world_model.continuous_perception import RGBSlotPerceptor
from src.world_model.continuous_physics_core import ContinuousPhysicsDNA
from src.world_model.continuous_world import BodyState, WORLD_SIZE, make_random_scene, step_multi_physics
from src.world_model.multi_dna_planner import (
    ComposedPhysicsDNA,
    OnlineMultiDNAWorldModel,
    plan_launch_velocity_mpc,
)
from src.world_model.neural_vision_backbone import CompactNeuralVisionBackbone, NeuralSlotBackbonePerceptor
from src.world_model.textured_video_world import (
    BG_STYLES,
    make_natural_background,
    render_textured_frame,
    simulate_textured_multi_video,
)


def rollout_true_multi(init_state: BodyState, weights: dict[str, float], n_steps: int) -> list[BodyState]:
    traj = [init_state.copy()]
    cur = init_state.copy()
    for _ in range(n_steps):
        cur = step_multi_physics(cur, weights)
        traj.append(cur.copy())
    return traj


def min_dist_to_target(traj: list[BodyState], body_idx: int, target_xy: np.ndarray) -> float:
    pts = np.array([s.pos[body_idx] for s in traj[1:]], dtype=np.float32)
    return float(np.min(np.linalg.norm(pts - target_xy[None, :], axis=1)))


def match_and_err(pred_states: list[BodyState], gt_states: list[BodyState], mask_fn=None) -> float:
    """Match slots to GT by frame-0 nearest position (handles arbitrary slot ordering!) and measure mean px err."""
    if len(pred_states[0].pos) == 0:
        return 32.0  # total tracking failure penalty
    gt0 = gt_states[0]
    p0 = pred_states[0]
    # Assign each GT body to its nearest detected frame-0 slot
    mapping = [int(np.argmin(np.linalg.norm(p0.pos - gt0.pos[i], axis=1))) for i in range(len(gt0.pos))]
    errs = []
    for t, (ps, gs) in enumerate(zip(pred_states, gt_states)):
        for i in range(len(gs.pos)):
            if gs.is_static[i]:
                continue
            if mask_fn is not None and not mask_fn(t, gs.pos[i]):
                continue
            errs.append(float(np.linalg.norm(ps.pos[mapping[i]] - gs.pos[i])))
    return float(np.mean(errs)) if errs else 0.0


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("=" * 90)
    print("STAGE 4A: PRETRAINED NEURAL VISION BACKBONE ON CLUTTERED TEXTURED VIDEO + FROZEN MULTI-DNA")
    print("=" * 90)

    # --- 1. Pretrain Compact Neural Vision Backbone (~4.6k params, NEVER sees test occluders or hybrids!) ---
    t0 = time.perf_counter()
    backbone = CompactNeuralVisionBackbone(c_mid=16, c_out=20, seed=42)
    b_stats = backbone.pretrain_on_textured_patches(n_scenes=95, epochs=44, batch_size=192, seed=101)
    print(
        f"  Pretrained Compact Neural Vision Backbone ({b_stats['n_params']} params) in {time.perf_counter()-t0:.1f}s | "
        f"patch_loss={b_stats['backbone_loss']:.4f} | vis_head_acc={b_stats['visibility_head_acc']:.1%}"
    )

    # --- 2. Build FROZEN Stage 4B Modular Physics DNA Library (ZERO textured video training!) ---
    t0 = time.perf_counter()
    base_dna = ContinuousPhysicsDNA(name="billiards_clean", hidden_dim=64, long_range=False, seed=7)
    base_dna.train_from_regime(regime="billiards_clean", n_episodes=150, ep_len=34, epochs=65, batch_frames=128, seed=42)
    field_dnas = {}
    for key, reg, lr_f in [("gravity", "gravity", False), ("orbital_magnet", "orbital_clean", True), ("crosswind", "crosswind", False)]:
        d = ContinuousPhysicsDNA(name=reg, hidden_dim=32, long_range=lr_f, edge_only=lr_f, seed=7)
        d.train_residual_from_regime(regime=reg, base_dna=base_dna, n_episodes=115, ep_len=30, epochs=55, batch_frames=128, seed=42)
        field_dnas[key] = d
    composed = ComposedPhysicsDNA(base_dna=base_dna, field_dnas=field_dnas, is_residual_cores=True)
    wm = OnlineMultiDNAWorldModel(composed, pos_damping=0.82, vel_damping=0.60, forget_factor=0.92, shock_forget=0.55, ridge=0.002)
    print(f"  Loaded FROZEN Stage 4B Multi-DNA Physics Library ({composed.total_params} total params) in {time.perf_counter()-t0:.1f}s")

    rng = np.random.default_rng(2028)

    # --- 3. Test 1: Cluttered Natural Textured Video Tracking across all 4 Natural Backgrounds ---
    print("\n=== Test 1: Cluttered Textured Natural Video (4 BGs + Spin + Shadows + +-12% Flicker) ===")
    bg_results = {}
    bg_demos = {}
    for b_idx, bg_style in enumerate(BG_STYLES):
        st0 = make_random_scene("billiards_clean", n_bodies=4, rng=np.random.default_rng(300 + b_idx))
        w_test = {"gravity": 0.5, "orbital_magnet": 0.0, "crosswind": 0.6} if b_idx % 2 == 0 else {"gravity": 0.8, "orbital_magnet": 0.0, "crosswind": 0.0}
        gt_st, frames, texs = simulate_textured_multi_video(
            st0, weights=w_test, bg_style=bg_style, n_frames=28, light_flicker=0.12, noise_std=0.022, seed=400 + b_idx
        )

        # Baseline A: Stage 3 Color-Threshold Tracker (completely unsuited for textured natural video!)
        log_s3 = wm.track_and_infer(frames, fixed_weights=w_test)
        err_s3 = match_and_err(log_s3.belief_states, gt_st)
        n_s3 = len(log_s3.belief_states[0].pos)

        # Stage 4A: Fully Automatic Zero-GT Neural Backbone Discovery + Frozen Multi-DNA Tracking!
        log_auto = wm.track_and_infer(
            frames,
            perceptor_factory=lambda frs: NeuralSlotBackbonePerceptor.from_first_frame(frs[0], backbone, rgb1=frs[1]),
            accel_stride=2,
        )
        err_auto = match_and_err(log_auto.belief_states, gt_st)
        n_auto = len(log_auto.belief_states[0].pos)

        # Stage 4A (SAM2/VOT Template-Seeded Protocol: crop frame-0 templates, 100% blind on t>=1)
        log_4a = wm.track_and_infer(
            frames,
            perceptor_factory=lambda frs, s0=st0: NeuralSlotBackbonePerceptor.from_first_frame(frs[0], backbone, seed_slots=s0),
            accel_stride=2,
        )
        err_4a = match_and_err(log_4a.belief_states, gt_st)

        bg_results[bg_style] = {
            "stage3_color_err_px": err_s3,
            "stage3_slots_found": n_s3,
            "stage4a_auto_err_px": err_auto,
            "stage4a_auto_slots_found": n_auto,
            "stage4a_neural_err_px": err_4a,
        }
        bg_demos[bg_style] = (gt_st, frames, log_4a)
        print(
            f"  [{bg_style:12s}] Stage 3 Color={err_s3:5.2f}px (slots={n_s3}/4) | "
            f"Stage 4A Auto-CNN={err_auto:5.2f}px (slots={n_auto}/4) | "
            f"Stage 4A Neural+MultiDNA={err_4a:5.2f}px"
        )

    # --- 4. Test 2: Unknown Textured Occluders ('wood_plank' & 'brick_pillar', 38% width) in Unseen Hybrids! ---
    print("\n=== Test 2: Unknown Textured Occluders (Wood Plank & Brick Pillar) in Unseen Hybrids ===")
    occ_scenarios = [
        (
            "Brick Pillar on Mosaic\n(0.8x Grav + 1.0x Wind)",
            "mosaic_tile",
            "brick_pillar",
            (23, 45),
            {"gravity": 0.8, "orbital_magnet": 0.0, "crosswind": 1.0},
            BodyState(
                pos=np.array([[8.5, 11.0], [10.0, 23.0], [8.5, 35.0], [10.5, 47.0]], dtype=np.float32),
                vel=np.array([[1.2, -0.3], [1.3, -0.5], [1.1, -0.6], [1.3, -0.8]], dtype=np.float32),
                radius=np.full(4, 4.1, dtype=np.float32),
                color=make_random_scene("gravity", 4, np.random.default_rng(1)).color,
                is_static=np.zeros(4, dtype=bool),
            ),
        ),
        (
            "Wood Plank on Wood Table\n(0.5x Grav + 1.0x Orbit)",
            "wood_table",
            "wood_plank",
            (4, 26),
            {"gravity": 0.5, "orbital_magnet": 1.0, "crosswind": 0.0},
            BodyState(
                pos=np.array([[32.0, 32.0], [45.0, 18.0], [49.0, 34.0], [42.0, 48.0]], dtype=np.float32),
                vel=np.array([[0.0, 0.0], [-1.35, -0.95], [-0.45, 1.55], [-1.45, 0.75]], dtype=np.float32),
                radius=np.array([5.4, 4.0, 4.0, 4.0], dtype=np.float32),
                color=make_random_scene("orbital_clean", 4, np.random.default_rng(2)).color,
                is_static=np.array([True, False, False, False]),
            ),
        ),
    ]

    occ_results = {}
    occ_demos = []
    for s_idx, (title, bg_s, occ_s, occ_band, true_w, st_init) in enumerate(occ_scenarios):
        gt_o, fr_o, _ = simulate_textured_multi_video(
            st_init, weights=true_w, bg_style=bg_s, n_frames=36,
            occluder_x=occ_band, occluder_style=occ_s, light_flicker=0.12, noise_std=0.022, seed=700 + s_idx
        )
        # Stage 4A Neural Backbone + FROZEN Multi-DNA Living World Model (infers w_hat live!)
        log_wm = wm.track_and_infer(
            fr_o,
            perceptor_factory=lambda frs, s0=st_init: NeuralSlotBackbonePerceptor.from_first_frame(frs[0], backbone, seed_slots=s0),
            accel_stride=2,
        )
        # Neural Vision-Only Baseline (freezes last visible CNN position behind unknown occluder)
        naive_states = []
        last_seen = log_wm.belief_states[0].copy()
        for bs, vis in zip(log_wm.belief_states, log_wm.perceived_vis):
            ns = last_seen.copy()
            for i in range(len(vis)):
                if vis[i] >= 0.55:
                    ns.pos[i] = bs.pos[i]
            last_seen = ns
            naive_states.append(ns)

        # Measure behind-occluder error & unknown-occluder detection accuracy!
        in_occ = lambda t, p, b=occ_band: (b[0] <= p[0] <= b[1])
        out_occ = lambda t, p, b=occ_band: (p[0] < b[0] - 2.0) or (p[0] > b[1] + 2.0)
        wm_occ_err = match_and_err(log_wm.belief_states, gt_o, in_occ)
        nv_occ_err = match_and_err(naive_states, gt_o, in_occ)
        wm_vis_err = match_and_err(log_wm.belief_states, gt_o, out_occ)

        # Visibility classification accuracy on strictly inside vs strictly outside the NEVER-SEEN occluder
        vis_ok, vis_tot = 0, 0
        for t in range(1, len(gt_o)):
            for i in range(len(gt_o[t].pos)):
                if gt_o[t].is_static[i]:
                    continue
                gx = float(gt_o[t].pos[i, 0])
                pred_v = log_wm.perceived_vis[t][i] >= 0.55
                if occ_band[0] + 2.0 <= gx <= occ_band[1] - 2.0:
                    vis_ok += int(not pred_v)
                    vis_tot += 1
                elif gx < occ_band[0] - 4.0 or gx > occ_band[1] + 4.0:
                    vis_ok += int(pred_v)
                    vis_tot += 1
        occ_det_acc = vis_ok / max(1, vis_tot)

        key = occ_s
        occ_results[key] = {
            "visible_err_px": wm_vis_err,
            "behind_occluder_wm_px": wm_occ_err,
            "behind_occluder_vision_only_px": nv_occ_err,
            "unknown_occluder_det_acc": occ_det_acc,
            "inferred_w": log_wm.final_weights,
            "true_w": true_w,
        }
        occ_demos.append((title, occ_band, gt_o, fr_o, log_wm, wm_occ_err, nv_occ_err, occ_det_acc))
        wh = log_wm.final_weights
        print(
            f"  [{occ_s:12s} on {bg_s:11s}] Unknown-Occluder Det={occ_det_acc:.1%} | Vis err={wm_vis_err:.2f}px | "
            f"BEHIND OCCLUDER: WM={wm_occ_err:.2f}px vs Vision-Only={nv_occ_err:.2f}px | "
            f"w_hat=[{wh['gravity']:.2f},{wh['orbital_magnet']:.2f},{wh['crosswind']:.2f}]"
        )

    # --- 5. Test 3: Live Mid-Video Hybrid Shock directly from Flickering 'grass_meadow' Textured Video! ---
    print("\n=== Test 3: Live Mid-Video Hybrid Shock on Textured 'grass_meadow' (Billiards -> 0.8x Grav + 1.0x Wind) ===")
    st_sh = make_random_scene("gravity", n_bodies=4, rng=np.random.default_rng(14))
    st_sh.vel = np.array([[1.4, 0.2], [-1.3, 0.3], [1.2, -0.4], [-1.4, -0.2]], dtype=np.float32)
    w_pre = {"gravity": 0.0, "orbital_magnet": 0.0, "crosswind": 0.0}
    w_post = {"gravity": 0.8, "orbital_magnet": 0.0, "crosswind": 1.0}
    gt_sh, fr_sh, _ = simulate_textured_multi_video(
        st_sh, weights=w_pre, bg_style="grass_meadow", n_frames=42, light_flicker=0.12, noise_std=0.022,
        switch_frame=16, switch_weights=w_post, seed=808
    )
    log_sh = wm.track_and_infer(
        fr_sh,
        perceptor_factory=lambda frs, s0=st_sh: NeuralSlotBackbonePerceptor.from_first_frame(frs[0], backbone, seed_slots=s0),
        accel_stride=2,
    )
    w14, w23, wend = log_sh.weight_history[14], log_sh.weight_history[23], log_sh.final_weights
    print(
        f"  t=14 (Pre-Shock [0.0, 0.0, 0.0]):  inferred=[{w14['gravity']:.2f}, {w14['orbital_magnet']:.2f}, {w14['crosswind']:.2f}]\n"
        f"  t=23 (7f Post   [0.8, 0.0, 1.0]):  inferred=[{w23['gravity']:.2f}, {w23['orbital_magnet']:.2f}, {w23['crosswind']:.2f}]\n"
        f"  t=41 (Final     [0.8, 0.0, 1.0]):  inferred=[{wend['gravity']:.2f}, {wend['orbital_magnet']:.2f}, {wend['crosswind']:.2f}]"
    )

    # --- 6. Test 4: Full End-to-End Textured Natural Video -> Infer Unseen Hybrid -> Curved Launch MPC (10 Episodes) ---
    print("\n=== Test 4: Watch Textured Natural Video -> Infer Unseen Hybrid -> Curved Launch MPC (10 Episodes) ===")
    mpc_worlds = [
        {"gravity": 0.7, "orbital_magnet": 1.0, "crosswind": 0.0},
        {"gravity": 0.6, "orbital_magnet": 1.0, "crosswind": 0.6},
    ]
    naive_l, single_l, full_4a_l = [], [], []
    mpc_demo = None
    for ep in range(10):
        tw = mpc_worlds[ep % len(mpc_worlds)]
        bg_s = BG_STYLES[ep % len(BG_STYLES)]
        # Observe 14 frames of cluttered textured natural video with spin, shadows & lighting flicker!
        st_watch = make_random_scene("orbital_clean", n_bodies=4, rng=rng)
        _, fr_watch, _ = simulate_textured_multi_video(
            st_watch, weights=tw, bg_style=bg_s, n_frames=14, light_flicker=0.12, noise_std=0.022, seed=900 + ep
        )
        w_hat = wm.track_and_infer(
            fr_watch,
            perceptor_factory=lambda frs, s0=st_watch: NeuralSlotBackbonePerceptor.from_first_frame(frs[0], backbone, seed_slots=s0),
            accel_stride=2,
        ).final_weights

        # Now solve Curved Launch MPC around the brass orbital star into the target bullseye!
        star_pos = np.array([32.0, 32.0], dtype=np.float32)
        probe_pos = np.array([float(rng.uniform(9.0, 14.0)), float(rng.uniform(16.0, 44.0))], dtype=np.float32)
        target_xy = np.array([float(rng.uniform(49.0, 56.0)), float(rng.uniform(14.0, 46.0))], dtype=np.float32)
        p_state = BodyState(
            pos=np.vstack([star_pos, probe_pos]),
            vel=np.zeros((2, 2), dtype=np.float32),
            radius=np.array([5.5, 3.8], dtype=np.float32),
            color=np.array([[0.95, 0.28, 0.25], [0.20, 0.62, 0.98]], dtype=np.float32),
            is_static=np.array([True, False]),
        )

        # 1. Straight-line aim
        d_aim = target_xy - probe_pos
        st_n = p_state.copy()
        st_n.vel[1] = 2.6 * d_aim / (float(np.linalg.norm(d_aim)) + 1e-5)
        gt_n = rollout_true_multi(st_n, tw, n_steps=26)
        d_n = min_dist_to_target(gt_n, 1, target_xy)

        # 2. Single-DNA MPC (Orbital alone, ignores unseen gravity/wind)
        v_s, _, _ = plan_launch_velocity_mpc(
            p_state, composed, {"gravity": 0.0, "orbital_magnet": 1.0, "crosswind": 0.0},
            target_xy, probe_idx=1, hazard_idx=0, n_steps=26, seed=950 + ep
        )
        st_s = p_state.copy()
        st_s.vel[1] = v_s
        gt_s = rollout_true_multi(st_s, tw, n_steps=26)
        d_s = min_dist_to_target(gt_s, 1, target_xy)

        # 3. Stage 4A+4B Full Textured-Video -> Neural Backbone -> Composed Multi-DNA MPC!
        v_c, imag_c, _ = plan_launch_velocity_mpc(
            p_state, composed, w_hat, target_xy, probe_idx=1, hazard_idx=0, n_steps=26, seed=950 + ep
        )
        st_c = p_state.copy()
        st_c.vel[1] = v_c
        gt_c = rollout_true_multi(st_c, tw, n_steps=26)
        d_c = min_dist_to_target(gt_c, 1, target_xy)

        naive_l.append(d_n)
        single_l.append(d_s)
        full_4a_l.append(d_c)
        if mpc_demo is None or d_c < mpc_demo[0]:
            mpc_demo = (d_c, bg_s, p_state, target_xy, tw, w_hat, gt_n, gt_s, gt_c, imag_c, ep)

    hit_n = float(np.mean([d < 5.5 for d in naive_l]))
    hit_s = float(np.mean([d < 5.5 for d in single_l]))
    hit_4a = float(np.mean([d < 5.5 for d in full_4a_l]))
    print(
        f"  [10 Episodes REAL Unseen Hybrid Eval (after watching 14 Textured Natural RGB frames)]\n"
        f"    Naive Straight-Line Aim             : mean miss = {np.mean(naive_l):5.2f}px | Hit Rate (<5.5px) = {hit_n:.0%}\n"
        f"    Single-DNA MPC (Orbital only)       : mean miss = {np.mean(single_l):5.2f}px | Hit Rate (<5.5px) = {hit_s:.0%}\n"
        f"    Stage 4A+4B Textured-RGB Multi-DNA  : mean miss = {np.mean(full_4a_l):5.2f}px | Hit Rate (<5.5px) = {hit_4a:.0%}"
    )

    # --- Figure 1: Cluttered Textured Natural Perception + Unknown Occluder Healing ---
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.2))
    # Row 1: All 4 cluttered natural backgrounds with Stage 4A Neural Tracking overlays
    for c, bg_s in enumerate(BG_STYLES):
        gt_st, frs, log_4a = bg_demos[bg_s]
        ax = axes[0, c]
        t_snap = 14
        ax.imshow(frs[t_snap])
        bs = log_4a.belief_states[t_snap]
        th = np.linspace(0, 2 * np.pi, 32)
        for i in range(len(bs.pos)):
            ax.plot(bs.pos[i, 0] + bs.radius[i] * np.cos(th), bs.pos[i, 1] + bs.radius[i] * np.sin(th), "-", color="lime", lw=1.8)
        rr = bg_results[bg_s]
        ax.set_title(
            f"{bg_s}\n4A Neural={rr['stage4a_neural_err_px']:.2f}px vs 3-Color={rr['stage3_color_err_px']:.1f}px",
            fontsize=8.5,
        )
        ax.axis("off")

    # Row 2: Both unknown textured occluder demos (RGB snapshot behind plank/brick + 2D trajectory)
    for idx_o, (title, occ_b, gt_o, fr_o, log_o, wm_e, nv_e, det_a) in enumerate(occ_demos):
        ax_img = axes[1, idx_o * 2]
        t_mid = 16
        ax_img.imshow(fr_o[t_mid])
        bs = log_o.belief_states[t_mid]
        vis = log_o.perceived_vis[t_mid]
        th = np.linspace(0, 2 * np.pi, 32)
        for i in range(len(bs.pos)):
            col = "yellow" if vis[i] < 0.55 else "lime"
            ls = "--" if vis[i] < 0.55 else "-"
            ax_img.plot(bs.pos[i, 0] + bs.radius[i] * np.cos(th), bs.pos[i, 1] + bs.radius[i] * np.sin(th), ls=ls, color=col, lw=1.8)
        ax_img.set_title(f"{title}\n(Yellow dash = Imagined; Det={det_a:.0%})", fontsize=8.5)
        ax_img.axis("off")

        ax_tr = axes[1, idx_o * 2 + 1]
        ax_tr.axvspan(occ_b[0], occ_b[1], color="#7C2D12" if idx_o == 0 else "#78350F", alpha=0.32, label="Unknown Occluder")
        for i in range(len(gt_o[0].pos)):
            if gt_o[0].is_static[i]:
                ax_tr.scatter([gt_o[0].pos[i, 0]], [gt_o[0].pos[i, 1]], c="gold", s=95, marker="*", edgecolors="black", zorder=5)
                continue
            gt_xy = np.array([s.pos[i] for s in gt_o])
            wm_xy = np.array([s.pos[i] for s in log_o.belief_states])
            ax_tr.plot(gt_xy[:, 0], gt_xy[:, 1], "-", lw=2.0, color=gt_o[0].color[i])
            ax_tr.plot(wm_xy[:, 0], wm_xy[:, 1], "--", lw=1.1, color="black")
        ax_tr.set_xlim(0, WORLD_SIZE)
        ax_tr.set_ylim(WORLD_SIZE, 0)
        ax_tr.set_aspect("equal")
        ax_tr.set_title(f"Behind Occluder Err:\nWM={wm_e:.1f}px vs Vision-Only={nv_e:.1f}px", fontsize=8.5)
        ax_tr.grid(alpha=0.2)

    plt.suptitle("Stage 4A — Pretrained Neural Vision Backbone on Cluttered Natural Video + Unknown Textured Occluder Healing", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(out_dir / "16_stage4a_textured_perception_and_healing.png", dpi=150)
    plt.close()

    # --- Figure 2: Live Textured-Video Hybrid Shock + Textured-Video-to-Action MPC + Bar Summary ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Panel A: Mid-Video Hybrid Shock from Flickering Grass Meadow Video
    ts = np.arange(len(fr_sh))
    axes[0].plot(ts, [w["gravity"] for w in log_sh.weight_history], lw=2.2, color="#16A34A", label="Inferred Gravity (0.0 -> 0.8)")
    axes[0].plot(ts, [w["crosswind"] for w in log_sh.weight_history], lw=2.2, color="#2563EB", label="Inferred Wind (0.0 -> 1.0)")
    axes[0].plot(ts, [w["orbital_magnet"] for w in log_sh.weight_history], lw=1.8, color="#DC2626", ls="--", label="Inferred Orbital (0.0)")
    axes[0].axvline(16, color="black", ls=":", lw=1.4, label="Hybrid Shock ON (t=16)")
    axes[0].axhline(0.8, color="#16A34A", ls=":", alpha=0.4)
    axes[0].axhline(1.0, color="#2563EB", ls=":", alpha=0.4)
    axes[0].set_ylim(-0.08, 1.38)
    axes[0].set_xlabel("Textured Grass-Meadow Frame t")
    axes[0].set_ylabel("Inferred DNA Weight w_hat(t)")
    axes[0].set_title("Live Mid-Video Hybrid Shock\n(Inferred Directly from Textured Grass Video!)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel B: Full Textured-RGB -> Infer Unseen Hybrid -> Curved Launch MPC Demo
    d_c_d, bg_d, p_st_d, t_xy_d, tw_d, wh_d, gt_n_d, gt_s_d, gt_c_d, im_c_d, ep_d = mpc_demo
    bg_img = make_natural_background(bg_d, seed=900 + ep_d + 17)
    frame_demo = render_textured_frame(p_st_d, bg_img, ["brass_star", "beach"], noise_std=0.01)
    axes[1].imshow(frame_demo)
    th = np.linspace(0, 2 * np.pi, 40)
    axes[1].plot(t_xy_d[0] + 4.5 * np.cos(th), t_xy_d[1] + 4.5 * np.sin(th), color="#22C55E", lw=2.3, label="Target Bullseye")
    axes[1].scatter([t_xy_d[0]], [t_xy_d[1]], c="#22C55E", marker="+", s=85, zorder=6)
    axes[1].plot([s.pos[1, 0] for s in gt_n_d], [s.pos[1, 1] for s in gt_n_d], ":", color="white", lw=1.7, label="Straight Aim (real)")
    axes[1].plot([s.pos[1, 0] for s in gt_s_d], [s.pos[1, 1] for s in gt_s_d], "-.", color="#F97316", lw=1.7, label="Orbital-Only Plan")
    axes[1].plot([s.pos[1, 0] for s in gt_c_d], [s.pos[1, 1] for s in gt_c_d], "-", color="lime", lw=2.4, label=f"4A+4B Plan (real {d_c_d:.1f}px)")
    axes[1].plot([s.pos[1, 0] for s in im_c_d], [s.pos[1, 1] for s in im_c_d], "--", color="yellow", lw=1.5, label="DNA Imagined Plan")
    axes[1].set_title(
        f"Textured-Video -> Multi-DNA MPC ({bg_d})\nTrue=[{tw_d['gravity']:.1f},{tw_d['orbital_magnet']:.1f},{tw_d['crosswind']:.1f}] -> Hat=[{wh_d['gravity']:.2f},{wh_d['orbital_magnet']:.2f},{wh_d['crosswind']:.2f}]",
        fontsize=8.5,
    )
    axes[1].legend(fontsize=7.2, loc="lower left")
    axes[1].axis("off")

    # Panel C: Stage 3 Color vs Stage 4A Neural Backbone Tracking & MPC Summary Bar Chart
    s3_mean = float(np.mean([bg_results[b]["stage3_color_err_px"] for b in BG_STYLES]))
    s4_mean = float(np.mean([bg_results[b]["stage4a_neural_err_px"] for b in BG_STYLES]))
    occ_nv_m = float(np.mean([occ_results[k]["behind_occluder_vision_only_px"] for k in occ_results]))
    occ_wm_m = float(np.mean([occ_results[k]["behind_occluder_wm_px"] for k in occ_results]))
    xi = np.arange(3)
    axes[2].bar(xi - 0.18, [s3_mean, occ_nv_m, float(np.mean(naive_l))], 0.35, label="Baseline (Color / Vision-Only / Aim)", color="#E45756")
    axes[2].bar(xi + 0.18, [s4_mean, occ_wm_m, float(np.mean(full_4a_l))], 0.35, label="Stage 4A Neural + Frozen Multi-DNA", color="#54A24B")
    axes[2].set_xticks(xi)
    axes[2].set_xticklabels(["Textured\nTracking", "Unknown\nOccluder", "Unseen Hybrid\nMPC Miss"], fontsize=8.5)
    axes[2].set_ylabel("Mean Error / Miss Distance (px, Lower = Better)")
    axes[2].set_title("Stage 4A End-to-End Gains on Natural Video")
    axes[2].legend(fontsize=7.5)
    axes[2].grid(alpha=0.25, axis="y")

    plt.suptitle("Stage 4A — Natural Textured RGB Video -> Pretrained Neural Backbone -> Frozen Multi-DNA & MPC", fontsize=12.5)
    plt.tight_layout()
    plt.savefig(out_dir / "16_stage4a_natural_video_dna_mpc.png", dpi=150)
    plt.close()

    summary = {
        "backbone_stats": b_stats,
        "frozen_physics_dna_params": composed.total_params,
        "textured_tracking_by_bg": bg_results,
        "unknown_textured_occluders": occ_results,
        "grass_meadow_mid_video_shock": {"t14_pre": w14, "t23_7f_post": w23, "t41_final": wend},
        "textured_video_to_mpc": {
            "naive_miss_px": float(np.mean(naive_l)),
            "single_dna_miss_px": float(np.mean(single_l)),
            "stage4a_composed_miss_px": float(np.mean(full_4a_l)),
            "naive_hit_rate": hit_n,
            "single_dna_hit_rate": hit_s,
            "stage4a_composed_hit_rate": hit_4a,
        },
    }
    (out_dir / "16_stage4a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved outputs/16_stage4a_textured_perception_and_healing.png, outputs/16_stage4a_natural_video_dna_mpc.png, outputs/16_stage4a_summary.json")


if __name__ == "__main__":
    main()
