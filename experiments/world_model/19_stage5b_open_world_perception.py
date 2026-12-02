"""Stage 5B End-to-End Benchmark: Rich Open-World Foundation Perception (Meta DINOv2-Small + ResNet18 FPN)
Plugged Zero-Shot Into VITA's Frozen Continual Multi-DNA Living World Model & Counterfactual MPC!

ZERO fine-tuning of the visual backbone on our creatures, backgrounds, or occluders!
ZERO retraining of the Stage 4B/5 Physics DNA library!

Tests THREE Grand-Unified Open-World Capabilities on High-Res 224x224x3 Organic Creature Video
(real asymmetric multi-color Distill NCA creatures: lizard, butterfly, ladybug, fish, smiley, pretzel):
  1. Zero-Shot Open-World Tracking across 4 Cluttered Natural Backgrounds with Distractors,
     Drop Shadows, Rotation & +-12% Flicker:
       Stage 3 Color Tracker vs. Stage 4A Circular-Ball CNN (out-of-distribution!) vs.
       Stage 5B Zero-Shot DINOv2-Small + ResNet18 FPN + Frozen Multi-DNA World Model!
  2. Zero-Shot Unknown Occluder Healing (`brick_pillar` & `wood_plank`, 38% blind zone, ZERO occluder
     training!) in Unseen Hybrid Multi-Physics (`0.8x Grav + 1.0x Wind` & `0.5x Grav + 1.0x Orbit`).
  3. Grand-Unified Open-World Continual Loop:
       Watch 224x224 organic creatures swirling in an unseen Cyclone Vortex through frozen DINOv2+ResNet18
       -> Autonomously discover & compile `auto_vortex` DNA (1,380 params) purely from 224x224 pixels!
       -> Compose `auto_vortex + 0.6x Gravity` zero-shot -> Solve Counterfactual Curved Launch MPC (10 eps)!

Saves:
  - outputs/19_stage5b_open_world_dinov2_tracking.png
  - outputs/19_stage5b_grand_unified_discovery_mpc.png
  - outputs/19_stage5b_summary.json
"""

from pathlib import Path
import copy
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.world_model.continual_dna_spawner import ContinualDNASpawner
from src.world_model.continuous_physics_core import ContinuousPhysicsDNA
from src.world_model.continuous_world import BodyState, WORLD_SIZE, make_random_scene, step_multi_physics
from src.world_model.multi_dna_planner import (
    ComposedPhysicsDNA,
    OnlineMultiDNAWorldModel,
    plan_launch_velocity_mpc,
)
from src.world_model.neural_vision_backbone import CompactNeuralVisionBackbone, NeuralSlotBackbonePerceptor
from src.world_model.open_world_perception import OpenWorldFoundationEncoder, OpenWorldFoundationPerceptor
from src.world_model.open_world_video import (
    OPEN_BG_STYLES,
    OPEN_IMG_SIZE,
    load_distill_creature_sprites,
    make_open_world_background,
    render_open_world_frame,
    simulate_open_world_video,
)


def downsample_64(frames_224: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for f in frames_224:
        im = Image.fromarray((np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)).resize((64, 64), Image.Resampling.BILINEAR)
        out.append(np.asarray(im, dtype=np.float32) / 255.0)
    return out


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
    if len(pred_states[0].pos) == 0:
        return 32.0
    gt0, p0 = gt_states[0], pred_states[0]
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

    print("=" * 92)
    print("STAGE 5B: RICH OPEN-WORLD FOUNDATION PERCEPTION (DINOv2-Small + ResNet18 FPN) + VITA ENGINE")
    print("=" * 92)

    # --- 1. Load Cached Offline Open-World Foundation Backbone (DINOv2-Small + ResNet18 FPN) ---
    t0 = time.perf_counter()
    encoder = OpenWorldFoundationEncoder(Path("data/torch_cache"))
    sprites = load_distill_creature_sprites(Path("data/models"))
    print(
        f"  Loaded OFFLINE Foundation Backbone in {time.perf_counter()-t0:.1f}s | "
        f"DINOv2-Small={encoder.dino_params/1e6:.1f}M + ResNet18-FPN={encoder.res_params/1e6:.2f}M params | "
        f"Grew {len(sprites)} real Distill organic creatures: {list(sprites.keys())}"
    )

    # Also build Stage 4A's circular-ball CNN baseline (trained ONLY on circular balls -> OOD test!)
    t0 = time.perf_counter()
    s4a_cnn = CompactNeuralVisionBackbone(c_mid=16, c_out=20, seed=42)
    s4a_cnn.pretrain_on_textured_patches(n_scenes=80, epochs=38, batch_size=192, seed=101)
    print(f"  Pretrained Stage 4A circular-ball CNN baseline ({s4a_cnn.n_params} params) in {time.perf_counter()-t0:.1f}s")

    # Build FROZEN Stage 4B Multi-DNA Physics Library (ZERO fine-tuning on open-world video!)
    t0 = time.perf_counter()
    base_dna = ContinuousPhysicsDNA(name="billiards_clean", hidden_dim=64, long_range=False, seed=7)
    base_dna.train_from_regime(regime="billiards_clean", n_episodes=150, ep_len=34, epochs=65, batch_frames=128, seed=42)
    init_fields = {}
    for key, reg, lr_f in [("gravity", "gravity", False), ("orbital_magnet", "orbital_clean", True), ("crosswind", "crosswind", False)]:
        d = ContinuousPhysicsDNA(name=reg, hidden_dim=32, long_range=lr_f, edge_only=lr_f, seed=7)
        d.train_residual_from_regime(regime=reg, base_dna=base_dna, n_episodes=115, ep_len=30, epochs=55, batch_frames=128, seed=42)
        init_fields[key] = d
    composed = ComposedPhysicsDNA(base_dna=base_dna, field_dnas=dict(init_fields), is_residual_cores=True)
    wm = OnlineMultiDNAWorldModel(composed, pos_damping=0.84, vel_damping=0.62, forget_factor=0.92, shock_forget=0.55, ridge=0.002)
    pre_composed = ComposedPhysicsDNA(base_dna=base_dna, field_dnas=copy.deepcopy(init_fields), is_residual_cores=True)
    print(f"  Loaded FROZEN Multi-DNA Physics Library ({composed.total_params} params) in {time.perf_counter()-t0:.1f}s")

    # --- 2. Test 1: Zero-Shot Open-World Tracking (224x224 Organic Creatures across 4 Cluttered Backgrounds) ---
    print("\n=== Test 1: Zero-Shot Open-World Tracking (224x224 Lizard/Butterfly/Ladybug/Fish, 0 Visual Training!) ===")
    bg_results = {}
    bg_demos = {}
    for b_idx, bg_s in enumerate(OPEN_BG_STYLES):
        st0 = make_random_scene("billiards_clean", n_bodies=4, rng=np.random.default_rng(600 + b_idx))
        w_t = {"gravity": 0.5, "orbital_magnet": 0.0, "crosswind": 0.6} if b_idx % 2 == 0 else {"gravity": 0.7, "orbital_magnet": 0.0, "crosswind": 0.0}
        gt_st, fr224, cnames = simulate_open_world_video(
            st0, weights=w_t, bg_style=bg_s, n_frames=24, light_flicker=0.12, noise_std=0.020, seed=700 + b_idx, sprites=sprites
        )
        fr64 = downsample_64(fr224)

        # Baseline 1: Stage 3 Color Tracker
        err_s3 = match_and_err(wm.track_and_infer(fr64, fixed_weights=w_t).belief_states, gt_st)

        # Baseline 2: Stage 4A Custom Circular-Ball CNN (out-of-distribution on organic creatures!)
        log_4a = wm.track_and_infer(
            fr64,
            fixed_weights=w_t,
            perceptor_factory=lambda frs, s0=st0: NeuralSlotBackbonePerceptor.from_first_frame(frs[0], s4a_cnn, seed_slots=s0),
        )
        err_4a = match_and_err(log_4a.belief_states, gt_st)

        # Stage 5B: Zero-Shot Off-the-Shelf Meta DINOv2-Small + ImageNet ResNet18 FPN + Frozen Multi-DNA!
        log_5b = wm.track_and_infer(
            fr224,
            accel_stride=2,
            perceptor_factory=lambda frs, s0=st0: OpenWorldFoundationPerceptor.from_video(frs, encoder, s0),
        )
        err_5b = match_and_err(log_5b.belief_states, gt_st)

        bg_results[bg_s] = {
            "stage3_color_err_px": err_s3,
            "stage4a_ball_cnn_ood_err_px": err_4a,
            "stage5b_dinov2_fpn_err_px": err_5b,
        }
        bg_demos[bg_s] = (gt_st, fr224, log_5b, cnames)
        print(
            f"  [{bg_s:14s}] Stage 3 Color={err_s3:5.2f}px | Stage 4A Ball-CNN (OOD)={err_4a:5.2f}px | "
            f"Stage 5B DINOv2+ResNet18 (0-Shot)={err_5b:5.2f}px"
        )

    # --- 3. Test 2: Zero-Shot Unknown Occluder Healing on 224x224 Organic Creature Video ---
    print("\n=== Test 2: Zero-Shot Unknown Textured Occluders on 224x224 Organic Creatures (Unseen Hybrids) ===")
    occ_scenarios = [
        (
            "Brick Pillar on Ceramic Mosaic\n(0.8x Grav + 1.0x Wind)",
            "ceramic_mosaic",
            "brick_pillar",
            (23, 45),
            {"gravity": 0.8, "orbital_magnet": 0.0, "crosswind": 1.0},
            BodyState(
                pos=np.array([[8.5, 11.0], [10.0, 23.0], [8.5, 36.0], [10.5, 48.0]], dtype=np.float32),
                vel=np.array([[1.2, -0.3], [1.3, -0.5], [1.1, -0.6], [1.3, -0.8]], dtype=np.float32),
                radius=np.full(4, 4.1, dtype=np.float32),
                color=make_random_scene("gravity", 4, np.random.default_rng(1)).color,
                is_static=np.zeros(4, dtype=bool),
            ),
        ),
        (
            "Wood Plank on Wood Desk\n(0.5x Grav + 1.0x Orbit)",
            "wood_desk",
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
        gt_o, fr_o, _ = simulate_open_world_video(
            st_init, weights=true_w, bg_style=bg_s, n_frames=34,
            occluder_x=occ_band, occluder_style=occ_s, light_flicker=0.12, noise_std=0.020,
            seed=800 + s_idx, sprites=sprites,
        )
        log_wm = wm.track_and_infer(
            fr_o,
            accel_stride=2,
            perceptor_factory=lambda frs, s0=st_init: OpenWorldFoundationPerceptor.from_video(frs, encoder, s0),
        )
        # Vision-only baseline (freezes last DINOv2 visible position behind unknown occluder)
        naive_st = []
        last_s = log_wm.belief_states[0].copy()
        for bs, vis in zip(log_wm.belief_states, log_wm.perceived_vis):
            ns = last_s.copy()
            for i in range(len(vis)):
                if vis[i] >= 0.55:
                    ns.pos[i] = bs.pos[i]
            last_s = ns
            naive_st.append(ns)

        in_occ = lambda t, p, b=occ_band: (b[0] <= p[0] <= b[1])
        out_occ = lambda t, p, b=occ_band: (p[0] < b[0] - 2.0) or (p[0] > b[1] + 2.0)
        wm_occ_e = match_and_err(log_wm.belief_states, gt_o, in_occ)
        nv_occ_e = match_and_err(naive_st, gt_o, in_occ)
        wm_vis_e = match_and_err(log_wm.belief_states, gt_o, out_occ)

        vis_ok, vis_tot = 0, 0
        for t in range(1, len(gt_o)):
            for i in range(len(gt_o[t].pos)):
                if gt_o[t].is_static[i]:
                    continue
                gx = float(gt_o[t].pos[i, 0])
                pv = log_wm.perceived_vis[t][i] >= 0.55
                if occ_band[0] + 2.5 <= gx <= occ_band[1] - 2.5:
                    vis_ok += int(not pv)
                    vis_tot += 1
                elif gx < occ_band[0] - 4.0 or gx > occ_band[1] + 4.0:
                    vis_ok += int(pv)
                    vis_tot += 1
        det_acc = vis_ok / max(1, vis_tot)

        occ_results[occ_s] = {
            "visible_err_px": wm_vis_e,
            "behind_occluder_wm_px": wm_occ_e,
            "behind_occluder_vision_only_px": nv_occ_e,
            "zero_shot_occluder_det_acc": det_acc,
            "inferred_w": log_wm.final_weights,
        }
        occ_demos.append((title, occ_band, gt_o, fr_o, log_wm, wm_occ_e, nv_occ_e, det_acc))
        wh = log_wm.final_weights
        print(
            f"  [{occ_s:12s} on {bg_s:14s}] 0-Shot Occ Det={det_acc:.1%} | Vis err={wm_vis_e:.2f}px | "
            f"BEHIND OCCLUDER: WM={wm_occ_e:.2f}px vs Vision-Only={nv_occ_e:.2f}px | "
            f"w_hat=[{wh['gravity']:.2f},{wh['orbital_magnet']:.2f},{wh['crosswind']:.2f}]"
        )

    # --- 4. Test 3: GRAND-UNIFIED LOOP — 224x224 Organic Video -> DINOv2+ResNet18 -> Autonomous `auto_vortex` DNA -> MPC! ---
    print("\n=== Test 3: GRAND-UNIFIED LOOP (224x224 Creatures -> DINOv2+ResNet18 -> Spawn `auto_vortex` -> MPC!) ===")
    spawner = ContinualDNASpawner(composed, wm, novelty_thresh=0.14, min_improvement=0.28)

    # Watch 10 short 224x224 organic creature clips in a hidden Swirl Vortex over diverse natural backgrounds!
    vortex_clips, vortex_pfs = [], []
    for i in range(10):
        st_v = make_random_scene("billiards_clean", n_bodies=4, rng=np.random.default_rng(1200 + i))
        _, fr_v, _ = simulate_open_world_video(
            st_v, weights={"swirl_vortex": 1.0}, bg_style=OPEN_BG_STYLES[i % 4],
            n_frames=28, light_flicker=0.10, noise_std=0.018, seed=1200 + i, sprites=sprites,
        )
        vortex_clips.append(fr_v)
        vortex_pfs.append(lambda frs, s0=st_v: OpenWorldFoundationPerceptor.from_video(frs, encoder, s0))

    ev_vort = spawner.observe_and_maybe_spawn(
        "Open-World 224x224 Swirl Vortex", vortex_clips, suggested_tag="auto_vortex",
        perceptor_factories=vortex_pfs, accel_stride=3,
    )
    print(
        f"  [Open-World Autonomous Discovery] Unexplained Wound={ev_vort.unexplained_wound_before:.4f} -> "
        f"Spawned={ev_vort.spawned} (`{ev_vort.new_dna_name}`, 1380 params in {ev_vort.compile_time_s:.2f}s) | "
        f"Held-Out 224x224 RGB Wound: {ev_vort.val_wound_before:.4f} -> {ev_vort.val_wound_after:.4f} (-{100*ev_vort.wound_reduction_frac:.1f}%)"
    )

    # Now observe 1 single 224x224 video of creatures in unseen `Vortex + 0.6x Gravity` -> infer w_hat -> Solve Launch MPC!
    mpc_w = {"gravity": 0.6, "swirl_vortex": 1.0}
    st_obs_m = BodyState(
        pos=np.array([[16.0, 16.0], [48.0, 16.0], [16.0, 48.0], [48.0, 48.0]], dtype=np.float32),
        vel=np.array([[1.4, -0.4], [-0.4, 1.4], [0.4, -1.4], [-1.4, 0.4]], dtype=np.float32),
        radius=np.full(4, 4.0, dtype=np.float32),
        color=make_random_scene("billiards_clean", 4, np.random.default_rng(777)).color,
        is_static=np.zeros(4, dtype=bool),
    )
    _, fr_obs_224, _ = simulate_open_world_video(
        st_obs_m, weights=mpc_w, bg_style="sunlit_granite", n_frames=30,
        light_flicker=0.10, noise_std=0.018, seed=1500, sprites=sprites,
    )
    wm_steady_pre = OnlineMultiDNAWorldModel(pre_composed, forget_factor=0.96, shock_forget=0.96, ridge=0.002)
    wm_steady_5b = OnlineMultiDNAWorldModel(composed, forget_factor=0.96, shock_forget=0.96, ridge=0.002)
    w_hat_pre = wm_steady_pre.track_and_infer(
        fr_obs_224, accel_stride=3,
        perceptor_factory=lambda frs, s0=st_obs_m: OpenWorldFoundationPerceptor.from_video(frs, encoder, s0),
    ).final_weights
    w_hat_5b = wm_steady_5b.track_and_infer(
        fr_obs_224, accel_stride=3,
        perceptor_factory=lambda frs, s0=st_obs_m: OpenWorldFoundationPerceptor.from_video(frs, encoder, s0),
    ).final_weights
    print(f"  224x224 DINOv2-Inferred Hybrid Weights: { {k: round(v, 2) for k, v in w_hat_5b.items()} } (True: gravity=0.60, auto_vortex=1.00)")

    rng = np.random.default_rng(2030)
    naive_l, pre_l, s5b_l = [], [], []
    mpc_demo = None
    for ep in range(10):
        probe_pos = np.array([float(rng.uniform(49.0, 55.0)), float(rng.uniform(12.0, 26.0))], dtype=np.float32)
        target_xy = np.array([float(rng.uniform(9.0, 18.0)), float(rng.uniform(10.0, 34.0))], dtype=np.float32)
        p_state = BodyState(
            pos=probe_pos[None, :].copy(),
            vel=np.zeros((1, 2), dtype=np.float32),
            radius=np.array([3.8], dtype=np.float32),
            color=np.array([[0.20, 0.62, 0.98]], dtype=np.float32),
            is_static=np.array([False]),
        )
        d_aim = target_xy - probe_pos
        st_n = p_state.copy()
        st_n.vel[0] = 2.6 * d_aim / (float(np.linalg.norm(d_aim)) + 1e-5)
        gt_n = rollout_true_multi(st_n, mpc_w, n_steps=24)
        d_n = min_dist_to_target(gt_n, 0, target_xy)

        v_pre, _, _ = plan_launch_velocity_mpc(
            p_state, pre_composed, w_hat_pre, target_xy, probe_idx=0, hazard_idx=None, n_steps=24, seed=1800 + ep
        )
        st_p = p_state.copy()
        st_p.vel[0] = v_pre
        gt_p = rollout_true_multi(st_p, mpc_w, n_steps=24)
        d_p = min_dist_to_target(gt_p, 0, target_xy)

        v_5b, imag_5b, _ = plan_launch_velocity_mpc(
            p_state, composed, w_hat_5b, target_xy, probe_idx=0, hazard_idx=None, n_steps=24, seed=1800 + ep
        )
        st_5 = p_state.copy()
        st_5.vel[0] = v_5b
        gt_5 = rollout_true_multi(st_5, mpc_w, n_steps=24)
        d_5 = min_dist_to_target(gt_5, 0, target_xy)

        naive_l.append(d_n)
        pre_l.append(d_p)
        s5b_l.append(d_5)
        if mpc_demo is None or d_5 < mpc_demo[0]:
            mpc_demo = (d_5, p_state, target_xy, gt_n, gt_p, gt_5, imag_5b)

    hit_n = float(np.mean([d < 5.5 for d in naive_l]))
    hit_p = float(np.mean([d < 5.5 for d in pre_l]))
    hit_5b = float(np.mean([d < 5.5 for d in s5b_l]))
    print(
        f"  [10 Episodes REAL `Vortex + 0.6x Gravity` Eval from 224x224 Organic Creature Video!]\n"
        f"    Naive Straight-Line Aim                  : mean miss = {np.mean(naive_l):5.2f}px | Hit Rate (<5.5px) = {hit_n:.0%}\n"
        f"    Pre-Discovery Library MPC                : mean miss = {np.mean(pre_l):5.2f}px | Hit Rate (<5.5px) = {hit_p:.0%}\n"
        f"    Stage 5B Grand-Unified (DINOv2+Vortex)   : mean miss = {np.mean(s5b_l):5.2f}px | Hit Rate (<5.5px) = {hit_5b:.0%}"
    )

    # --- Figure 1: 224x224 Open-World Organic Creature Tracking + Unknown Occluder Healing ---
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.2))
    scale = OPEN_IMG_SIZE / WORLD_SIZE
    th = np.linspace(0, 2 * np.pi, 36)

    for c, bg_s in enumerate(OPEN_BG_STYLES):
        gt_st, fr224, log_5b, _ = bg_demos[bg_s]
        ax = axes[0, c]
        t_s = 12
        ax.imshow(fr224[t_s])
        bs = log_5b.belief_states[t_s]
        for i in range(len(bs.pos)):
            ax.plot(bs.pos[i, 0] * scale + bs.radius[i] * scale * 1.15 * np.cos(th),
                    bs.pos[i, 1] * scale + bs.radius[i] * scale * 1.15 * np.sin(th),
                    "-", color="lime", lw=1.9)
        rr = bg_results[bg_s]
        ax.set_title(
            f"{bg_s}\nDINOv2+R18={rr['stage5b_dinov2_fpn_err_px']:.2f}px vs BallCNN={rr['stage4a_ball_cnn_ood_err_px']:.1f}px",
            fontsize=8.3,
        )
        ax.axis("off")

    for idx_o, (title, occ_b, gt_o, fr_o, log_o, wm_e, nv_e, det_a) in enumerate(occ_demos):
        ax_img = axes[1, idx_o * 2]
        t_m = 16
        ax_img.imshow(fr_o[t_m])
        bs = log_o.belief_states[t_m]
        vis = log_o.perceived_vis[t_m]
        for i in range(len(bs.pos)):
            col = "yellow" if vis[i] < 0.55 else "lime"
            ls = "--" if vis[i] < 0.55 else "-"
            ax_img.plot(bs.pos[i, 0] * scale + bs.radius[i] * scale * 1.15 * np.cos(th),
                        bs.pos[i, 1] * scale + bs.radius[i] * scale * 1.15 * np.sin(th),
                        ls=ls, color=col, lw=1.9)
        ax_img.set_title(f"{title}\n(Yellow dash = Imagined; 0-Shot Det={det_a:.0%})", fontsize=8.3)
        ax_img.axis("off")

        ax_tr = axes[1, idx_o * 2 + 1]
        ax_tr.axvspan(occ_b[0], occ_b[1], color="#7C2D12" if idx_o == 0 else "#78350F", alpha=0.32)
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
        ax_tr.set_title(f"Behind Unknown Occluder:\nWM={wm_e:.1f}px vs Vision-Only={nv_e:.1f}px", fontsize=8.5)
        ax_tr.grid(alpha=0.2)

    plt.suptitle("Stage 5B — Zero-Shot Meta DINOv2-Small + ResNet18 FPN on 224×224 Organic Creatures + Frozen Multi-DNA", fontsize=12.2)
    plt.tight_layout()
    plt.savefig(out_dir / "19_stage5b_open_world_dinov2_tracking.png", dpi=150)
    plt.close()

    # --- Figure 2: Grand-Unified Pipeline — OOD Comparison + Open-World Vortex Discovery + Butterfly MPC! ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0))

    # Panel A: Open-World OOD Tracking Comparison (Stage 3 Color vs Stage 4A Ball-CNN vs Stage 5B DINOv2+ResNet18)
    ax0 = axes[0]
    s3_m = float(np.mean([bg_results[b]["stage3_color_err_px"] for b in OPEN_BG_STYLES]))
    s4_m = float(np.mean([bg_results[b]["stage4a_ball_cnn_ood_err_px"] for b in OPEN_BG_STYLES]))
    s5_m = float(np.mean([bg_results[b]["stage5b_dinov2_fpn_err_px"] for b in OPEN_BG_STYLES]))
    x0 = np.arange(3)
    ax0.bar(x0, [s3_m, s4_m, s5_m], 0.52, color=["#94A3B8", "#E45756", "#54A24B"])
    ax0.set_xticks(x0)
    ax0.set_xticklabels(["Stage 3\nColor Tracker", "Stage 4A\nBall-CNN (OOD)", "Stage 5B\nDINOv2+R18 (0-Shot)"], fontsize=8.5)
    ax0.set_ylabel("Mean Tracking Error (world px, Lower = Better)")
    ax0.set_title("Open-World Generalization on\nNever-Seen 224×224 Organic Creatures")
    ax0.grid(alpha=0.25, axis="y")
    for idx_b, val in enumerate([s3_m, s4_m, s5_m]):
        ax0.text(idx_b, val + 0.5, f"{val:.2f}px", ha="center", fontsize=8.5, fontweight="bold")

    # Panel B: Butterfly Launched Through Newly Discovered Cyclone Vortex + Gravity on Sunlit Granite!
    d5_d, pst_d, txy_d, gtn_d, gtp_d, gt5_d, im5_d = mpc_demo
    ax1 = axes[1]
    bg_g = make_open_world_background("sunlit_granite", seed=1515)
    fr_d = render_open_world_frame(pst_d, bg_g, ["butterfly"], sprites, noise_std=0.01)
    ax1.imshow(fr_d)
    ax1.plot(txy_d[0] * scale + 4.5 * scale * np.cos(th), txy_d[1] * scale + 4.5 * scale * np.sin(th), color="#22C55E", lw=2.3, label="Target Bullseye")
    ax1.scatter([txy_d[0] * scale], [txy_d[1] * scale], c="#22C55E", marker="+", s=95, zorder=6)
    ax1.plot([s.pos[0, 0] * scale for s in gtn_d], [s.pos[0, 1] * scale for s in gtn_d], ":", color="white", lw=1.7, label="Straight Aim (real)")
    ax1.plot([s.pos[0, 0] * scale for s in gtp_d], [s.pos[0, 1] * scale for s in gtp_d], "-.", color="#F97316", lw=1.8, label="Pre-Discovery Plan")
    ax1.plot([s.pos[0, 0] * scale for s in gt5_d], [s.pos[0, 1] * scale for s in gt5_d], "-", color="lime", lw=2.5, label=f"Stage 5B Plan (real {d5_d:.1f}px)")
    ax1.plot([s.pos[0, 0] * scale for s in im5_d], [s.pos[0, 1] * scale for s in im5_d], "--", color="yellow", lw=1.6, label="DNA Imagined Plan")
    ax1.set_title("Grand-Unified Loop: 224×224 Butterfly MPC\nin Self-Discovered `Vortex + 0.6x Gravity`", fontsize=9.0)
    ax1.legend(fontsize=7.0, loc="lower right")
    ax1.axis("off")

    # Panel C: Grand-Unified MPC Hit Rate & Miss Distance Comparison
    ax2 = axes[2]
    x2 = np.arange(3)
    ax2.bar(x2, [100 * hit_n, 100 * hit_p, 100 * hit_5b], 0.52, color=["#94A3B8", "#E45756", "#54A24B"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Naive\nStraight Aim", "Pre-Discovery\nDNA Library", "Stage 5B\nDINOv2 + Auto-DNA"], fontsize=8.3)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Bullseye Hit Rate (< 5.5 px) %")
    ax2.set_title("End-to-End 224×224 Open-World Video\n-> Autonomous Discovery -> Real MPC")
    ax2.grid(alpha=0.25, axis="y")
    for idx_b, (hr, ms) in enumerate([(100 * hit_n, np.mean(naive_l)), (100 * hit_p, np.mean(pre_l)), (100 * hit_5b, np.mean(s5b_l))]):
        ax2.text(idx_b, hr + 3.0, f"{hr:.0f}%\n({ms:.1f}px)", ha="center", fontsize=8, fontweight="bold")

    plt.suptitle("Stage 5B — Grand-Unified Open-World Living AI: DINOv2+ResNet18 -> Autonomous DNA Discovery -> MPC", fontsize=12.2)
    plt.tight_layout()
    plt.savefig(out_dir / "19_stage5b_grand_unified_discovery_mpc.png", dpi=150)
    plt.close()

    summary = {
        "foundation_backbone": {"dino_params": encoder.dino_params, "resnet18_fpn_params": encoder.res_params},
        "open_world_tracking_by_bg": bg_results,
        "unknown_occluders_224": occ_results,
        "open_world_autonomous_discovery": ev_vort.__dict__,
        "grand_unified_mpc": {
            "inferred_w": w_hat_5b,
            "naive_miss_px": float(np.mean(naive_l)),
            "pre_discovery_miss_px": float(np.mean(pre_l)),
            "stage5b_miss_px": float(np.mean(s5b_l)),
            "naive_hit_rate": hit_n,
            "pre_discovery_hit_rate": hit_p,
            "stage5b_hit_rate": hit_5b,
        },
    }
    (out_dir / "19_stage5b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved outputs/19_stage5b_open_world_dinov2_tracking.png, outputs/19_stage5b_grand_unified_discovery_mpc.png, outputs/19_stage5b_summary.json")


if __name__ == "__main__":
    main()
