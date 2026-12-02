"""Interactive 3D MuJoCo Viewer & Video/GIF Recorder for Pollen Robotics 14-DOF MicroDuck + VITA Phase R4.

Features:
  - Live interactive 3D MuJoCo 4.0.1 window (`mujoco.viewer.launch_passive`) running VITA's `<5 ms` (`250 Hz`)
    Policy-Prior + Wound-Gated Zero-Shot `LatentHyperDNA` controller natively on AMD RX 9060 XT (ROCm) or CPU.
  - Real-time 3D visual overlays drawn directly in the MuJoCo scene:
      * 9-beam onboard `mj_ray` LiDAR laser rays (green = clear, red/orange = obstacle hit!)
      * VITA's live imagined SE(2) trajectory arc on the arena floor:
          - Cyan    = Healthy Frozen Base (`0.0%` forgetting, Wound Monitor dormant)
          - Magenta = Wound-Gated Zero-Shot `LatentHyperDNA` ACTIVE (`0` grad steps!)
          - Red     = VITA HyperDNA toggled OFF during an active shock
  - Live interactive keyboard controls inside the 3D window:
      * [1] Nominal (healthy 14-DOF MicroDuck)
      * [2] Inject `steering_flip` LIVE mid-walk (inverted yaw steering + drift)
      * [3] Inject `left_leg_servo_damage` LIVE mid-walk (65% left XL330 loss + pull)
      * [4] Inject `slippery_backpack` LIVE mid-walk (2.2x trunk mass + 0.25x ice floor)
      * [V] Toggle VITA Zero-Shot `LatentHyperDNA` ON / OFF mid-walk
      * [R] Reset / generate new randomized 7-obstacle arena
      * [C] Cycle Camera Mode: Chase Cam -> Overhead Tactical -> Free Mouse Orbit
      * [Space] Pause / Resume simulation
  - Self-contained bundle caching (`data/models/vita_r4_microduck_bundle.pt`): builds once in ~18s if missing,
    then boots in `<1.5 s` on every launch!
  - Offline demo recorder (`--record outputs/robotics/microduck_vita_demo.gif` or `.mp4`).

Usage:
  .venv_rocm\\Scripts\\python.exe tools\\microduck_vita_viewer.py
  .venv_rocm\\Scripts\\python.exe tools\\microduck_vita_viewer.py --record outputs\\robotics\\microduck_vita_demo.gif --shock steering_flip --shock-step 35
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())

# Windows ROCm MIOpen safety guard
if torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None:
    torch.backends.cudnn.enabled = False

from src.robotics.microduck_obstacle_sim import MICRODUCK_SHOCKS, MicroDuckObstacleSim
from src.robotics.vita_latent_hyper_dna import train_latent_hyper_dna
from src.robotics.vita_r2_locomotion import FusedEnsembleBase, fit_ensemble_base
from src.robotics.vita_r4_realtime_runtime import (
    MicroDuckRealTimeNavigator,
    distill_policy_prior,
    microduck_obs_to_body_state,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = Path("data/models")
BASE_PATH = MODEL_DIR / "vita_r4_microduck_onnx_base.pt"
BUNDLE_PATH = MODEL_DIR / "vita_r4_microduck_onnx_bundle.pt"


# ---------------------------------------------------------------------------
# Fast Bundle Loader / Auto-Builder (<1.5 s warm boot!)
# ---------------------------------------------------------------------------

def load_or_build_microduck_navigator(sim: MicroDuckObstacleSim, force_rebuild: bool = False) -> MicroDuckRealTimeNavigator:
    """Load cached real-ONNX MicroDuck VITA Phase R4 bundle (<1.5s) or train & cache it automatically."""
    if BUNDLE_PATH.exists() and not force_rebuild:
        print(f"[VITA Viewer] Loading cached real-waddle MicroDuck bundle -> {BUNDLE_PATH}", flush=True)
        return MicroDuckRealTimeNavigator.load_bundle(BUNDLE_PATH, ray_angles=sim.ray_angles, device=DEVICE)

    print("[VITA Viewer] First-time setup: training VITA Phase R4 on REAL 14-DOF ONNX bipedal waddle (~35s)...", flush=True)

    # Real ONNX bipedal waddle moves at ~0.14 m/s -> macro_dt=0.24s x H=8 = ~1.92s (~30 cm) lookahead!
    macro_dt = 0.24 if sim.use_onnx_walker else 0.12
    horizon = 8 if sim.use_onnx_walker else 6

    if BASE_PATH.exists() and not force_rebuild:
        ckpt = torch.load(BASE_PATH, map_location=DEVICE, weights_only=False)
        duck_base = FusedEnsembleBase(5, 2, ensemble_size=5, hidden_dim=128).to(DEVICE)
        duck_base.load_state_dict(ckpt["state_dict"])
        duck_base.eval()
    else:
        rng = np.random.default_rng(100)
        S_l, A_l, Sn_l = [], [], []
        tmp = MicroDuckObstacleSim(seed=100, scene="vslam_room", use_onnx_walker=sim.use_onnx_walker)
        ep_i = 0
        while len(S_l) < 2600:
            obs = tmp.reset(seed=100 + ep_i, shock_name="nominal")
            # Move indoor props aside during pure locomotion physics collection
            tmp.obs_positions[:] = np.array([[4.2, -2.5 + 0.8 * k] for k in range(tmp.N_OBSTACLES)])
            for k, gid in enumerate(tmp.obs_geom_ids):
                tmp.model.geom_pos[gid] = [tmp.obs_positions[k, 0], tmp.obs_positions[k, 1], tmp.obs_z_centers[k]]
            ep_i += 1
            a_cur = np.array([rng.uniform(0.3, 1.0), rng.uniform(-0.9, 0.9)], dtype=np.float32)
            for t in range(100):
                if t % 12 == 0:
                    a_tar = np.array([rng.uniform(-0.25, 1.0), rng.uniform(-1.0, 1.0)], dtype=np.float32)
                a_cur = np.clip(0.70 * a_cur + 0.30 * a_tar + rng.normal(0.0, 0.06, size=2), tmp.act_low, tmp.act_high).astype(np.float32)
                bp = microduck_obs_to_body_state(obs)
                obs, _, term, trunc, info = tmp.step(a_cur)
                if not info["collided"] and not info.get("fallen", False):
                    S_l.append(bp); A_l.append(a_cur.copy()); Sn_l.append(microduck_obs_to_body_state(obs))
                if len(S_l) >= 2600 or term or trunc:
                    break
        S_d, A_d, Sn_d = np.asarray(S_l[:2600], np.float32), np.asarray(A_l[:2600], np.float32), np.asarray(Sn_l[:2600], np.float32)
        duck_base = FusedEnsembleBase(5, 2, ensemble_size=5, hidden_dim=128).to(DEVICE)
        duck_base.fit_normalizers(S_d, Sn_d)
        fit_ensemble_base(duck_base, S_d, A_d, Sn_d, epochs=95, batch_size=256, lr=2.5e-3)
        duck_base.eval()
        BASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": duck_base.state_dict()}, BASE_PATH)
        print(f"[VITA Viewer] Trained 5-member SE(2) base on 2,600 real ONNX waddle steps -> {BASE_PATH}", flush=True)

    # Collect 140 randomized-physics real-waddle clips (0 physics labels!) for Zero-Shot LatentHyperDNA
    rng_c = np.random.default_rng(500)
    tmp_c = MicroDuckObstacleSim(seed=500, scene="vslam_room", use_onnx_walker=sim.use_onnx_walker)
    Sc_l, Ac_l, Snc_l = [], [], []
    for i in range(140):
        if i % 7 == 0:
            v_g, y_g, y_b, mass_m, fric_m = 1.0, 1.0, 0.0, 1.0, 1.0
        else:
            v_g = float(rng_c.uniform(0.55, 1.15))
            y_g = float(rng_c.uniform(-1.05, -0.50) if rng_c.random() < 0.45 else rng_c.uniform(0.45, 1.15))
            y_b = float(rng_c.uniform(-0.45, 0.45))
            mass_m = float(rng_c.uniform(0.90, 1.85))
            fric_m = float(rng_c.uniform(0.28, 1.15))
        obs = tmp_c.reset(seed=500 + i, shock_name="nominal")
        tmp_c.obs_positions[:] = np.array([[4.2, -2.5 + 0.8 * k] for k in range(tmp_c.N_OBSTACLES)])
        for k, gid in enumerate(tmp_c.obs_geom_ids):
            tmp_c.model.geom_pos[gid] = [tmp_c.obs_positions[k, 0], tmp_c.obs_positions[k, 1], tmp_c.obs_z_centers[k]]
        tmp_c.set_custom_physics(v_g, y_g, y_b, mass_m, fric_m)
        s_ep, a_ep, sn_ep = [], [], []
        nav_style = (i % 3 == 0)
        a_cur = np.array([rng_c.uniform(0.55 if nav_style else 0.3, 1.0), rng_c.uniform(-0.55 if nav_style else -0.85, 0.55 if nav_style else 0.85)], dtype=np.float32)
        for t in range(44):
            if t % 8 == 0:
                a_tar = np.array([rng_c.uniform(0.55 if nav_style else -0.1, 1.0), rng_c.uniform(-0.65 if nav_style else -1.0, 0.65 if nav_style else 1.0)], dtype=np.float32)
            a_cur = np.clip(0.60 * a_cur + 0.40 * a_tar + rng_c.normal(0.0, 0.06, size=2), tmp_c.act_low, tmp_c.act_high).astype(np.float32)
            bp = microduck_obs_to_body_state(obs)
            obs, _, _, _, _ = tmp_c.step(a_cur)
            s_ep.append(bp); a_ep.append(a_cur.copy()); sn_ep.append(microduck_obs_to_body_state(obs))
        Sc_l.append(s_ep); Ac_l.append(a_ep); Snc_l.append(sn_ep)
    Sc_d, Ac_d, Snc_d = np.asarray(Sc_l, np.float32), np.asarray(Ac_l, np.float32), np.asarray(Snc_l, np.float32)
    duck_hyper, _ = train_latent_hyper_dna(
        duck_base, Sc_d, Ac_d, Snc_d,
        clip_len=22, latent_dim=16, hidden_dim=96, epochs=180, batch_size=48, lr=2.5e-3, seed=42,
    )
    print("[VITA Viewer] Trained Zero-Shot LatentHyperDNA on real ONNX waddle dynamics (0 labels)!", flush=True)

    teacher = MicroDuckRealTimeNavigator(
        duck_base, sim.ray_angles, policy_prior=None, hyper_dna=None,
        horizon=horizon, macro_dt=macro_dt, num_samples=128, cem_iters=2,
        safety_radius=0.17, device=DEVICE,
    )
    demo_obs, demo_act, wounds = [], [], []
    tmp_sim = MicroDuckObstacleSim(seed=2000, scene="vslam_room", use_onnx_walker=sim.use_onnx_walker)
    for ep in range(6):
        obs = tmp_sim.reset(seed=2000 + ep, shock_name="nominal")
        teacher.reset_episode()
        w_buf = []
        for _ in range(320):
            act = teacher.plan_step(obs, use_hyper=False)
            demo_obs.append(obs.copy())
            demo_act.append(act.copy())
            bp = microduck_obs_to_body_state(obs)
            obs_n, _, term, trunc, info = tmp_sim.step(act)
            bn = microduck_obs_to_body_state(obs_n)
            if not info["collided"]:
                with torch.no_grad():
                    s_t = torch.from_numpy(bp).to(DEVICE).unsqueeze(0)
                    a_t = torch.from_numpy(act).to(DEVICE).unsqueeze(0)
                    sn_t = torch.from_numpy(bn).to(DEVICE).unsqueeze(0)
                    td = (sn_t - s_t - duck_base.ds_mean) / duck_base.ds_std
                    sa = duck_base.encode(s_t, a_t)
                    h = F.silu(torch.matmul(sa, duck_base.mlp.w1[0]) + duck_base.mlp.b1[0])
                    h = F.silu(torch.matmul(h, duck_base.mlp.w2[0]) + duck_base.mlp.b2[0])
                    bd = torch.matmul(h, duck_base.mlp.w3[0]) + duck_base.mlp.b3[0]
                    w_buf.append(float((td[:, [0, 2]] - bd[:, [0, 2]]).abs().mean().item()))
                    if len(w_buf) >= 6:
                        wounds.append(float(np.median(w_buf[-6:])))
            obs = obs_n
            if term or trunc:
                break

    wound_thresh = max(0.45, min(1.45, float(np.percentile(wounds, 92.0)) * 1.15))
    policy, _ = distill_policy_prior(
        np.asarray(demo_obs, dtype=np.float32),
        np.asarray(demo_act, dtype=np.float32),
        sim.act_low, sim.act_high,
        device=DEVICE, hidden_dim=128, epochs=80,
    )
    nav = MicroDuckRealTimeNavigator(
        duck_base, sim.ray_angles, policy_prior=policy, hyper_dna=duck_hyper,
        nominal_wound_thresh=wound_thresh,
        horizon=horizon, macro_dt=macro_dt, num_samples=80, cem_iters=1,
        safety_radius=0.17, device=DEVICE,
    )
    nav.save_bundle(BUNDLE_PATH)
    print(f"[VITA Viewer] Saved real-waddle bundle -> {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1024:.0f} KB, thresh={wound_thresh:.2f})", flush=True)
    return nav


# ---------------------------------------------------------------------------
# 3D MuJoCo Scene Overlay Renderer (LiDAR Laser Rays + VITA Planned Arc)
# ---------------------------------------------------------------------------

def add_vita_scene_overlays(
    scn: mujoco.MjvScene,
    sim: MicroDuckObstacleSim,
    obs: np.ndarray,
    nav: MicroDuckRealTimeNavigator,
    use_hyper: bool,
    reset_ngeom: bool = True,
) -> None:
    """Draw 9-beam LiDAR rays and VITA's live SE(2) imagined trajectory arc directly in MuJoCo 3D."""
    if reset_ngeom:
        scn.ngeom = 0

    px, py = float(obs[0]), float(obs[1])
    pz = max(0.115, float(obs[7]))
    yaw = math.atan2(float(obs[3]), float(obs[2]))
    lidar = obs[11:20]

    # 1. Draw 9 onboard LiDAR rays starting 7.5 cm out from trunk so rays never tint MicroDuck's white head!
    for i, r_norm in enumerate(lidar):
        if scn.ngeom >= scn.maxgeom:
            break
        dist = float(r_norm) * sim.MAX_RAY_DIST
        if dist <= 0.08:
            continue
        ang = yaw + float(sim.ray_angles[i])
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = np.array([px + 0.075 * ca, py + 0.075 * sa, pz], dtype=np.float64)
        p1 = np.array([px + dist * ca, py + dist * sa, pz], dtype=np.float64)
        hit = float(r_norm) < 0.985
        rgba = np.array([1.0, 0.38, 0.16, 0.85] if hit else [0.22, 0.90, 0.50, 0.25], dtype=np.float32)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004 if hit else 0.002, p0, p1)
        scn.ngeom += 1

    # 2. Draw VITA's live planned SE(2) trajectory arc on the arena floor
    traj = nav.last_best_traj_xy
    if traj is not None and len(traj) > 0:
        if nav.shock_active and use_hyper:
            # Magenta: Wound-Gated Zero-Shot LatentHyperDNA ACTIVE!
            arc_rgba = np.array([0.84, 0.36, 1.0, 0.96], dtype=np.float32)
        elif (not use_hyper) and sim.active_shock.name != "nominal":
            # Red: Shock active with VITA HyperDNA disabled!
            arc_rgba = np.array([1.0, 0.28, 0.28, 0.90], dtype=np.float32)
        else:
            # Cyan: Healthy Frozen Nominal Base (0.0% forgetting)
            arc_rgba = np.array([0.22, 0.78, 1.0, 0.94], dtype=np.float32)

        prev_pt = np.array([px, py, 0.024], dtype=np.float64)
        for k in range(len(traj)):
            if scn.ngeom >= scn.maxgeom:
                break
            nxt_pt = np.array([float(traj[k, 0]), float(traj[k, 1]), 0.024], dtype=np.float64)
            if np.linalg.norm(nxt_pt - prev_pt) < 1e-4:
                continue
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), arc_rgba
            )
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.009, prev_pt, nxt_pt)
            scn.ngeom += 1
            prev_pt = nxt_pt


def update_camera(cam: mujoco.MjvCamera, sim: MicroDuckObstacleSim, mode: int) -> None:
    """Update camera pose for Chase (0) or Overhead Tactical (1); Mode 2 leaves user mouse orbit untouched."""
    if mode == 2:
        return
    px = float(sim.data.qpos[sim.qpos_adr])
    py = float(sim.data.qpos[sim.qpos_adr + 1])
    if mode == 0:
        # 3/4 over-the-shoulder chase-cam clearly showing MicroDuck's real bipedal waddle + boxes + green goal!
        cam.lookat[:] = [px + 0.30, py * 0.75, 0.12]
        cam.distance = 1.35
        cam.elevation = -31.0
        cam.azimuth = 158.0
    elif mode == 1:
        # Overhead tactical indoor room view
        cam.lookat[:] = [0.65, 0.0, 0.10]
        cam.distance = 2.35
        cam.elevation = -68.0
        cam.azimuth = 180.0


# ---------------------------------------------------------------------------
# Mode 1: Interactive Native 3D MuJoCo Viewer
# ---------------------------------------------------------------------------

def run_interactive_viewer(
    seed: int = 3000,
    scene: str = "vslam_room",
    initial_shock: str = "nominal",
    shock_step: int = -1,
    rebuild: bool = False,
) -> None:
    sim = MicroDuckObstacleSim(seed=seed, scene=scene)
    nav = load_or_build_microduck_navigator(sim, force_rebuild=rebuild)

    state = {
        "arena_seed": seed,
        "use_hyper": True,
        "paused": False,
        "cam_mode": 0,  # 0=Chase, 1=Overhead, 2=Free Orbit
        "pending_shock": None,
        "pending_reset": False,
        "wins": 0,
        "episodes": 0,
    }
    cam_names = ["CHASE", "OVERHEAD", "FREE_ORBIT"]

    def key_callback(keycode: int) -> None:
        if keycode == ord("1"):
            state["pending_shock"] = "nominal"
        elif keycode == ord("2"):
            state["pending_shock"] = "steering_flip"
        elif keycode == ord("3"):
            state["pending_shock"] = "left_leg_servo_damage"
        elif keycode == ord("4"):
            state["pending_shock"] = "slippery_backpack"
        elif keycode in (ord("V"), ord("v")):
            state["use_hyper"] = not state["use_hyper"]
            print(f"\n[Hotkey V] VITA Zero-Shot LatentHyperDNA -> {'ON' if state['use_hyper'] else 'OFF'}")
        elif keycode in (ord("R"), ord("r")):
            state["pending_reset"] = True
        elif keycode in (ord("C"), ord("c")):
            state["cam_mode"] = (state["cam_mode"] + 1) % 3
            print(f"\n[Hotkey C] Camera Mode -> {cam_names[state['cam_mode']]}")
        elif keycode == ord(" "):
            state["paused"] = not state["paused"]
            print(f"\n[Hotkey Space] {'PAUSED' if state['paused'] else 'RESUMED'}")

    print("\n" + "=" * 78)
    print("VITA Phase R4 — Interactive 3D Pollen Robotics 14-DOF MicroDuck Viewer")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'})")
    print("-" * 78)
    print("HOTKEYS (click inside 3D window first):")
    print("  [1] Nominal (Healthy)     [2] Inject steering_flip LIVE")
    print("  [3] Inject leg_damage     [4] Inject slippery_backpack")
    print("  [V] Toggle VITA HyperDNA  [R] New Randomized 7-Obstacle Arena")
    print("  [C] Cycle Camera Mode     [Space] Pause / Resume")
    print("OVERLAYS: Green/Red Rays = 9-Beam LiDAR | Cyan Arc = Nominal | Magenta Arc = VITA Shock Active")
    print("=" * 78)

    obs = sim.reset(seed=state["arena_seed"], shock_name="nominal")
    nav.reset_episode()
    if initial_shock != "nominal" and shock_step < 0:
        sim.set_shock(initial_shock)

    ep_step = 0
    goal_pause_until = 0.0
    last_hud_t = 0.0
    step_dt = 0.02  # 50 Hz real-time wall-clock pacing

    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=key_callback) as viewer:
        update_camera(viewer.cam, sim, state["cam_mode"])
        while viewer.is_running():
            loop_t0 = time.perf_counter()

            # Handle live hotkeys
            if state["pending_shock"] is not None:
                sh = state["pending_shock"]
                state["pending_shock"] = None
                sim.set_shock(sh)
                print(f"\n[LIVE SHOCK] Physics switched mid-walk -> {sh} ({MICRODUCK_SHOCKS[sh].description})")

            if state["pending_reset"] or (goal_pause_until > 0.0 and time.perf_counter() >= goal_pause_until):
                state["pending_reset"] = False
                goal_pause_until = 0.0
                state["arena_seed"] += 1
                obs = sim.reset(seed=state["arena_seed"], shock_name="nominal")
                nav.reset_episode()
                ep_step = 0
                print(f"\n[NEW ARENA #{state['arena_seed']}] 7 randomized pillars + goal ({sim.goal_xy[0]:.2f}, {sim.goal_xy[1]:+.2f})")

            if not state["paused"] and goal_pause_until == 0.0:
                if initial_shock != "nominal" and shock_step >= 0 and ep_step == shock_step:
                    sim.set_shock(initial_shock)
                    print(f"\n[AUTO SHOCK t={ep_step}] Injected {initial_shock} mid-walk!")

                t_plan = time.perf_counter()
                act = nav.plan_step(obs, use_hyper=state["use_hyper"])
                obs_n, _rew, term, trunc, info = sim.step(act)
                if state["use_hyper"]:
                    nav.observe_transition(obs, act, obs_n)
                ctrl_ms = (time.perf_counter() - t_plan) * 1000.0
                obs = obs_n
                ep_step += 1

                if term:
                    state["wins"] += 1
                    state["episodes"] += 1
                    print(
                        f"\n[GOAL REACHED!] Arena #{state['arena_seed']} solved in {ep_step} steps "
                        f"({state['wins']}/{state['episodes']} wins) — loading next arena..."
                    )
                    goal_pause_until = time.perf_counter() + 1.2
                elif trunc:
                    state["episodes"] += 1
                    print(f"\n[TIMEOUT] Arena #{state['arena_seed']} (dist={info['dist_to_goal']:.2f}m) — resetting...")
                    goal_pause_until = time.perf_counter() + 0.8

                # Compact 5 Hz terminal HUD
                now = time.perf_counter()
                if now - last_hud_t >= 0.20:
                    last_hud_t = now
                    dna_str = "ACTIVE (ZS)" if (nav.shock_active and state["use_hyper"]) else ("OFF" if not state["use_hyper"] else "DORMANT")
                    sys.stdout.write(
                        f"\r  Step {ep_step:3d} | Shock: {sim.active_shock.name:21s} | "
                        f"VITA DNA: {dna_str:11s} | Wound: {nav.last_wound:4.2f} | "
                        f"GoalDist: {info['dist_to_goal']:.2f}m | {ctrl_ms:4.1f}ms ({1000.0/max(ctrl_ms,0.1):3.0f}Hz)   "
                    )
                    sys.stdout.flush()

            with viewer.lock():
                update_camera(viewer.cam, sim, state["cam_mode"])
                add_vita_scene_overlays(viewer.user_scn, sim, obs, nav, state["use_hyper"], reset_ngeom=True)
            viewer.sync()

            # Pace loop to natural 50 Hz real-time walking
            elapsed = time.perf_counter() - loop_t0
            if elapsed < step_dt:
                time.sleep(step_dt - elapsed)


# ---------------------------------------------------------------------------
# Mode 2: Offline 3D Video / GIF Recorder (Works Headless & Inside Sandbox!)
# ---------------------------------------------------------------------------

def record_microduck_demo(
    out_path: str | Path,
    seed: int = 3000,
    scene: str = "vslam_room",
    shock_name: str = "steering_flip",
    shock_step: int = 45,
    use_hyper: bool = True,
    max_steps: int = 560,
    rebuild: bool = False,
) -> Path:
    """Render a smooth 3D MuJoCo GIF/MP4 of real ONNX-waddling MicroDuck with LiDAR rays & VITA planned arc."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sim = MicroDuckObstacleSim(seed=seed, scene=scene)
    nav = load_or_build_microduck_navigator(sim, force_rebuild=rebuild)

    obs = sim.reset(seed=seed, shock_name="nominal")
    nav.reset_episode()
    renderer = mujoco.Renderer(sim.model, height=420, width=640)
    cam = mujoco.MjvCamera()

    frames: List[np.ndarray] = []
    reached = False
    for t in range(max_steps):
        if shock_name != "nominal" and shock_step >= 0 and t == shock_step:
            sim.set_shock(shock_name)

        act = nav.plan_step(obs, use_hyper=use_hyper)
        obs_n, _rew, term, trunc, info = sim.step(act)
        if use_hyper:
            nav.observe_transition(obs, act, obs_n)
        obs = obs_n

        # Render every 3rd 50 Hz control step -> smooth ~17 FPS playback!
        if t % 3 == 0 or term or trunc:
            update_camera(cam, sim, mode=0)
            renderer.update_scene(sim.data, camera=cam)
            add_vita_scene_overlays(renderer.scene, sim, obs, nav, use_hyper=use_hyper, reset_ngeom=False)
            frame = renderer.render().copy()
            # Draw crisp top status bar directly in RGB (cyan = healthy, magenta = VITA zero-shot shock active!)
            bar_col = np.array([175, 70, 235] if (nav.shock_active and use_hyper) else [35, 145, 220], dtype=np.uint8)
            frame[:8, :, :] = bar_col
            frames.append(frame)

        if term:
            reached = True
            for _ in range(14):
                frames.append(frames[-1])
            break
        if trunc:
            break

    renderer.close()
    if out.suffix.lower() == ".gif":
        imageio.mimsave(out, frames, duration=0.055, loop=0)
    else:
        imageio.mimsave(out, frames, fps=18)
    print(
        f"[VITA Recorder] Saved {len(frames)} frames ({out.stat().st_size / 1024:.0f} KB) -> {out} "
        f"| walker={'ONNX velstand' if sim.use_onnx_walker else 'CPG'} | scene={scene} "
        f"| shock={shock_name}@{shock_step} | reached_goal={reached} | final_dist={info['dist_to_goal']:.2f}m",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive 3D MuJoCo Viewer for Pollen Robotics 14-DOF MicroDuck + VITA Phase R4")
    ap.add_argument("--seed", type=int, default=3000, help="Starting randomized indoor obstacle seed")
    ap.add_argument("--scene", type=str, default="vslam_room", choices=["vslam_room", "apartment", "pillars"], help="Official indoor MuJoCo scene")
    ap.add_argument("--shock", type=str, default="nominal", choices=list(MICRODUCK_SHOCKS.keys()), help="Optional auto-shock regime")
    ap.add_argument("--shock-step", type=int, default=-1, help="Step to auto-inject --shock (e.g. 45; -1 = immediate if shock != nominal)")
    ap.add_argument("--record", type=str, default="", help="Offline render path (.gif or .mp4) instead of opening interactive 3D window")
    ap.add_argument("--no-hyper", action="store_true", help="Disable VITA Zero-Shot LatentHyperDNA (for unadapted comparison)")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of cached MicroDuck VITA bundle")
    args = ap.parse_args()

    if args.record:
        record_microduck_demo(
            out_path=args.record,
            seed=args.seed,
            scene=args.scene,
            shock_name=args.shock,
            shock_step=args.shock_step,
            use_hyper=not args.no_hyper,
            rebuild=args.rebuild,
        )
        # Avoid Windows ROCm + MuJoCo OpenGL offscreen context teardown hang
        sys.stdout.flush()
        os._exit(0)
    else:
        run_interactive_viewer(
            seed=args.seed,
            scene=args.scene,
            initial_shock=args.shock,
            shock_step=args.shock_step,
            rebuild=args.rebuild,
        )


if __name__ == "__main__":
    main()
