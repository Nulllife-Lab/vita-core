"""Stage 3A: Continuous 64x64 RGB Video & 2D Physics World Simulator.

Supports 3 distinct continuous physical regimes (used to generate raw noisy RGB
video streams — NEVER leaked to the learned Physics DNA cores!):
  1. 'billiards'      : Zero-gravity elastic ball-ball & ball-wall collisions
  2. 'gravity_bounce' : Downward gravity + inelastic floor/wall/ball bouncing
  3. 'orbital_magnet' : Continuous long-range pairwise attraction (orbiting bodies)

Also supports opaque camera occlusion curtains (hiding 40-50% of the camera frame),
mid-video physics regime switches, and counterfactual object grafts/removals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


WORLD_SIZE = 64.0
IMG_SIZE = 64

# Distinct high-contrast continuous RGB object colors
OBJ_PALETTE = np.array(
    [
        [0.95, 0.28, 0.25],  # red
        [0.20, 0.62, 0.98],  # blue
        [0.22, 0.85, 0.45],  # green
        [0.98, 0.78, 0.18],  # gold
        [0.82, 0.32, 0.95],  # purple
        [0.98, 0.52, 0.16],  # orange
    ],
    dtype=np.float32,
)


@dataclass
class BodyState:
    """True continuous physical state of N circular bodies (for simulation & ground-truth eval)."""

    pos: np.ndarray  # (N, 2) float32 (x, y) in [0, 64]
    vel: np.ndarray  # (N, 2) float32 (vx, vy)
    radius: np.ndarray  # (N,) float32
    color: np.ndarray  # (N, 3) float32 RGB in [0, 1]
    is_static: np.ndarray  # (N,) bool (e.g., grafted bumper or central anchor)

    def copy(self) -> "BodyState":
        return BodyState(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            radius=self.radius.copy(),
            color=self.color.copy(),
            is_static=self.is_static.copy(),
        )


def make_random_scene(
    regime: str = "billiards",
    n_bodies: int = 4,
    rng: Optional[np.random.Generator] = None,
    exclude_x_band: Optional[tuple[float, float]] = None,
    include_static_bumper: bool = False,
) -> BodyState:
    """Create a well-separated random continuous 2D physical scene."""
    if rng is None:
        rng = np.random.default_rng()

    pos = np.zeros((n_bodies, 2), dtype=np.float32)
    vel = np.zeros((n_bodies, 2), dtype=np.float32)
    rad = np.full(n_bodies, 4.2, dtype=np.float32)
    col = OBJ_PALETTE[:n_bodies].copy()
    static = np.zeros(n_bodies, dtype=bool)

    if regime in ("orbital_magnet", "orbital_clean"):
        # Central heavy static star + (n_bodies - 1) orbiting satellites!
        pos[0] = [WORLD_SIZE / 2.0, WORLD_SIZE / 2.0]
        vel[0] = [0.0, 0.0]
        rad[0] = 5.5
        static[0] = True
        for i in range(1, n_bodies):
            for _ in range(100):
                ang = 2.0 * np.pi * (i - 1) / max(1, n_bodies - 1) + float(rng.uniform(-0.35, 0.35))
                dist = float(rng.uniform(13.0, 22.0))
                cand = np.array([WORLD_SIZE / 2.0 + dist * np.cos(ang), WORLD_SIZE / 2.0 + dist * np.sin(ang)], dtype=np.float32)
                if exclude_x_band is not None and (exclude_x_band[0] <= cand[0] <= exclude_x_band[1]):
                    continue
                if np.all(np.linalg.norm(pos[:i] - cand, axis=1) > (rad[:i] + 3.8 + 3.5)):
                    pos[i] = cand
                    break
            else:
                # Fallback angle on the right side outside left-side occluder
                ang = float(rng.uniform(-0.9, 0.9))
                dist = float(rng.uniform(13.0, 21.0))
                pos[i] = [WORLD_SIZE / 2.0 + dist * np.cos(ang), WORLD_SIZE / 2.0 + dist * np.sin(ang)]
            # Near-circular tangential orbital speed v = sqrt(GM / r) where GM = 38.0
            d_vec = pos[i] - pos[0]
            dist = float(np.linalg.norm(d_vec)) + 1e-5
            ang = float(np.arctan2(d_vec[1], d_vec[0]))
            speed = np.sqrt(38.0 / dist) * float(rng.uniform(0.88, 1.10))
            sign = 1.0 if (i % 2 == 1) else -1.0
            vel[i] = [-sign * speed * np.sin(ang), sign * speed * np.cos(ang)]
            rad[i] = 3.8
        return BodyState(pos, vel, rad, col, static)

    # Place non-overlapping dynamic balls (and optional static bumper for billiards/gravity training)
    for i in range(n_bodies):
        if include_static_bumper and i == 0:
            static[0] = True
            rad[0] = float(rng.uniform(4.4, 5.5))
        for _ in range(300):
            if exclude_x_band is not None:
                # Sample uniformly from left or right valid regions outside the occluder band
                left_w = max(0.0, exclude_x_band[0] - 6.5)
                right_w = max(0.0, (WORLD_SIZE - 6.5) - exclude_x_band[1])
                if rng.random() < left_w / max(left_w + right_w, 1e-5):
                    cx = float(rng.uniform(6.5, exclude_x_band[0]))
                else:
                    cx = float(rng.uniform(exclude_x_band[1], WORLD_SIZE - 6.5))
            else:
                cx = float(rng.uniform(8.0, WORLD_SIZE - 8.0))
            if regime in ("gravity_bounce", "gravity") and not static[i]:
                cy = float(rng.uniform(8.0, WORLD_SIZE * 0.58))
            else:
                cy = float(rng.uniform(8.0, WORLD_SIZE - 8.0))
            cand = np.array([cx, cy], dtype=np.float32)
            if i == 0 or np.all(np.linalg.norm(pos[:i] - cand, axis=1) > (rad[:i] + rad[i] + 3.2)):
                pos[i] = cand
                break
        if static[i]:
            vel[i] = [0.0, 0.0]
        elif regime in ("billiards", "billiards_clean"):
            ang = float(rng.uniform(0, 2 * np.pi))
            spd = float(rng.uniform(1.4, 2.6))
            vx, vy = spd * np.cos(ang), spd * np.sin(ang)
            if exclude_x_band is not None:
                # Aim horizontal velocity toward the curtain so balls cross behind it!
                mid = 0.5 * (exclude_x_band[0] + exclude_x_band[1])
                vx = abs(vx) if pos[i, 0] < mid else -abs(vx)
                if abs(vx) < 1.1:
                    vx = 1.4 if pos[i, 0] < mid else -1.4
            vel[i] = [vx, vy]
        elif regime in ("gravity_bounce", "gravity"):
            vx = float(rng.uniform(-2.0, 2.0))
            if exclude_x_band is not None:
                mid = 0.5 * (exclude_x_band[0] + exclude_x_band[1])
                vx = float(rng.uniform(1.2, 2.3)) if pos[i, 0] < mid else float(rng.uniform(-2.3, -1.2))
            vel[i] = [vx, float(rng.uniform(-0.8, 0.5))]
        elif regime == "crosswind":
            ang = float(rng.uniform(0, 2 * np.pi))
            spd = float(rng.uniform(1.0, 2.2))
            vel[i] = [spd * np.cos(ang), spd * np.sin(ang)]
    return BodyState(pos, vel, rad, col, static)


def step_multi_physics(
    state: BodyState,
    weights: dict[str, float],
    dt: float = 1.0,
    substeps: int = 4,
) -> BodyState:
    """Advance ground-truth continuous physics under an arbitrary continuous superposition of force laws.

    Supported weight keys:
      - 'gravity'        : downward gravity (+0.24 y)
      - 'orbital_magnet' : inverse-square attraction toward static anchors (+ weak mutual pull)
      - 'crosswind'      : rightward aerodynamic wind (+0.16 x)
      - 'swirl_vortex'   : Stage 5 mystery law — clockwise cyclone swirl field around arena center
      - 'viscous_drag'   : Stage 5 mystery law — velocity-dependent hydrodynamic drag (-0.15 * v)
    """
    s = state.copy()
    N = len(s.pos)
    h = dt / substeps
    w_grav = float(weights.get("gravity", 0.0))
    w_orb = float(weights.get("orbital_magnet", 0.0))
    w_wind = float(weights.get("crosswind", 0.0))
    w_vort = float(weights.get("swirl_vortex", 0.0))
    w_drag = float(weights.get("viscous_drag", 0.0))

    for _ in range(substeps):
        acc = np.zeros_like(s.vel)
        if w_grav != 0.0:
            acc[~s.is_static, 1] += 0.24 * w_grav
        if w_wind != 0.0:
            acc[~s.is_static, 0] += 0.16 * w_wind
        if w_vort != 0.0:
            # Smooth tangential clockwise swirl around arena center (32, 32) — orthogonal to gravity, wind & radial pull!
            dx = s.pos[~s.is_static, 0] - (WORLD_SIZE / 2.0)
            dy = s.pos[~s.is_static, 1] - (WORLD_SIZE / 2.0)
            r = np.sqrt(dx**2 + dy**2 + 36.0)
            # Clockwise tangent (-dy/r, +dx/r) scaled to strong continuous acceleration (~0.26 px/frame^2)
            acc[~s.is_static, 0] += w_vort * 0.28 * (-dy / r)
            acc[~s.is_static, 1] += w_vort * 0.28 * (dx / r)
        if w_drag != 0.0:
            # Hydrodynamic viscous drag opposing instantaneous velocity (-0.22 * v)
            acc[~s.is_static] += -0.22 * w_drag * s.vel[~s.is_static]
        if w_orb != 0.0:
            for i in range(N):
                if s.is_static[i]:
                    continue
                for j in range(N):
                    if i == j:
                        continue
                    d = s.pos[j] - s.pos[i]
                    r2 = float(d[0] ** 2 + d[1] ** 2) + 16.0
                    r = np.sqrt(r2)
                    if s.is_static[j]:
                        acc[i] += w_orb * (38.0 / (r2 * r)) * d
                    else:
                        acc[i] += w_orb * (4.0 / (r2 * r)) * d

        s.vel[~s.is_static] += acc[~s.is_static] * h
        s.pos[~s.is_static] += s.vel[~s.is_static] * h

        # Clean elastic collisions (consistent across force-field primitives so force superposition is exact!)
        rest_wall = 0.96
        for i in range(N):
            if s.is_static[i]:
                continue
            r = float(s.radius[i])
            if s.pos[i, 0] < r:
                s.pos[i, 0] = r
                s.vel[i, 0] = abs(s.vel[i, 0]) * rest_wall
            elif s.pos[i, 0] > WORLD_SIZE - r:
                s.pos[i, 0] = WORLD_SIZE - r
                s.vel[i, 0] = -abs(s.vel[i, 0]) * rest_wall
            if s.pos[i, 1] < r:
                s.pos[i, 1] = r
                s.vel[i, 1] = abs(s.vel[i, 1]) * rest_wall
            elif s.pos[i, 1] > WORLD_SIZE - r:
                s.pos[i, 1] = WORLD_SIZE - r
                s.vel[i, 1] = -abs(s.vel[i, 1]) * rest_wall

        rest_pair = 0.96
        for i in range(N):
            for j in range(i + 1, N):
                delta = s.pos[j] - s.pos[i]
                dist = float(np.linalg.norm(delta))
                min_d = float(s.radius[i] + s.radius[j])
                if 1e-6 < dist < min_d:
                    n = delta / dist
                    overlap = min_d - dist
                    if s.is_static[i] and not s.is_static[j]:
                        s.pos[j] += n * overlap
                        vn = float(np.dot(s.vel[j], n))
                        if vn < 0:
                            s.vel[j] -= (1.0 + rest_pair) * vn * n
                    elif s.is_static[j] and not s.is_static[i]:
                        s.pos[i] -= n * overlap
                        vn = float(np.dot(s.vel[i], n))
                        if vn > 0:
                            s.vel[i] -= (1.0 + rest_pair) * vn * n
                    elif not s.is_static[i] and not s.is_static[j]:
                        s.pos[i] -= 0.5 * n * overlap
                        s.pos[j] += 0.5 * n * overlap
                        rel_v = s.vel[j] - s.vel[i]
                        vn = float(np.dot(rel_v, n))
                        if vn < 0:
                            imp = 0.5 * (1.0 + rest_pair) * vn * n
                            s.vel[i] += imp
                            s.vel[j] -= imp
    return s


def simulate_multi_video(
    init_state: BodyState,
    weights: dict[str, float],
    n_frames: int = 42,
    occluder_x: Optional[tuple[int, int]] = None,
    noise_std: float = 0.015,
    switch_frame: Optional[int] = None,
    switch_weights: Optional[dict[str, float]] = None,
    seed: int = 0,
) -> tuple[list[BodyState], list[np.ndarray]]:
    """Roll out a continuous multi-physics hybrid video (with optional occluder & live hybrid shock)."""
    rng = np.random.default_rng(seed)
    states = [init_state.copy()]
    frames = [render_rgb_frame(init_state, occluder_x=occluder_x, noise_std=noise_std, rng=rng)]
    cur = init_state.copy()
    for t in range(1, n_frames):
        w = switch_weights if (switch_frame is not None and switch_weights is not None and t >= switch_frame) else weights
        cur = step_multi_physics(cur, w)
        states.append(cur.copy())
        frames.append(render_rgb_frame(cur, occluder_x=occluder_x, noise_std=noise_std, rng=rng))
    return states, frames


def step_true_physics(state: BodyState, regime: str, dt: float = 1.0, substeps: int = 4) -> BodyState:
    """Advance ground-truth continuous physics by 1 video frame (using small substeps for exact collisions)."""
    if regime == "gravity":
        return step_multi_physics(state, {"gravity": 1.0}, dt=dt, substeps=substeps)
    if regime == "crosswind":
        return step_multi_physics(state, {"crosswind": 1.0}, dt=dt, substeps=substeps)
    if regime == "billiards_clean":
        return step_multi_physics(state, {}, dt=dt, substeps=substeps)
    if regime == "orbital_clean":
        return step_multi_physics(state, {"orbital_magnet": 1.0}, dt=dt, substeps=substeps)
    s = state.copy()
    N = len(s.pos)
    h = dt / substeps

    for _ in range(substeps):
        acc = np.zeros_like(s.vel)
        if regime == "gravity_bounce":
            acc[~s.is_static, 1] += 0.24  # downward gravity (+y is down in image coords)
        elif regime == "orbital_magnet":
            # Softened inverse-square attraction toward heavy static bodies + gentle repulsion between dynamic bodies
            for i in range(N):
                if s.is_static[i]:
                    continue
                for j in range(N):
                    if i == j:
                        continue
                    d = s.pos[j] - s.pos[i]
                    r2 = float(d[0] ** 2 + d[1] ** 2) + 16.0
                    r = np.sqrt(r2)
                    if s.is_static[j]:
                        acc[i] += (38.0 / (r2 * r)) * d
                    else:
                        # Weak mutual attraction / spring coupling
                        acc[i] += (4.0 / (r2 * r)) * d

        s.vel[~s.is_static] += acc[~s.is_static] * h
        if regime == "gravity_bounce":
            s.vel[~s.is_static] *= 0.997  # tiny air damping
        s.pos[~s.is_static] += s.vel[~s.is_static] * h

        # Wall collisions
        rest_wall = 0.82 if regime == "gravity_bounce" else 0.99
        for i in range(N):
            if s.is_static[i]:
                continue
            r = float(s.radius[i])
            if s.pos[i, 0] < r:
                s.pos[i, 0] = r
                s.vel[i, 0] = abs(s.vel[i, 0]) * rest_wall
            elif s.pos[i, 0] > WORLD_SIZE - r:
                s.pos[i, 0] = WORLD_SIZE - r
                s.vel[i, 0] = -abs(s.vel[i, 0]) * rest_wall
            if s.pos[i, 1] < r:
                s.pos[i, 1] = r
                s.vel[i, 1] = abs(s.vel[i, 1]) * rest_wall
            elif s.pos[i, 1] > WORLD_SIZE - r:
                s.pos[i, 1] = WORLD_SIZE - r
                s.vel[i, 1] = -abs(s.vel[i, 1]) * rest_wall

        # Pairwise elastic/inelastic collisions
        rest_pair = 0.85 if regime == "gravity_bounce" else 0.99
        for i in range(N):
            for j in range(i + 1, N):
                delta = s.pos[j] - s.pos[i]
                dist = float(np.linalg.norm(delta))
                min_d = float(s.radius[i] + s.radius[j])
                if 1e-6 < dist < min_d:
                    n = delta / dist
                    overlap = min_d - dist
                    if s.is_static[i] and not s.is_static[j]:
                        s.pos[j] += n * overlap
                        vn = float(np.dot(s.vel[j], n))
                        if vn < 0:
                            s.vel[j] -= (1.0 + rest_pair) * vn * n
                    elif s.is_static[j] and not s.is_static[i]:
                        s.pos[i] -= n * overlap
                        vn = float(np.dot(s.vel[i], n))
                        if vn > 0:
                            s.vel[i] -= (1.0 + rest_pair) * vn * n
                    elif not s.is_static[i] and not s.is_static[j]:
                        s.pos[i] -= 0.5 * n * overlap
                        s.pos[j] += 0.5 * n * overlap
                        rel_v = s.vel[j] - s.vel[i]
                        vn = float(np.dot(rel_v, n))
                        if vn < 0:
                            imp = 0.5 * (1.0 + rest_pair) * vn * n
                            s.vel[i] += imp
                            s.vel[j] -= imp
    return s


def render_rgb_frame(
    state: BodyState,
    occluder_x: Optional[tuple[int, int]] = None,
    noise_std: float = 0.015,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render anti-aliased continuous 64x64x3 RGB camera frame with optional opaque occlusion curtain."""
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    img = np.full((IMG_SIZE, IMG_SIZE, 3), 0.06, dtype=np.float32)  # dark studio background

    for i in range(len(state.pos)):
        cx, cy = float(state.pos[i, 0]), float(state.pos[i, 1])
        r = float(state.radius[i])
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        # Smooth anti-aliased circle coverage + subtle 3D shading
        alpha = np.clip((r + 0.5 - dist), 0.0, 1.0)[..., None]
        shade = np.clip(1.05 - 0.35 * (dist / max(r, 1.0)) ** 2, 0.5, 1.15)[..., None]
        col = state.color[i][None, None, :] * shade
        if state.is_static[i]:
            # Subtle white ring on static bumpers/stars
            ring = (np.abs(dist - r * 0.72) < 0.7)[..., None]
            col = np.where(ring, 0.92, col)
        img = img * (1.0 - alpha) + col * alpha

    if noise_std > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        img = img + rng.normal(0.0, noise_std, img.shape).astype(np.float32)

    if occluder_x is not None:
        x0, x1 = occluder_x
        # Opaque charcoal-blue camera occlusion curtain (hides everything behind it!)
        img[:, x0:x1] = np.array([0.16, 0.18, 0.24], dtype=np.float32)
        # Subtle vertical hatch edges on curtain
        img[:, max(0, x0) : min(IMG_SIZE, x0 + 1)] = 0.38
        img[:, max(0, x1 - 1) : min(IMG_SIZE, x1)] = 0.38

    return np.clip(img, 0.0, 1.0)


def simulate_video(
    init_state: BodyState,
    regime: str,
    n_frames: int = 45,
    occluder_x: Optional[tuple[int, int]] = None,
    noise_std: float = 0.015,
    switch_frame: Optional[int] = None,
    switch_regime: Optional[str] = None,
    seed: int = 0,
) -> tuple[list[BodyState], list[np.ndarray]]:
    """Roll out a continuous physics video (states + noisy RGB frames)."""
    rng = np.random.default_rng(seed)
    states = [init_state.copy()]
    frames = [render_rgb_frame(init_state, occluder_x=occluder_x, noise_std=noise_std, rng=rng)]
    cur = init_state.copy()
    for t in range(1, n_frames):
        reg = switch_regime if (switch_frame is not None and switch_regime is not None and t >= switch_frame) else regime
        cur = step_true_physics(cur, reg)
        states.append(cur.copy())
        frames.append(render_rgb_frame(cur, occluder_x=occluder_x, noise_std=noise_std, rng=rng))
    return states, frames
