"""True 3D continuous rigid-body physics world & perspective RGB camera renderer.

Supports:
  - 3D arena: x in [0, 64], y in [0, 64], z in [50, 110] (camera at (32, 32, 0))
  - 6-wall elastic bounces + 3D sphere-sphere elastic collisions
  - Composable 3D force regimes:
      * gravity_y       : downward +y acceleration
      * wind_z          : depthward +z crosswind pushing objects deeper into the scene
      * vortex_xy       : 3D cyclone swirl around the arena's central z-axis
      * thermal_updraft : localized invisible 3D updraft column (used in Phase 4)
  - Pinhole perspective 128x128x3 RGB rendering with depth-sorted Painter's algorithm,
    3D spherical shading, perspective room wireframe background, and depth-ordered 3D occluders.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

X_MIN, X_MAX = 0.0, 64.0
Y_MIN, Y_MAX = 0.0, 64.0
Z_MIN, Z_MAX = 50.0, 110.0

CAM_CX = 32.0
CAM_CY = 32.0
DEFAULT_IMG_SIZE = 128
DEFAULT_FOCAL = 92.0
DEFAULT_RADIUS = 4.5

PALETTE_3D = np.array([
    [0.95, 0.28, 0.26],  # crimson red
    [0.24, 0.86, 0.42],  # emerald green
    [0.26, 0.62, 0.98],  # cobalt blue
    [0.98, 0.78, 0.20],  # amber gold
    [0.86, 0.34, 0.94],  # magenta violet
    [0.22, 0.88, 0.88],  # cyan teal
], dtype=np.float32)


@dataclass
class BodyState3D:
    pos: np.ndarray        # (N, 3) float32 -> (x, y, z)
    vel: np.ndarray        # (N, 3) float32 -> (vx, vy, vz)
    radius: np.ndarray     # (N,) float32
    color: np.ndarray      # (N, 3) float32 in [0, 1]
    is_static: np.ndarray  # (N,) bool

    def copy(self) -> "BodyState3D":
        return BodyState3D(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            radius=self.radius.copy(),
            color=self.color.copy(),
            is_static=self.is_static.copy(),
        )


def project_point_3d(
    pos: np.ndarray,
    img_size: int = DEFAULT_IMG_SIZE,
    focal: float = DEFAULT_FOCAL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project (..., 3) 3D points to image (u, v) pixel coordinates."""
    cx = img_size * 0.5
    cy = img_size * 0.5
    z = np.maximum(pos[..., 2], 1.0)
    u = cx + focal * (pos[..., 0] - CAM_CX) / z
    v = cy + focal * (pos[..., 1] - CAM_CY) / z
    return u, v


def unproject_point_3d(
    u: float,
    v: float,
    z: float,
    img_size: int = DEFAULT_IMG_SIZE,
    focal: float = DEFAULT_FOCAL,
) -> np.ndarray:
    """Invert pinhole projection given pixel (u, v) and estimated depth z."""
    cx = img_size * 0.5
    cy = img_size * 0.5
    x = CAM_CX + (u - cx) * z / focal
    y = CAM_CY + (v - cy) * z / focal
    return np.array([x, y, z], dtype=np.float32)


def thermal_updraft_envelope(pos: np.ndarray) -> np.ndarray:
    """Smooth localized 3D column centered at (x=48, z=78) with radius ~10."""
    dx = (pos[:, 0] - 48.0) / 9.0
    dz = (pos[:, 2] - 78.0) / 10.0
    return np.exp(-0.5 * (dx * dx + dz * dz)).astype(np.float32)


def compute_3d_field_accel(
    pos: np.ndarray,
    vel: np.ndarray,
    weights: Dict[str, float],
    is_static: np.ndarray,
    custom_force_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Compute composable 3D external acceleration fields."""
    N = pos.shape[0]
    acc = np.zeros((N, 3), dtype=np.float32)

    g_y = float(weights.get("gravity_y", 0.0))
    if g_y != 0.0:
        acc[:, 1] += 0.24 * g_y

    w_z = float(weights.get("wind_z", 0.0))
    if w_z != 0.0:
        acc[:, 2] += 0.22 * w_z

    v_xy = float(weights.get("vortex_xy", 0.0))
    if v_xy != 0.0:
        dx = (pos[:, 0] - 32.0) / 24.0
        dy = (pos[:, 1] - 32.0) / 24.0
        r = np.sqrt(dx * dx + dy * dy + 0.12)
        # Tangential cyclone + gentle radial confinement
        acc[:, 0] += v_xy * (-0.22 * dy / r - 0.06 * dx)
        acc[:, 1] += v_xy * (0.22 * dx / r - 0.06 * dy)

    th = float(weights.get("thermal_updraft", 0.0))
    if th != 0.0:
        env = thermal_updraft_envelope(pos)
        acc[:, 1] += -0.62 * th * env  # strong upward buoyancy (-y)
        # Subtle upward centering pull inside the thermal chimney
        acc[:, 0] += -0.06 * th * env * (pos[:, 0] - 48.0) / 9.0
        acc[:, 2] += -0.06 * th * env * (pos[:, 2] - 78.0) / 10.0

    if custom_force_fn is not None:
        acc += custom_force_fn(pos, vel)

    acc[is_static] = 0.0
    return acc


def step_multi_physics_3d(
    state: BodyState3D,
    weights: Optional[Dict[str, float]] = None,
    dt: float = 1.0,
    substeps: int = 4,
    restitution: float = 0.92,
    wall_restitution: float = 0.92,
    drag: float = 0.004,
    custom_force_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Tuple[BodyState3D, np.ndarray]:
    """Advance 3D rigid-body world by dt using sub-stepped symplectic integration.

    Returns:
      next_state: updated BodyState3D
      had_contact: (N,) bool array indicating wall or body collision during this step
    """
    w = weights or {}
    pos = state.pos.copy().astype(np.float32)
    vel = state.vel.copy().astype(np.float32)
    rad = state.radius.astype(np.float32)
    is_static = state.is_static.astype(bool)
    N = pos.shape[0]
    had_contact = np.zeros(N, dtype=bool)
    h = dt / float(substeps)

    for _ in range(substeps):
        acc = compute_3d_field_accel(pos, vel, w, is_static, custom_force_fn=custom_force_fn)
        vel = vel + acc * h
        if drag > 0.0:
            vel *= max(0.0, 1.0 - drag * h)
        vel[is_static] = 0.0
        pos = pos + vel * h

        # 6-wall 3D arena collision
        bounds = [
            (0, X_MIN, X_MAX),
            (1, Y_MIN, Y_MAX),
            (2, Z_MIN, Z_MAX),
        ]
        for ax, lo, hi in bounds:
            for i in range(N):
                if is_static[i]:
                    continue
                r = rad[i]
                if pos[i, ax] < lo + r:
                    pos[i, ax] = lo + r
                    if vel[i, ax] < 0.0:
                        vel[i, ax] = -vel[i, ax] * wall_restitution
                    had_contact[i] = True
                elif pos[i, ax] > hi - r:
                    pos[i, ax] = hi - r
                    if vel[i, ax] > 0.0:
                        vel[i, ax] = -vel[i, ax] * wall_restitution
                    had_contact[i] = True

        # 3D sphere-sphere elastic collision
        for i in range(N):
            for j in range(i + 1, N):
                if is_static[i] and is_static[j]:
                    continue
                delta = pos[j] - pos[i]
                dist2 = float(np.dot(delta, delta))
                min_d = float(rad[i] + rad[j])
                if dist2 < min_d * min_d:
                    dist = max(float(np.sqrt(dist2)), 1e-5)
                    n = delta / dist
                    overlap = min_d - dist
                    if is_static[i]:
                        pos[j] += n * overlap
                    elif is_static[j]:
                        pos[i] -= n * overlap
                    else:
                        pos[i] -= 0.5 * n * overlap
                        pos[j] += 0.5 * n * overlap

                    rel_v = vel[j] - vel[i]
                    vn = float(np.dot(rel_v, n))
                    if vn < 0.0:
                        if is_static[i]:
                            vel[j] -= (1.0 + restitution) * vn * n
                        elif is_static[j]:
                            vel[i] += (1.0 + restitution) * vn * n
                        else:
                            imp = 0.5 * (1.0 + restitution) * vn * n
                            vel[i] += imp
                            vel[j] -= imp
                    had_contact[i] = True
                    had_contact[j] = True

    return BodyState3D(
        pos=pos,
        vel=vel,
        radius=state.radius.copy(),
        color=state.color.copy(),
        is_static=state.is_static.copy(),
    ), had_contact


def sample_random_state_3d(
    rng: np.random.Generator,
    n_bodies: int = 3,
    radius: float = DEFAULT_RADIUS,
    speed_range: Tuple[float, float] = (0.7, 1.9),
    min_sep_scale: float = 2.6,
    avoid_screen_overlap: bool = True,
    img_size: int = DEFAULT_IMG_SIZE,
    focal: float = DEFAULT_FOCAL,
) -> BodyState3D:
    """Sample collision-free 3D bodies well inside camera frustum."""
    pos = np.zeros((n_bodies, 3), dtype=np.float32)
    vel = np.zeros((n_bodies, 3), dtype=np.float32)
    rad = np.full(n_bodies, radius, dtype=np.float32)
    colors = PALETTE_3D[:n_bodies].copy()
    is_static = np.zeros(n_bodies, dtype=bool)

    margin = radius + 4.0
    for i in range(n_bodies):
        for _ in range(300):
            cand = np.array([
                rng.uniform(X_MIN + margin, X_MAX - margin),
                rng.uniform(Y_MIN + margin, Y_MAX - margin),
                rng.uniform(Z_MIN + margin + 2.0, Z_MAX - margin - 2.0),
            ], dtype=np.float32)
            ok = True
            u_c, v_c = project_point_3d(cand, img_size=img_size, focal=focal)
            r_c = focal * radius / cand[2]
            if u_c - r_c < 8 or u_c + r_c > img_size - 8 or v_c - r_c < 8 or v_c + r_c > img_size - 8:
                continue
            for j in range(i):
                if np.linalg.norm(cand - pos[j]) < min_sep_scale * radius:
                    ok = False
                    break
                if avoid_screen_overlap:
                    u_j, v_j = project_point_3d(pos[j], img_size=img_size, focal=focal)
                    r_j = focal * radius / pos[j, 2]
                    if np.hypot(u_c - u_j, v_c - v_j) < (r_c + r_j + 5.0):
                        ok = False
                        break
            if ok:
                pos[i] = cand
                break
        # Random 3D velocity vector
        d = rng.normal(size=3).astype(np.float32)
        d /= max(float(np.linalg.norm(d)), 1e-5)
        vel[i] = d * float(rng.uniform(*speed_range))

    return BodyState3D(pos=pos, vel=vel, radius=rad, color=colors, is_static=is_static)


def _build_room_background(img_size: int = DEFAULT_IMG_SIZE, focal: float = DEFAULT_FOCAL) -> np.ndarray:
    """Create a subtle dark 3D perspective room background with wireframe depth lines."""
    bg = np.zeros((img_size, img_size, 3), dtype=np.float32)
    yy = np.linspace(0.0, 1.0, img_size, dtype=np.float32)[:, None]
    bg[:, :, 0] = 0.045 + 0.025 * yy
    bg[:, :, 1] = 0.055 + 0.030 * yy
    bg[:, :, 2] = 0.080 + 0.045 * yy

    def draw_seg(p0, p1, col):
        u0, v0 = project_point_3d(np.array(p0, dtype=np.float32), img_size=img_size, focal=focal)
        u1, v1 = project_point_3d(np.array(p1, dtype=np.float32), img_size=img_size, focal=focal)
        steps = max(int(np.hypot(u1 - u0, v1 - v0) * 1.5), 2)
        ts = np.linspace(0.0, 1.0, steps)
        us = np.round(u0 + (u1 - u0) * ts).astype(int)
        vs = np.round(v0 + (v1 - v0) * ts).astype(int)
        valid = (us >= 0) & (us < img_size) & (vs >= 0) & (vs < img_size)
        bg[vs[valid], us[valid]] = col

    line_col = np.array([0.11, 0.13, 0.18], dtype=np.float32)
    # Back wall rectangle at Z_MAX
    corners_back = [
        (X_MIN, Y_MIN, Z_MAX), (X_MAX, Y_MIN, Z_MAX),
        (X_MAX, Y_MAX, Z_MAX), (X_MIN, Y_MAX, Z_MAX),
    ]
    for k in range(4):
        draw_seg(corners_back[k], corners_back[(k + 1) % 4], line_col)
    # Depth corner rails from Z_MIN to Z_MAX
    for x in (X_MIN, X_MAX):
        for y in (Y_MIN, Y_MAX):
            draw_seg((x, y, Z_MIN), (x, y, Z_MAX), line_col)
    # Subtle floor grid lines at y = Y_MAX
    grid_col = np.array([0.085, 0.10, 0.14], dtype=np.float32)
    for gx in (16.0, 32.0, 48.0):
        draw_seg((gx, Y_MAX, Z_MIN), (gx, Y_MAX, Z_MAX), grid_col)
    for gz in (65.0, 80.0, 95.0):
        draw_seg((X_MIN, Y_MAX, gz), (X_MAX, Y_MAX, gz), grid_col)
    return bg


_BG_CACHE: Dict[Tuple[int, float], np.ndarray] = {}


def render_perspective_3d(
    state: BodyState3D,
    img_size: int = DEFAULT_IMG_SIZE,
    focal: float = DEFAULT_FOCAL,
    occluder_box: Optional[Tuple[float, float, float, float, float, float]] = None,
    noise_std: float = 0.012,
    rng: Optional[np.random.Generator] = None,
    return_visibility: bool = False,
):
    """Render 3D state through a pinhole perspective camera (Painter's algorithm).

    occluder_box: optional (x0, x1, y0, y1, z_front, z_back) opaque 3D slate pillar.
    """
    key = (img_size, float(focal))
    if key not in _BG_CACHE:
        _BG_CACHE[key] = _build_room_background(img_size, focal)
    img = _BG_CACHE[key].copy()

    N = state.pos.shape[0]
    # Track owner ID per pixel for exact visibility evaluation (ground truth metric only)
    owner = np.full((img_size, img_size), -1, dtype=np.int32)
    expected_area = np.zeros(N, dtype=np.float32)

    # Build depth-sorted draw queue: (z_sort, kind, idx)
    draw_items = []
    for i in range(N):
        draw_items.append((float(state.pos[i, 2]), "sphere", i))
    if occluder_box is not None:
        # Draw occluder at its front depth so anything behind z_front is occluded
        draw_items.append((float(occluder_box[4]), "box", -1))

    # Far to near (descending z)
    draw_items.sort(key=lambda item: item[0], reverse=True)

    for _, kind, idx in draw_items:
        if kind == "box":
            x0, x1, y0, y1, zf, _ = occluder_box
            u0, v0 = project_point_3d(np.array([x0, y0, zf], dtype=np.float32), img_size=img_size, focal=focal)
            u1, v1 = project_point_3d(np.array([x1, y1, zf], dtype=np.float32), img_size=img_size, focal=focal)
            iu0 = max(0, int(np.floor(min(u0, u1))))
            iu1 = min(img_size, int(np.ceil(max(u0, u1))))
            iv0 = max(0, int(np.floor(min(v0, v1))))
            iv1 = min(img_size, int(np.ceil(max(v0, v1))))
            if iu1 > iu0 and iv1 > iv0:
                # Dark metallic charcoal 3D pillar (low saturation so color-based discovery ignores it)
                grad = np.linspace(0.20, 0.13, iu1 - iu0, dtype=np.float32)[None, :, None]
                pillar_col = np.concatenate([grad * 0.92, grad * 0.96, grad * 1.05], axis=-1)
                img[iv0:iv1, iu0:iu1] = pillar_col
                owner[iv0:iv1, iu0:iu1] = -2
        else:
            p = state.pos[idx]
            r_world = float(state.radius[idx])
            u_c, v_c = project_point_3d(p, img_size=img_size, focal=focal)
            r_px = float(focal * r_world / max(float(p[2]), 1.0))
            expected_area[idx] = float(np.pi * r_px * r_px)

            iu0 = max(0, int(np.floor(u_c - r_px - 1)))
            iu1 = min(img_size, int(np.ceil(u_c + r_px + 2)))
            iv0 = max(0, int(np.floor(v_c - r_px - 1)))
            iv1 = min(img_size, int(np.ceil(v_c + r_px + 2)))
            if iu1 <= iu0 or iv1 <= iv0:
                continue

            xs = (np.arange(iu0, iu1, dtype=np.float32) - u_c) / max(r_px, 1e-4)
            ys = (np.arange(iv0, iv1, dtype=np.float32) - v_c) / max(r_px, 1e-4)
            gx, gy = np.meshgrid(xs, ys)
            r2 = gx * gx + gy * gy
            mask = r2 <= 1.0
            if not np.any(mask):
                continue

            # 3D Lambertian + mild specular lighting from upper-left-front
            nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
            ndotl = np.clip(-0.35 * gx - 0.40 * gy + 0.85 * nz, 0.0, 1.0)
            # Subtle atmospheric depth cue (farther slightly dimmer, still bright & saturated)
            depth_att = float(np.clip(1.06 - 0.0020 * (p[2] - Z_MIN), 0.88, 1.06))
            shade = (0.42 + 0.58 * ndotl) * depth_att
            spec = 0.18 * np.power(np.clip(-0.25 * gx - 0.30 * gy + 0.92 * nz, 0.0, 1.0), 10.0)

            base_col = state.color[idx]
            patch = img[iv0:iv1, iu0:iu1]
            shaded = np.clip(base_col[None, None, :] * shade[:, :, None] + spec[:, :, None], 0.0, 1.0)
            patch[mask] = shaded[mask]
            owner[iv0:iv1, iu0:iu1][mask] = idx

    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        img = np.clip(img + gen.normal(0.0, noise_std, size=img.shape).astype(np.float32), 0.0, 1.0)

    if return_visibility:
        vis = np.zeros(N, dtype=np.float32)
        for i in range(N):
            vis[i] = float(np.sum(owner == i)) / max(float(expected_area[i]), 1.0)
        return img, np.clip(vis, 0.0, 1.0)
    return img


def rollout_3d(
    init_state: BodyState3D,
    n_steps: int,
    weights: Optional[Dict[str, float]] = None,
    occluder_box: Optional[Tuple[float, float, float, float, float, float]] = None,
    noise_std: float = 0.012,
    rng: Optional[np.random.Generator] = None,
    render: bool = True,
    img_size: int = DEFAULT_IMG_SIZE,
    focal: float = DEFAULT_FOCAL,
    custom_force_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
):
    """Roll out a 3D trajectory, optionally rendering perspective RGB video frames."""
    states = [init_state.copy()]
    contacts = [np.zeros(init_state.pos.shape[0], dtype=bool)]
    frames = []
    visibilities = []

    if render:
        f0, v0 = render_perspective_3d(
            init_state, img_size=img_size, focal=focal,
            occluder_box=occluder_box, noise_std=noise_std, rng=rng, return_visibility=True
        )
        frames.append(f0)
        visibilities.append(v0)

    cur = init_state.copy()
    for _ in range(n_steps):
        cur, hit = step_multi_physics_3d(cur, weights=weights, custom_force_fn=custom_force_fn)
        states.append(cur.copy())
        contacts.append(hit)
        if render:
            fr, vis = render_perspective_3d(
                cur, img_size=img_size, focal=focal,
                occluder_box=occluder_box, noise_std=noise_std, rng=rng, return_visibility=True
            )
            frames.append(fr)
            visibilities.append(vis)

    return {
        "states": states,
        "contacts": np.stack(contacts, axis=0),
        "frames": np.stack(frames, axis=0) if render else None,
        "visibilities": np.stack(visibilities, axis=0) if render else None,
    }
