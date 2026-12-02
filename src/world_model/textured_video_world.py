"""Stage 4A: Photorealistic Procedural Natural & Textured 64x64x3 RGB Video Renderer.

Replaces Stage 3's flat dark studio and solid-color circles with challenging real-world
visual nuisances that completely break naive color-threshold trackers:
  1. Cluttered multi-octave natural backgrounds:
       - 'wood_table'   : warm oak grain planks + lighting vignette
       - 'grass_meadow' : mottled green/tan organic grass & soil noise
       - 'mosaic_tile'  : geometric sunlit ceramic tile grid with grout lines
       - 'sunlit_stone' : rough multi-scale concrete/stone with diagonal sunbeam
  2. Multi-color textured rotating 3D-shaded objects (NO flat single-color blobs!):
       - Soccer ball (black/white hexagonal/pentagonal patches)
       - Beach ball (6-panel red/white/blue/yellow rotating wedges)
       - Earth/Jupiter marble (swirled banded globe + specular highlight)
       - Striped pool ball (bold white band + numbered core)
       - Brass mechanical star anchor (metallic radial gear + dark center)
       - Granite static bumper (speckled stone cylinder)
  3. Soft directional cast drop shadows + per-frame global lighting flicker (+-14%) + sensor noise.
  4. Textured natural camera occluders with UNKNOWN appearance (never hardcoded in tracker!):
       - 'wood_plank'   : vertical timber beam with wood grain & bevel shadow
       - 'brick_pillar' : terracotta masonry wall with mortar joints
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter

from src.world_model.continuous_world import BodyState, IMG_SIZE, step_multi_physics


BG_STYLES = ("wood_table", "grass_meadow", "mosaic_tile", "sunlit_stone")
OCCLUDER_STYLES = ("wood_plank", "brick_pillar")
OBJ_TEXTURES = ("soccer", "beach", "marble", "striped", "checkered", "brass_star")


def _smooth_noise(h: int, w: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    n = rng.standard_normal((h, w)).astype(np.float32)
    f = gaussian_filter(n, sigma=sigma, mode="wrap")
    f = (f - f.min()) / max(float(f.max() - f.min()), 1e-5)
    return f.astype(np.float32)


def make_natural_background(style: str, seed: int = 0) -> np.ndarray:
    """Generate a rich, cluttered 64x64x3 procedural natural background texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    n_low = _smooth_noise(IMG_SIZE, IMG_SIZE, 6.0, rng)
    n_mid = _smooth_noise(IMG_SIZE, IMG_SIZE, 2.2, rng)
    n_hi = _smooth_noise(IMG_SIZE, IMG_SIZE, 0.8, rng)

    if style == "wood_table":
        # Warm oak wood grain + horizontal plank seams
        grain = 0.5 + 0.5 * np.sin((yy * 0.75 + 4.5 * n_low + 1.5 * n_mid) * 1.4)
        seam = ((yy.astype(np.int32) % 16) == 0).astype(np.float32)
        base = np.stack(
            [
                0.42 + 0.22 * grain + 0.08 * n_hi - 0.16 * seam,
                0.28 + 0.16 * grain + 0.06 * n_hi - 0.12 * seam,
                0.15 + 0.09 * grain + 0.04 * n_hi - 0.08 * seam,
            ],
            axis=-1,
        )
    elif style == "grass_meadow":
        # Mottled sunlit grass & earth patches (high green/brown texture clutter!)
        patch = 0.55 * n_low + 0.30 * n_mid + 0.15 * n_hi
        blades = 0.5 + 0.5 * np.sin(xx * 1.9 + yy * 0.7 + 5.0 * n_mid)
        base = np.stack(
            [
                0.18 + 0.20 * patch + 0.06 * blades,
                0.30 + 0.28 * patch + 0.09 * blades,
                0.12 + 0.12 * patch + 0.03 * n_hi,
            ],
            axis=-1,
        )
    elif style == "mosaic_tile":
        # Sunlit terracotta & cream checkered tiles with mortar lines (strong geometric clutter!)
        tx = (xx.astype(np.int32) // 10)
        ty = (yy.astype(np.int32) // 10)
        chk = ((tx + ty) % 2).astype(np.float32)
        grout = (((xx.astype(np.int32) % 10) == 0) | ((yy.astype(np.int32) % 10) == 0)).astype(np.float32)
        c1 = np.array([0.56, 0.44, 0.34], dtype=np.float32)
        c2 = np.array([0.32, 0.38, 0.45], dtype=np.float32)
        base = chk[..., None] * c1 + (1.0 - chk[..., None]) * c2
        base += (n_mid[..., None] - 0.5) * 0.14 + (n_hi[..., None] - 0.5) * 0.08
        base = base * (1.0 - 0.45 * grout[..., None]) + 0.12 * grout[..., None]
    else:  # sunlit_stone
        # Rough speckled stone/asphalt with warm diagonal sunbeam
        sun = np.clip(0.85 + 0.28 * np.sin((xx + yy) / 22.0), 0.65, 1.18)[..., None]
        g = 0.26 + 0.22 * n_low + 0.14 * n_mid + 0.12 * n_hi
        base = np.stack([g * 1.05, g * 1.01, g * 0.96], axis=-1) * sun

    # Subtle natural camera vignette + top-left directional illumination
    dx = (xx - IMG_SIZE * 0.42) / IMG_SIZE
    dy = (yy - IMG_SIZE * 0.38) / IMG_SIZE
    vign = np.clip(1.08 - 0.42 * (dx**2 + dy**2), 0.65, 1.12)[..., None]
    return np.clip(base * vign, 0.04, 0.94).astype(np.float32)


def _render_textured_occluder(img: np.ndarray, occluder_x: tuple[int, int], style: str, seed: int = 0) -> np.ndarray:
    """Overlay an UNKNOWN natural textured occluder (wood plank or brick pillar) onto img."""
    out = img.copy()
    x0, x1 = max(0, int(occluder_x[0])), min(IMG_SIZE, int(occluder_x[1]))
    if x1 <= x0:
        return out
    rng = np.random.default_rng(seed + 999)
    yy, xx = np.mgrid[0:IMG_SIZE, x0:x1].astype(np.float32)
    w = x1 - x0
    n_lo = _smooth_noise(IMG_SIZE, max(w, 2), 3.0, rng)[:, :w]
    n_hi = _smooth_noise(IMG_SIZE, max(w, 2), 0.9, rng)[:, :w]

    if style == "wood_plank":
        grain = 0.5 + 0.5 * np.sin((xx * 1.3 + 4.0 * n_lo) * 1.5)
        plank = np.stack(
            [
                0.38 + 0.18 * grain + 0.06 * n_hi,
                0.24 + 0.12 * grain + 0.04 * n_hi,
                0.13 + 0.07 * grain + 0.03 * n_hi,
            ],
            axis=-1,
        )
        # Beveled dark edges on the timber beam
        plank[:, :1] *= 0.55
        plank[:, -1:] *= 0.55
        out[:, x0:x1] = np.clip(plank, 0.0, 1.0)
    else:  # brick_pillar
        row = (yy.astype(np.int32) // 8)
        off = (row % 2) * 5
        mortar_y = (yy.astype(np.int32) % 8) == 0
        mortar_x = ((xx.astype(np.int32) + off) % 10) == 0
        mortar = (mortar_y | mortar_x).astype(np.float32)[..., None]
        brick = np.stack(
            [
                0.55 + 0.16 * n_lo + 0.08 * n_hi,
                0.22 + 0.08 * n_lo + 0.05 * n_hi,
                0.16 + 0.06 * n_lo + 0.04 * n_hi,
            ],
            axis=-1,
        )
        col = brick * (1.0 - mortar) + np.array([0.62, 0.60, 0.56], dtype=np.float32) * mortar
        out[:, x0:x1] = np.clip(col, 0.0, 1.0)

    # Soft cast shadow to the right of the occluder beam
    sh_end = min(IMG_SIZE, x1 + 4)
    if sh_end > x1:
        fade = np.linspace(0.62, 0.96, sh_end - x1, dtype=np.float32)[None, :, None]
        out[:, x1:sh_end] *= fade
    return out


def _sample_object_texture(
    tex_type: str,
    lx: np.ndarray,
    ly: np.ndarray,
    r: float,
    angle: float,
    tint: np.ndarray,
) -> np.ndarray:
    """Render rich multi-color 3D-shaded textured appearance in local normalized coords (lx, ly)."""
    # Rotate local coordinates by object spin angle!
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    ux = (lx * ca - ly * sa) / max(r, 1.0)
    uy = (lx * sa + ly * ca) / max(r, 1.0)
    rr = np.sqrt(ux**2 + uy**2)
    ang = np.arctan2(uy, ux)

    if tex_type == "soccer":
        # Classic high-contrast black-and-white soccer ball (multi-patch!)
        center_blk = rr < 0.36
        outer_blk = (rr > 0.66) & (np.cos(5.0 * ang) > 0.25)
        is_blk = (center_blk | outer_blk)[..., None]
        col = np.where(is_blk, np.array([0.10, 0.11, 0.13], dtype=np.float32), np.array([0.96, 0.96, 0.94], dtype=np.float32))
    elif tex_type == "beach":
        # 6-panel bright multi-color beach ball (red/white/blue/yellow/white/green!)
        sector = np.floor(((ang + np.pi) / (2.0 * np.pi)) * 6.0).astype(np.int32) % 6
        pal = np.array(
            [
                [0.95, 0.20, 0.20],
                [0.96, 0.96, 0.96],
                [0.16, 0.54, 0.96],
                [0.98, 0.82, 0.16],
                [0.96, 0.96, 0.96],
                [0.18, 0.82, 0.42],
            ],
            dtype=np.float32,
        )
        col = pal[sector]
        col = np.where((rr < 0.22)[..., None], np.array([0.98, 0.95, 0.85], dtype=np.float32), col)
    elif tex_type == "marble":
        # Banded swirling planetary marble (cyan / indigo / gold streaks)
        wave = 0.5 + 0.5 * np.sin(uy * 6.5 + 1.8 * np.sin(ux * 4.5))
        c_a = np.array([0.15, 0.42, 0.86], dtype=np.float32)
        c_b = np.array([0.92, 0.78, 0.38], dtype=np.float32)
        col = wave[..., None] * c_a + (1.0 - wave[..., None]) * c_b
    elif tex_type == "striped":
        # Pool ball: vivid tint color with crisp white equatorial stripe + dark center dot
        stripe = (np.abs(uy) < 0.34)[..., None]
        col = np.where(stripe, np.array([0.96, 0.95, 0.92], dtype=np.float32), tint[None, None, :])
        dot = (rr < 0.20)[..., None]
        col = np.where(dot, np.array([0.12, 0.12, 0.16], dtype=np.float32), col)
    elif tex_type == "checkered":
        # High-contrast magenta/white checkered token
        chk = (((np.floor(ux * 2.5) + np.floor(uy * 2.5)).astype(np.int32) % 2) == 0)[..., None]
        col = np.where(chk, np.array([0.92, 0.24, 0.78], dtype=np.float32), np.array([0.95, 0.95, 0.92], dtype=np.float32))
    else:  # brass_star (static anchor / bumper)
        # Metallic brass/crimson gear star with bright inner ring & radial spokes
        spokes = (np.cos(6.0 * ang) > 0.15) & (rr > 0.45) & (rr < 0.88)
        ring = np.abs(rr - 0.65) < 0.12
        col = np.full(ux.shape + (3,), np.array([0.82, 0.24, 0.18], dtype=np.float32), dtype=np.float32)
        col = np.where(spokes[..., None], np.array([0.96, 0.78, 0.26], dtype=np.float32), col)
        col = np.where(ring[..., None], np.array([0.98, 0.96, 0.90], dtype=np.float32), col)

    # 3D Lambertian + Phong specular shading (light from top-left!)
    nx = lx / max(r, 1.0)
    ny = ly / max(r, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))
    diff = np.clip(-0.42 * nx - 0.48 * ny + 0.76 * nz, 0.28, 1.15)[..., None]
    spec = (np.clip(-0.32 * nx - 0.36 * ny + 0.87 * nz, 0.0, 1.0) ** 14)[..., None] * 0.42
    return np.clip(col * diff + spec, 0.0, 1.0).astype(np.float32)


def render_textured_frame(
    state: BodyState,
    background: np.ndarray,
    textures: list[str],
    angles: Optional[np.ndarray] = None,
    occluder_x: Optional[tuple[int, int]] = None,
    occluder_style: str = "wood_plank",
    occluder_seed: int = 0,
    light_gain: float = 1.0,
    noise_std: float = 0.022,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a photorealistic textured 64x64x3 RGB frame with shadows, rotation, flicker & textured occluder."""
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    img = background.copy()

    # Pass 1: Soft directional cast drop shadows on the background surface
    for i in range(len(state.pos)):
        cx, cy = float(state.pos[i, 0]) + 2.2, float(state.pos[i, 1]) + 2.4
        r = float(state.radius[i]) * 1.08
        d_sh = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        sh_alpha = np.clip((r - d_sh) / max(r * 0.65, 1.0), 0.0, 1.0) * 0.42
        img *= (1.0 - sh_alpha[..., None])

    # Pass 2: Anti-aliased 3D-shaded rotating textured objects
    for i in range(len(state.pos)):
        cx, cy = float(state.pos[i, 0]), float(state.pos[i, 1])
        r = float(state.radius[i])
        lx = xx - cx
        ly = yy - cy
        dist = np.sqrt(lx**2 + ly**2)
        alpha = np.clip(r + 0.55 - dist, 0.0, 1.0)[..., None]
        ang = float(angles[i]) if angles is not None else 0.0
        tex = "brass_star" if state.is_static[i] else textures[i % len(textures)]
        obj_rgb = _sample_object_texture(tex, lx, ly, r, ang, state.color[i])
        img = img * (1.0 - alpha) + obj_rgb * alpha

    # Global camera illumination flicker + realistic sensor noise
    img = img * float(light_gain)
    if noise_std > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        img = img + rng.normal(0.0, noise_std, img.shape).astype(np.float32)

    # Textured unknown-color natural occluder beam (wood plank / brick pillar)
    if occluder_x is not None:
        img = _render_textured_occluder(img, occluder_x, style=occluder_style, seed=occluder_seed)
        if noise_std > 0.0:
            img = img + rng.normal(0.0, noise_std * 0.5, img.shape).astype(np.float32)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def simulate_textured_multi_video(
    init_state: BodyState,
    weights: dict[str, float],
    bg_style: str = "wood_table",
    n_frames: int = 38,
    occluder_x: Optional[tuple[int, int]] = None,
    occluder_style: str = "wood_plank",
    light_flicker: float = 0.12,
    noise_std: float = 0.022,
    switch_frame: Optional[int] = None,
    switch_weights: Optional[dict[str, float]] = None,
    seed: int = 0,
) -> tuple[list[BodyState], list[np.ndarray], list[str]]:
    """Simulate continuous multi-physics and render realistic textured, flickering, shadowed RGB video."""
    rng = np.random.default_rng(seed)
    bg = make_natural_background(bg_style, seed=seed + 17)
    dyn_tex_pool = ["soccer", "beach", "marble", "striped", "checkered"]
    textures = [
        "brass_star" if init_state.is_static[i] else dyn_tex_pool[i % len(dyn_tex_pool)]
        for i in range(len(init_state.pos))
    ]
    angles = rng.uniform(0.0, 2.0 * np.pi, size=len(init_state.pos)).astype(np.float32)

    states = [init_state.copy()]
    frames = [
        render_textured_frame(
            init_state, bg, textures, angles=angles,
            occluder_x=occluder_x, occluder_style=occluder_style, occluder_seed=seed,
            light_gain=1.0, noise_std=noise_std, rng=rng,
        )
    ]
    cur = init_state.copy()
    for t in range(1, n_frames):
        w = switch_weights if (switch_frame is not None and switch_weights is not None and t >= switch_frame) else weights
        cur = step_multi_physics(cur, w)
        # Realistic physical rolling spin proportional to motion speed!
        angles = angles + np.where(cur.is_static, 0.0, 0.12 * cur.vel[:, 0] + 0.05 * cur.vel[:, 1]).astype(np.float32)
        # Smooth sinusoidal + jitter illumination flicker (+-12%)
        gain = 1.0 + light_flicker * (0.7 * np.sin(0.28 * t + seed) + 0.3 * float(rng.uniform(-1.0, 1.0)))
        states.append(cur.copy())
        frames.append(
            render_textured_frame(
                cur, bg, textures, angles=angles,
                occluder_x=occluder_x, occluder_style=occluder_style, occluder_seed=seed,
                light_gain=gain, noise_std=noise_std, rng=rng,
            )
        )
    return states, frames, textures
