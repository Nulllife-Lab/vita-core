"""Stage 5B: High-Resolution 224x224x3 Open-World Organic Creature Video Renderer.

Full-circle connection to Stage 1: grows REAL non-circular, asymmetric, multi-color organic
creatures straight from our cached Distill Growing NCA models (`lizard`, `butterfly`, `ladybug`,
`fish`, `smiley`, `pretzel`) and renders them at 224x224x3 over cluttered high-resolution natural
backgrounds with:
  - Static visual distractor clutter (pebbles, stains, geometric patterns)
  - Soft directional cast drop shadows
  - Continuous rotation & +-12% illumination flicker + camera sensor noise
  - High-resolution unknown textured occluders (`wood_plank`, `brick_pillar`)

These asymmetric multi-color creatures are 100% OUT-OF-DISTRIBUTION for both Stage 3's color
tracker and Stage 4A's circular-ball CNN, creating a true zero-shot open-world benchmark for
Meta `DINOv2-Small` + ImageNet `ResNet18` FPN!
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from src.world_model.continuous_world import BodyState, WORLD_SIZE, step_multi_physics
from src.foundations.nca import NCAModel, make_seed


OPEN_IMG_SIZE = 224
OPEN_BG_STYLES = ("wood_desk", "forest_moss", "ceramic_mosaic", "sunlit_granite")
CREATURE_MODELS = ("lizard", "butterfly", "ladybug", "fish", "smiley", "pretzel")

_SPRITE_CACHE: dict[str, np.ndarray] = {}


def load_distill_creature_sprites(models_dir: Path = Path("data/models")) -> dict[str, np.ndarray]:
    """Grow & cache clean tightly-cropped RGBA sprites (H, W, 4) from Stage 1 Distill NCA JSON models."""
    if _SPRITE_CACHE:
        return _SPRITE_CACHE

    for cname in CREATURE_MODELS:
        path = models_dir / f"ex3_{cname}.json"
        if not path.exists():
            # Fallback to ex2/ex1 if needed
            cands = list(models_dir.glob(f"*_{cname}.json"))
            path = cands[0]
        model = NCAModel.from_distill_json(path, name=cname)
        state = make_seed(size=48)
        rng = np.random.default_rng(0)
        for _ in range(72):
            state = model.step(state, fire_rate=0.5, rng=rng)
        alpha = np.clip(state[..., 3:4], 0.0, 1.0)
        rgb = np.clip(state[..., :3] / np.maximum(alpha, 1e-3), 0.0, 1.0)
        rgba = np.concatenate([rgb, alpha], axis=-1).astype(np.float32)
        # Tight bounding box around alive creature pixels
        mask = rgba[..., 3] > 0.12
        ys, xs = np.where(mask)
        if len(ys) > 0:
            y0, y1 = max(0, int(ys.min()) - 1), min(48, int(ys.max()) + 2)
            x0, x1 = max(0, int(xs.min()) - 1), min(48, int(xs.max()) + 2)
            crop = rgba[y0:y1, x0:x1]
        else:
            crop = rgba
        # Pad to square for clean rotation
        h, w = crop.shape[:2]
        sz = max(h, w)
        sq = np.zeros((sz, sz, 4), dtype=np.float32)
        sy, sx = (sz - h) // 2, (sz - w) // 2
        sq[sy : sy + h, sx : sx + w] = crop
        _SPRITE_CACHE[cname] = sq
    return _SPRITE_CACHE


def _smooth_noise(h: int, w: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    n = rng.standard_normal((h, w)).astype(np.float32)
    f = gaussian_filter(n, sigma=sigma, mode="wrap")
    return ((f - f.min()) / max(float(f.max() - f.min()), 1e-5)).astype(np.float32)


def make_open_world_background(style: str, seed: int = 0) -> np.ndarray:
    """Generate a cluttered 224x224x3 high-res natural background with static distractor pebbles/marks."""
    rng = np.random.default_rng(seed)
    H = W = OPEN_IMG_SIZE
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    n_lo = _smooth_noise(H, W, 18.0, rng)
    n_mid = _smooth_noise(H, W, 6.0, rng)
    n_hi = _smooth_noise(H, W, 1.8, rng)

    if style == "wood_desk":
        grain = 0.5 + 0.5 * np.sin((yy * 0.24 + 12.0 * n_lo + 4.0 * n_mid) * 1.4)
        seam = ((yy.astype(np.int32) % 48) < 2).astype(np.float32)
        base = np.stack(
            [
                0.44 + 0.20 * grain + 0.08 * n_hi - 0.16 * seam,
                0.30 + 0.15 * grain + 0.06 * n_hi - 0.12 * seam,
                0.17 + 0.09 * grain + 0.04 * n_hi - 0.08 * seam,
            ],
            axis=-1,
        )
    elif style == "forest_moss":
        patch = 0.50 * n_lo + 0.35 * n_mid + 0.15 * n_hi
        blades = 0.5 + 0.5 * np.sin(xx * 0.55 + yy * 0.22 + 9.0 * n_mid)
        base = np.stack(
            [
                0.18 + 0.22 * patch + 0.06 * blades,
                0.30 + 0.28 * patch + 0.08 * blades,
                0.13 + 0.14 * patch + 0.04 * n_hi,
            ],
            axis=-1,
        )
    elif style == "ceramic_mosaic":
        tx, ty = (xx.astype(np.int32) // 32), (yy.astype(np.int32) // 32)
        chk = ((tx + ty) % 2).astype(np.float32)
        grout = (((xx.astype(np.int32) % 32) < 2) | ((yy.astype(np.int32) % 32) < 2)).astype(np.float32)
        c1 = np.array([0.58, 0.45, 0.34], dtype=np.float32)
        c2 = np.array([0.33, 0.40, 0.48], dtype=np.float32)
        base = chk[..., None] * c1 + (1.0 - chk[..., None]) * c2
        base += (n_mid[..., None] - 0.5) * 0.14 + (n_hi[..., None] - 0.5) * 0.08
        base = base * (1.0 - 0.45 * grout[..., None]) + 0.14 * grout[..., None]
    else:  # sunlit_granite
        sun = np.clip(0.86 + 0.25 * np.sin((xx + yy) / 72.0), 0.68, 1.16)[..., None]
        g = 0.27 + 0.22 * n_lo + 0.15 * n_mid + 0.13 * n_hi
        base = np.stack([g * 1.04, g * 1.01, g * 0.97], axis=-1) * sun

    # Add 10 subtle static background distractor pebbles/stains (clutter that trips simple detectors!)
    for _ in range(10):
        px = float(rng.uniform(12, W - 12))
        py = float(rng.uniform(12, H - 12))
        pr = float(rng.uniform(4.0, 9.0))
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        a = np.clip((pr - d) / 2.5, 0.0, 1.0)[..., None] * 0.45
        pcol = rng.uniform(0.18, 0.65, size=(1, 1, 3)).astype(np.float32)
        base = base * (1.0 - a) + pcol * a

    dx = (xx - W * 0.44) / W
    dy = (yy - H * 0.40) / H
    vign = np.clip(1.06 - 0.36 * (dx**2 + dy**2), 0.70, 1.10)[..., None]
    return np.clip(base * vign, 0.04, 0.94).astype(np.float32)


def _overlay_open_occluder(img: np.ndarray, occluder_x_world: tuple[int, int], style: str, seed: int = 0) -> np.ndarray:
    """Overlay an unknown 224x224 textured natural occluder (`wood_plank` or `brick_pillar`)."""
    out = img.copy()
    scale = OPEN_IMG_SIZE / WORLD_SIZE
    x0 = max(0, int(round(occluder_x_world[0] * scale)))
    x1 = min(OPEN_IMG_SIZE, int(round(occluder_x_world[1] * scale)))
    if x1 <= x0:
        return out
    rng = np.random.default_rng(seed + 555)
    H = OPEN_IMG_SIZE
    w = x1 - x0
    yy, xx = np.mgrid[0:H, x0:x1].astype(np.float32)
    n_lo = _smooth_noise(H, max(w, 4), 8.0, rng)[:, :w]
    n_hi = _smooth_noise(H, max(w, 4), 2.0, rng)[:, :w]

    if style == "wood_plank":
        grain = 0.5 + 0.5 * np.sin((xx * 0.42 + 10.0 * n_lo) * 1.5)
        plank = np.stack(
            [
                0.38 + 0.18 * grain + 0.06 * n_hi,
                0.24 + 0.12 * grain + 0.04 * n_hi,
                0.13 + 0.07 * grain + 0.03 * n_hi,
            ],
            axis=-1,
        )
        plank[:, :3] *= 0.55
        plank[:, -3:] *= 0.55
        out[:, x0:x1] = np.clip(plank, 0.0, 1.0)
    else:  # brick_pillar
        row = yy.astype(np.int32) // 24
        off = (row % 2) * 16
        mortar = (((yy.astype(np.int32) % 24) < 3) | (((xx.astype(np.int32) + off) % 32) < 3)).astype(np.float32)[..., None]
        brick = np.stack(
            [
                0.56 + 0.16 * n_lo + 0.08 * n_hi,
                0.22 + 0.08 * n_lo + 0.05 * n_hi,
                0.16 + 0.06 * n_lo + 0.04 * n_hi,
            ],
            axis=-1,
        )
        out[:, x0:x1] = np.clip(brick * (1.0 - mortar) + np.array([0.65, 0.63, 0.58], dtype=np.float32) * mortar, 0.0, 1.0)

    sh_end = min(OPEN_IMG_SIZE, x1 + 12)
    if sh_end > x1:
        fade = np.linspace(0.60, 0.96, sh_end - x1, dtype=np.float32)[None, :, None]
        out[:, x1:sh_end] *= fade
    return out


def render_open_world_frame(
    state: BodyState,
    background: np.ndarray,
    creature_names: list[str],
    sprites: dict[str, np.ndarray],
    angles_deg: Optional[np.ndarray] = None,
    occluder_x: Optional[tuple[int, int]] = None,
    occluder_style: str = "wood_plank",
    occluder_seed: int = 0,
    light_gain: float = 1.0,
    noise_std: float = 0.020,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a 224x224x3 open-world frame with rotated real Distill organic creatures & shadows."""
    scale = OPEN_IMG_SIZE / WORLD_SIZE  # 3.5 px per world unit
    img = background.copy()
    H = W = OPEN_IMG_SIZE

    for i in range(len(state.pos)):
        cx = float(state.pos[i, 0]) * scale
        cy = float(state.pos[i, 1]) * scale
        r_px = float(state.radius[i]) * scale * 1.32  # creature sprite half-size in 224x224
        sz = max(16, int(round(2.0 * r_px)))
        cname = "pretzel" if state.is_static[i] else creature_names[i % len(creature_names)]
        sp = sprites[cname]
        pil_sp = Image.fromarray((sp * 255.0).astype(np.uint8), mode="RGBA")
        ang = float(angles_deg[i]) if angles_deg is not None else 0.0
        if abs(ang) > 0.5:
            pil_sp = pil_sp.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False)
        pil_sp = pil_sp.resize((sz, sz), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(pil_sp, dtype=np.float32) / 255.0
        rgb_s, a_s = arr[..., :3], arr[..., 3:4]

        # Composite soft drop shadow shifted (+6, +7) px
        for is_shadow, dx, dy in ((True, 6, 7), (False, 0, 0)):
            ix0 = int(round(cx - sz / 2.0)) + dx
            iy0 = int(round(cy - sz / 2.0)) + dy
            ix1, iy1 = ix0 + sz, iy0 + sz
            vx0, vy0 = max(0, ix0), max(0, iy0)
            vx1, vy1 = min(W, ix1), min(H, iy1)
            if vx1 <= vx0 or vy1 <= vy0:
                continue
            sx0, sy0 = vx0 - ix0, vy0 - iy0
            sx1, sy1 = sx0 + (vx1 - vx0), sy0 + (vy1 - vy0)
            al = a_s[sy0:sy1, sx0:sx1]
            if is_shadow:
                img[vy0:vy1, vx0:vx1] *= (1.0 - 0.36 * al)
            else:
                img[vy0:vy1, vx0:vx1] = img[vy0:vy1, vx0:vx1] * (1.0 - al) + rgb_s[sy0:sy1, sx0:sx1] * al

    img = img * float(light_gain)
    if noise_std > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        img = img + rng.normal(0.0, noise_std, img.shape).astype(np.float32)

    if occluder_x is not None:
        img = _overlay_open_occluder(img, occluder_x, style=occluder_style, seed=occluder_seed)
        if noise_std > 0.0:
            img = img + rng.normal(0.0, noise_std * 0.4, img.shape).astype(np.float32)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def simulate_open_world_video(
    init_state: BodyState,
    weights: dict[str, float],
    bg_style: str = "wood_desk",
    n_frames: int = 32,
    occluder_x: Optional[tuple[int, int]] = None,
    occluder_style: str = "wood_plank",
    light_flicker: float = 0.12,
    noise_std: float = 0.020,
    seed: int = 0,
    sprites: Optional[dict[str, np.ndarray]] = None,
) -> tuple[list[BodyState], list[np.ndarray], list[str]]:
    """Simulate continuous multi-physics & render 224x224x3 open-world organic creature RGB video."""
    if sprites is None:
        sprites = load_distill_creature_sprites()
    rng = np.random.default_rng(seed)
    bg = make_open_world_background(bg_style, seed=seed + 31)
    dyn_pool = ["lizard", "butterfly", "ladybug", "fish", "smiley"]
    cnames = ["pretzel" if init_state.is_static[i] else dyn_pool[i % len(dyn_pool)] for i in range(len(init_state.pos))]
    angles = rng.uniform(-25.0, 25.0, size=len(init_state.pos)).astype(np.float32)

    states = [init_state.copy()]
    frames = [
        render_open_world_frame(
            init_state, bg, cnames, sprites, angles_deg=angles,
            occluder_x=occluder_x, occluder_style=occluder_style, occluder_seed=seed,
            light_gain=1.0, noise_std=noise_std, rng=rng,
        )
    ]
    cur = init_state.copy()
    for t in range(1, n_frames):
        cur = step_multi_physics(cur, weights)
        # Gentle organic yaw/rotation as creatures move!
        angles = angles + np.where(cur.is_static, 0.0, 3.2 * cur.vel[:, 0] + 1.4 * cur.vel[:, 1]).astype(np.float32)
        gain = 1.0 + light_flicker * (0.7 * np.sin(0.30 * t + seed) + 0.3 * float(rng.uniform(-1.0, 1.0)))
        states.append(cur.copy())
        frames.append(
            render_open_world_frame(
                cur, bg, cnames, sprites, angles_deg=angles,
                occluder_x=occluder_x, occluder_style=occluder_style, occluder_seed=seed,
                light_gain=gain, noise_std=noise_std, rng=rng,
            )
        )
    return states, frames, cnames
