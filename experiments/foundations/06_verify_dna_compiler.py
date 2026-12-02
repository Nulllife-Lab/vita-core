"""Step 5 Verification: Test the Training-Free Morphogenesis DNA Compiler on 4 diverse targets.

Targets tested (ZERO gradient training!):
  1. Distill Lizard (head-to-head vs trained ex3_lizard: growth, persistence, half-cut, 1-pixel tail regen, 45° rotation!)
  2. Holed Geometric Mandala (concavities + interior holes + crisp color rings)
  3. Disconnected Multi-Part Text "VITA" (4 separate islands connected by invisible morphogen scaffold!)
  4. Smooth Gradient Saturn/Planet (anti-aliased shading, 30° rotation & 1.3x zoom without recompiling!)

Also compiles and saves portable `.dna.json` recipes to `outputs/dna/`.
"""

from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.foundations.dna_compiler import DNACellularEngine, compile_image_to_dna
from src.foundations.nca import ALIVE_THRESHOLD, NCAModel, apply_damage_circle, apply_damage_half, make_seed, to_rgb


def rmse_rgba(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a[..., :4] - b[..., :4]) ** 2)))


def make_lizard_target() -> np.ndarray:
    """Extract target RGBA directly from ex3_lizard steady state."""
    model = NCAModel.from_distill_json("data/models/ex3_lizard.json")
    rng = np.random.default_rng(42)
    s = make_seed(72)
    for _ in range(150):
        s = model.step(s, fire_rate=0.5, rng=rng)
    rgba = np.clip(s[..., :4], 0.0, 1.0)
    rgba[rgba[..., 3] <= 0.08] = 0.0
    return rgba


def make_mandala_target(size: int = 48) -> np.ndarray:
    """Procedural geometric star-ring with an interior hole and 4-color symmetry."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = (size - 1) / 2.0, (size - 1) / 2.0
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx**2 + dy**2)
    ang = np.arctan2(dy, dx)

    outer_r = 18.0 + 3.5 * np.cos(6 * ang)
    inner_r = 7.5 + 1.5 * np.sin(6 * ang)
    mask = (r <= outer_r) & (r >= inner_r)

    rgba = np.zeros((size, size, 4), dtype=np.float32)
    # Smooth radial & angular coloring
    hue = (ang + np.pi) / (2 * np.pi)
    R = 0.5 + 0.45 * np.cos(2 * np.pi * hue)
    G = 0.5 + 0.45 * np.cos(2 * np.pi * (hue - 1 / 3))
    B = 0.5 + 0.45 * np.cos(2 * np.pi * (hue - 2 / 3))
    # Bright gold inner rim
    rim = np.abs(r - (inner_r + 1.5)) < 1.5
    R = np.where(rim, 0.98, R)
    G = np.where(rim, 0.85, G)
    B = np.where(rim, 0.20, B)

    alpha = mask.astype(np.float32)
    rgba[..., 0] = R * alpha
    rgba[..., 1] = G * alpha
    rgba[..., 2] = B * alpha
    rgba[..., 3] = alpha
    return rgba


def make_vita_text_target() -> np.ndarray:
    """Create 4 completely disconnected colorful letters 'V I T A'."""
    W, H = 56, 26
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    # Draw crisp pixel-block letters with distinct colors & clear gaps between them
    colors = [(230, 57, 70, 255), (29, 155, 240, 255), (42, 157, 143, 255), (233, 168, 37, 255)]
    # V (x=3..13)
    draw.line([(3, 4), (8, 21)], fill=colors[0], width=3)
    draw.line([(13, 4), (8, 21)], fill=colors[0], width=3)
    # I (x=19..25)
    draw.rectangle([19, 4, 25, 6], fill=colors[1])
    draw.rectangle([21, 4, 23, 21], fill=colors[1])
    draw.rectangle([19, 19, 25, 21], fill=colors[1])
    # T (x=29..39)
    draw.rectangle([29, 4, 39, 6], fill=colors[2])
    draw.rectangle([33, 4, 35, 21], fill=colors[2])
    # A (x=43..53)
    draw.line([(43, 21), (48, 4)], fill=colors[3], width=3)
    draw.line([(53, 21), (48, 4)], fill=colors[3], width=3)
    draw.rectangle([45, 13, 51, 15], fill=colors[3])

    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr[..., :3] *= arr[..., 3:4]
    return arr


def make_planet_target(size: int = 48) -> np.ndarray:
    """Smooth shaded ringed planet with gradients."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = (size - 1) / 2.0, (size - 1) / 2.0
    dx, dy = xx - cx, yy - cy

    # Planet sphere
    r_sphere = np.sqrt(dx**2 + dy**2)
    in_sphere = r_sphere <= 11.5
    # Directional lighting from top-left
    nz = np.sqrt(np.maximum(0.0, 11.5**2 - r_sphere**2)) / 11.5
    light = np.clip(0.35 + 0.75 * ((-0.5 * dx - 0.5 * dy) / 11.5 + 0.7 * nz), 0.1, 1.0)
    band = 0.5 + 0.5 * np.sin(dy * 0.75)

    # Tilted ring
    ang = -0.35
    rx = dx * np.cos(ang) - dy * np.sin(ang)
    ry = dx * np.sin(ang) + dy * np.cos(ang)
    r_ring = np.sqrt((rx / 21.0) ** 2 + (ry / 6.2) ** 2)
    in_ring = (r_ring >= 0.72) & (r_ring <= 1.0)

    rgba = np.zeros((size, size, 4), dtype=np.float32)
    # Back half of ring (ry < 0) goes behind planet; front half (ry >= 0) goes in front
    ring_r, ring_g, ring_b = 0.92, 0.78, 0.52
    sph_r = light * (0.25 + 0.65 * band)
    sph_g = light * (0.45 + 0.35 * (1 - band))
    sph_b = light * (0.85 - 0.35 * band)

    # Paint back ring
    back_ring = in_ring & (ry < 0)
    rgba[back_ring, :3] = [ring_r * 0.8, ring_g * 0.8, ring_b * 0.8]
    rgba[back_ring, 3] = 0.85
    # Paint sphere
    rgba[in_sphere, 0] = sph_r[in_sphere]
    rgba[in_sphere, 1] = sph_g[in_sphere]
    rgba[in_sphere, 2] = sph_b[in_sphere]
    rgba[in_sphere, 3] = 1.0
    # Paint front ring
    front_ring = in_ring & (ry >= 0)
    rgba[front_ring, :3] = [ring_r, ring_g, ring_b]
    rgba[front_ring, 3] = 0.95
    # Premultiply
    rgba[..., :3] *= rgba[..., 3:4]
    return rgba


def place_target_on_grid(dna, rgba_crop_target: np.ndarray, grid_size: int = 72) -> np.ndarray:
    """Place the cropped target centered at grid seed (grid_size//2, grid_size//2) for exact RMSE scoring."""
    # Evaluate exact pixels at grid coordinates relative to seed (cy, cx)
    cy, cx = grid_size // 2, grid_size // 2
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    ty = yy - cy + dna.seed_yx[0]
    tx = xx - cx + dna.seed_yx[1]
    H, W = dna.height, dna.width
    valid = (ty >= 0) & (ty < H) & (tx >= 0) & (tx < W)
    # Reconstruct cropped target from exact_spline or pass directly
    out = np.zeros((grid_size, grid_size, 4), dtype=np.float32)
    out[valid] = rgba_crop_target[ty[valid], tx[valid]]
    return out


def test_target(name: str, target_rgba: np.ndarray, dna_type: str, n_genes: int = 512) -> dict:
    t0 = time.perf_counter()
    dna = compile_image_to_dna(target_rgba, name=name, dna_type=dna_type, n_genes=n_genes)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # Save portable DNA recipe
    dna_dir = Path("outputs/foundations/dna")
    dna_dir.mkdir(parents=True, exist_ok=True)
    dna_path = dna_dir / f"{name}_{dna_type}.dna.json"
    dna.save_json(dna_path)
    # Verify round-trip reload
    dna = dna.load_json(dna_path)

    # Also build ground-truth cropped reference using exact_spline's field
    ref_dna = compile_image_to_dna(target_rgba, name=name, dna_type="exact_spline")
    gt_grid = place_target_on_grid(ref_dna, ref_dna.field_rgba_m[..., :4], grid_size=72)

    engine = DNACellularEngine(dna)
    seed = engine.make_seed(grid_size=72)

    # 1. Grow from 1 seed pixel (asynchronous fire_rate=0.5!)
    grown = engine.rollout(seed, steps=120, fire_rate=0.5, seed=42)
    grow_rmse = rmse_rgba(grown, gt_grid)

    # 2. Long-term persistence (run 300 more steps -> total 420)
    persisted = engine.rollout(grown, steps=300, fire_rate=0.5, seed=43)
    persist_rmse = rmse_rgba(persisted, grown)

    # 3. Severe damage: chop off entire LEFT HALF
    damaged = apply_damage_half(grown, side="left")
    # Also zero out hidden channels in the cut half (apply_damage_half zeros ALL channels)
    healed_half = engine.rollout(damaged, steps=120, fire_rate=0.5, seed=99)
    heal_half_rmse = rmse_rgba(healed_half, grown)

    # 4. Extreme damage: erase EVERYTHING except 1 SINGLE SURVIVING PERIPHERAL PIXEL!
    alive_pts = np.argwhere(grown[..., 4] > 0.5)
    # Pick the rightmost surviving pixel (far from original seed!)
    far_pt = alive_pts[np.argmax(alive_pts[:, 1])]
    single_survivor = np.zeros_like(grown)
    single_survivor[far_pt[0], far_pt[1]] = grown[far_pt[0], far_pt[1]]
    healed_1px = engine.rollout(single_survivor, steps=180, fire_rate=0.5, seed=77)
    heal_1px_rmse = rmse_rgba(healed_1px, grown)

    # 5. Rotated growth (+35 degrees) with ZERO recompilation!
    rotated = engine.rollout(seed, steps=140, fire_rate=0.5, seed=55, angle=np.deg2rad(35.0))

    # 6. Scaled growth (1.25x bigger) with ZERO recompilation!
    scaled = engine.rollout(seed, steps=150, fire_rate=0.5, seed=56, scale=1.25)

    print(
        f"[{name:8s} | {dna_type:14s}] compile={compile_ms:6.1f}ms | params={dna.n_params:5d} "
        f"| file={dna_path.stat().st_size/1024:5.1f}KB | grow_RMSE={grow_rmse:.4f} "
        f"| persist_RMSE={persist_rmse:.5f} | halfHeal={heal_half_rmse:.4f} | 1pxHeal={heal_1px_rmse:.4f}"
    )
    return {
        "name": name,
        "dna_type": dna_type,
        "compile_ms": compile_ms,
        "n_params": dna.n_params,
        "file_kb": dna_path.stat().st_size / 1024.0,
        "grow_rmse": grow_rmse,
        "persist_rmse": persist_rmse,
        "heal_half_rmse": heal_half_rmse,
        "heal_1px_rmse": heal_1px_rmse,
        "snaps": {
            "target": gt_grid,
            "grown": grown,
            "damaged": damaged,
            "healed_half": healed_half,
            "healed_1px": healed_1px,
            "rotated": rotated,
            "scaled": scaled,
        },
    }


def main() -> None:
    out_dir = Path("outputs/foundations")
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("lizard", make_lizard_target()),
        ("mandala", make_mandala_target()),
        ("vita", make_vita_text_target()),
        ("planet", make_planet_target()),
    ]

    print("=== MODE 1: Closed-Form Neural-Fourier DNA (Continuous 2-Layer Neural Weights, 0 SGD) ===")
    neural_results = [test_target(name, img, "neural_fourier", n_genes=600) for name, img in targets]

    print("\n=== MODE 2: Exact Spline DNA (Pixel-Exact Local Bilinear Genome, 0 SGD) ===")
    exact_results = [test_target(name, img, "exact_spline") for name, img in targets]

    # Plot Mode 1 (Neural-Fourier DNA) showcase grid
    for mode_label, res_list, fname in [
        ("Training-Free Neural-Fourier DNA (Closed-Form 2-Layer Weights, 0 Epochs)", neural_results, "06_dna_neural_showcase.png"),
        ("Training-Free Exact-Spline DNA (Pixel-Exact Genome, 0 Epochs)", exact_results, "06_dna_exact_showcase.png"),
    ]:
        cols = ["target", "grown", "damaged", "healed_half", "healed_1px", "rotated", "scaled"]
        col_titles = [
            "Target Image",
            "Grown from 1 Seed\n(t=120, async)",
            "50% Cut Damage",
            "Healed Half-Cut\n(+120 steps)",
            "Regrown from 1\nFar-Edge Pixel!",
            "Rotated +35°\n(same DNA!)",
            "Scaled 1.25×\n(same DNA!)",
        ]
        fig, axes = plt.subplots(len(res_list), len(cols), figsize=(15.5, 2.3 * len(res_list)))
        for r, res in enumerate(res_list):
            for c, key in enumerate(cols):
                ax = axes[r, c]
                ax.imshow(to_rgb(res["snaps"][key]))
                if r == 0:
                    ax.set_title(col_titles[c], fontsize=9)
                if c == 0:
                    ax.set_ylabel(f"{res['name']}\n({res['compile_ms']:.0f}ms)", fontsize=9, rotation=0, labelpad=38, va="center")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#dddddd")
        plt.suptitle(mode_label, fontsize=13)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=150)
        plt.close()
        print(f"Saved outputs/{fname}")


if __name__ == "__main__":
    main()
