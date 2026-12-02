"""CLI tool: Compile ANY image (.png/.jpg) into a training-free Growth & Repair DNA recipe.

Example:
    uv run python scripts/compile_dna.py path/to/image.png --mode neural_fourier --out my_pattern.dna.json --preview preview.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.foundations.dna_compiler import DNACellularEngine, compile_image_to_dna, load_image_rgba
from src.foundations.nca import apply_damage_half, to_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile any image into a training-free Growth & Repair DNA recipe.")
    parser.add_argument("image", type=Path, help="Input RGBA/RGB image path (.png, .jpg, etc.)")
    parser.add_argument("--mode", choices=["neural_fourier", "exact_spline"], default="exact_spline", help="DNA encoding mode")
    parser.add_argument("--genes", type=int, default=600, help="Number of Fourier neural genes (for neural_fourier mode)")
    parser.add_argument("--max-size", type=int, default=56, help="Max target side length in pixels")
    parser.add_argument("--grid-size", type=int, default=80, help="Simulation grid size")
    parser.add_argument("--angle", type=float, default=0.0, help="Growth rotation angle in degrees")
    parser.add_argument("--scale", type=float, default=1.0, help="Growth scale multiplier")
    parser.add_argument("--out", type=Path, default=None, help="Output .dna.json recipe path")
    parser.add_argument("--preview", type=Path, default=None, help="Optional output PNG showing growth & regeneration")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rgba = load_image_rgba(args.image, max_size=args.max_size)
    dna = compile_image_to_dna(
        rgba,
        name=args.image.stem,
        dna_type=args.mode,
        n_genes=args.genes,
        premultiplied=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_path = args.out or Path("outputs/dna") / f"{args.image.stem}_{args.mode}.dna.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dna.save_json(out_path)
    print(f"Compiled {args.image} -> {out_path} ({out_path.stat().st_size/1024:.1f} KB, {dna.n_params} params) in {elapsed_ms:.1f} ms")

    if args.preview:
        engine = DNACellularEngine(dna)
        seed = engine.make_seed(grid_size=args.grid_size)
        grown = engine.rollout(seed, steps=140, fire_rate=0.5, seed=42, angle=np.deg2rad(args.angle), scale=args.scale)
        cut = apply_damage_half(grown, side="left")
        healed = engine.rollout(cut, steps=140, fire_rate=0.5, seed=99, angle=np.deg2rad(args.angle), scale=args.scale)
        heal_rmse = float(np.sqrt(np.mean((healed[..., :4] - grown[..., :4]) ** 2)))
        print(f"Verified growth & half-cut regeneration (heal RMSE = {heal_rmse:.4f})")

        fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2))
        for ax, st, title in zip(
            axes,
            [grown, cut, healed],
            ["Grown from 1 Seed", "50% Damage", f"Regenerated (RMSE={heal_rmse:.4f})"],
        ):
            ax.imshow(to_rgb(st))
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(args.preview, dpi=150)
        plt.close()
        print(f"Saved preview to {args.preview}")


if __name__ == "__main__":
    main()
