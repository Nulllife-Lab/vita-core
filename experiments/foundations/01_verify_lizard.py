"""Step 1 verification: simulate ex3_lizard growth and regeneration."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.foundations.nca import NCAModel, apply_damage_half, make_seed, to_rgb


def main() -> None:
    out_dir = Path("outputs/foundations")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = NCAModel.from_distill_json("data/models/ex3_lizard.json")
    rng = np.random.default_rng(42)

    state = make_seed(size=72)
    growth_steps = [0, 10, 25, 50, 100, 150]
    growth_snaps = {}
    for t in range(151):
        if t in growth_steps:
            growth_snaps[t] = state.copy()
        if t < 150:
            state = model.step(state, fire_rate=0.5, rng=rng)

    # Damage: cut off left half of the lizard and watch regeneration
    damaged = apply_damage_half(state, side="left")
    regen_steps = [0, 10, 25, 50, 100, 150]
    regen_snaps = {}
    s = damaged.copy()
    for t in range(151):
        if t in regen_steps:
            regen_snaps[t] = s.copy()
        if t < 150:
            s = model.step(s, fire_rate=0.5, rng=rng)

    # Compute regeneration fidelity (RMSE on RGBA vs pre-damage steady state)
    rgba_diff = np.sqrt(np.mean((s[..., :4] - state[..., :4]) ** 2))
    full_diff = np.sqrt(np.mean((s - state) ** 2))
    alive_count = int((state[..., 3] > 0.1).sum())
    print(f"Steady state alive pixels: {alive_count}")
    print(f"State value range at t=150: min={state.min():.3f}, max={state.max():.3f}")
    print(f"Regeneration RMSE vs pre-damage: RGBA={rgba_diff:.4f}, all16={full_diff:.4f}")

    fig, axes = plt.subplots(2, len(growth_steps), figsize=(14, 5))
    for i, t in enumerate(growth_steps):
        axes[0, i].imshow(to_rgb(growth_snaps[t]))
        axes[0, i].set_title(f"Grow t={t}")
        axes[0, i].axis("off")

        axes[1, i].imshow(to_rgb(regen_snaps[t]))
        axes[1, i].set_title(f"Heal +{t}")
        axes[1, i].axis("off")

    plt.suptitle("ex3_lizard: Growth from 1 Seed & Left-Half Regeneration", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "01_lizard_verify.png", dpi=150)
    plt.close()
    print(f"Saved {out_dir / '01_lizard_verify.png'}")


if __name__ == "__main__":
    main()
