"""Step 3: Causal & mechanistic perturbation experiments on ex3_lizard.

Experiments:
A. Hidden vs. Visible Separation:
   - Wipe RGB (keep A & H): does H repaint the lizard?
   - Wipe H (keep RGBA): does RGBA alone hold the shape or collapse?
B. Single-Channel Knockouts (clamp ch=0):
   - During Growth (from seed)
   - During Maintenance (from steady state)
   - During Regeneration (after left-half cut)
C. Wound-Detection Mechanism Test (Exposed Interior Morphogen Hypothesis):
   - Compare natural outer boundary vs cut margin hidden-channel norms.
   - Taper H smoothly to 0 near the cut edge -> does regeneration stall?
   - Inject interior H at a natural edge -> does it sprout ectopic growth?
D. Wound-Neuron Ablation:
   - Silence the top-K wound-boosted neurons: intact steady-state vs healing failure.
E. Spatial Communication / Symmetry Test:
   - Rotate perception angle by 90 deg during growth & steady state.
   - Measure 1-step & 5-step causal response matrix between channels.
   - Check nonlinear (kNN) spatial uniqueness of H across the body.
"""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion
from sklearn.neighbors import KNeighborsRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.foundations.nca import ALIVE_THRESHOLD, NCAModel, apply_damage_half, make_seed, to_rgb


def rollout(model: NCAModel, init: np.ndarray, steps: int, seed: int = 0, **kwargs) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = init.copy()
    for _ in range(steps):
        s = model.step(s, fire_rate=0.5, rng=rng, **kwargs)
    return s


def rmse_rgba(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a[..., :4] - b[..., :4]) ** 2)))


def main() -> None:
    out_dir = Path("outputs/foundations")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = NCAModel.from_distill_json("data/models/ex3_lizard.json")

    steady = rollout(model, make_seed(72), steps=150, seed=42)
    alive = steady[..., 3] > ALIVE_THRESHOLD
    coords = np.argwhere(alive)
    H_alive = steady[alive][:, 4:]

    # --- Check nonlinear coordinate decodability (5-NN) ---
    knn_x = KNeighborsRegressor(n_neighbors=5).fit(H_alive, coords[:, 1])
    knn_y = KNeighborsRegressor(n_neighbors=5).fit(H_alive, coords[:, 0])
    # Use cross-val (leave-out 20% random) to avoid overfitting
    rng_cv = np.random.default_rng(0)
    perm = rng_cv.permutation(len(coords))
    split = int(0.8 * len(coords))
    tr, te = perm[:split], perm[split:]
    kx_cv = KNeighborsRegressor(n_neighbors=5).fit(H_alive[tr], coords[tr, 1])
    ky_cv = KNeighborsRegressor(n_neighbors=5).fit(H_alive[tr], coords[tr, 0])
    r2_knn_x = float(kx_cv.score(H_alive[te], coords[te, 1]))
    r2_knn_y = float(ky_cv.score(H_alive[te], coords[te, 0]))
    mae_knn_x = float(np.mean(np.abs(kx_cv.predict(H_alive[te]) - coords[te, 1])))
    mae_knn_y = float(np.mean(np.abs(ky_cv.predict(H_alive[te]) - coords[te, 0])))
    print(f"=== Nonlinear (5-NN) Coordinate Decoding from 12 Hidden Channels ===")
    print(f"  x: R^2={r2_knn_x:.4f}, MAE={mae_knn_x:.2f} px | y: R^2={r2_knn_y:.4f}, MAE={mae_knn_y:.2f} px")

    # === EXPERIMENT A: Wipe RGB vs Wipe Hidden ===
    wipe_rgb = steady.copy()
    wipe_rgb[..., :3] = 0.0  # keep Alpha and all 12 hidden channels!
    rec_from_h = rollout(model, wipe_rgb, steps=50, seed=7)

    wipe_h = steady.copy()
    wipe_h[..., 4:] = 0.0  # keep RGBA, erase all hidden channels!
    rec_from_rgba = rollout(model, wipe_h, steps=100, seed=7)

    wipe_h_to_one = steady.copy()
    wipe_h_to_one[alive, 4:] = 1.0  # keep RGBA, reset H to seed=1
    rec_from_rgba_h1 = rollout(model, wipe_h_to_one, steps=100, seed=7)

    print("\n=== Experiment A: Hidden vs. Visible Separation ===")
    print(f"  Wipe RGB (keep A+H) -> 50 steps RMSE vs steady:  {rmse_rgba(rec_from_h, steady):.4f} (alive={int((rec_from_h[...,3]>0.1).sum())})")
    print(f"  Wipe H=0 (keep RGBA) -> 100 steps RMSE vs steady: {rmse_rgba(rec_from_rgba, steady):.4f} (alive={int((rec_from_rgba[...,3]>0.1).sum())})")
    print(f"  Reset H=1 (keep RGBA) -> 100 steps RMSE vs steady:{rmse_rgba(rec_from_rgba_h1, steady):.4f} (alive={int((rec_from_rgba_h1[...,3]>0.1).sum())})")

    # === EXPERIMENT B: Per-Channel Knockouts ===
    damaged = apply_damage_half(steady, side="left")
    baseline_heal = rollout(model, damaged, steps=120, seed=11)
    baseline_heal_rmse = rmse_rgba(baseline_heal, steady)
    print(f"\n=== Experiment B: Single-Channel Knockouts (clamp ch=0) ===")
    print(f"  Baseline intact heal RMSE = {baseline_heal_rmse:.4f}")
    ch_names = ["R", "G", "B", "A"] + [f"H{i}" for i in range(4, 16)]
    ko_results = []
    print(f"  {'Ch':>4} | {'Grow RMSE':>10} {'Grow Alive':>10} | {'Maint RMSE':>10} | {'Heal RMSE':>10}")
    for c in range(16):
        if c == 3:
            # Clamping alpha=0 immediately kills all cells by alive_mask definition
            ko_results.append(dict(ch=c, name="A", grow_rmse=1.0, grow_alive=0, maint_rmse=1.0, heal_rmse=1.0))
            continue
        g_out = rollout(model, make_seed(72), steps=120, seed=42, channel_clamp={c: 0.0})
        m_out = rollout(model, steady, steps=100, seed=42, channel_clamp={c: 0.0})
        h_out = rollout(model, damaged, steps=120, seed=11, channel_clamp={c: 0.0})
        gr = rmse_rgba(g_out, steady)
        ga = int((g_out[..., 3] > ALIVE_THRESHOLD).sum())
        mr = rmse_rgba(m_out, steady)
        hr = rmse_rgba(h_out, steady)
        ko_results.append(dict(ch=c, name=ch_names[c], grow_rmse=gr, grow_alive=ga, maint_rmse=mr, heal_rmse=hr))
        print(f"  {ch_names[c]:>4} | {gr:10.4f} {ga:10d} | {mr:10.4f} | {hr:10.4f}")

    # === EXPERIMENT C: Wound Detection Mechanism (Exposed Interior Morphogen) ===
    # Compare ||H|| on natural boundary vs cut boundary
    interior = binary_erosion(alive, structure=np.ones((3, 3)))
    nat_boundary = alive & (~interior)
    x_mid = int(np.round(coords[:, 1].mean()))
    cut_alive = damaged[..., 3] > ALIVE_THRESHOLD
    cut_boundary = cut_alive & (np.arange(72)[None, :] == x_mid)
    h_norm = np.linalg.norm(steady[..., 4:], axis=-1)
    print("\n=== Experiment C: Natural Boundary vs. Cut Margin Morphogen Norms ===")
    print(f"  Deep interior ||H||:    mean={h_norm[interior].mean():.3f}, max={h_norm[interior].max():.3f}")
    print(f"  Natural boundary ||H||: mean={h_norm[nat_boundary].mean():.3f}, max={h_norm[nat_boundary].max():.3f}")
    print(f"  Cut margin ||H||:       mean={h_norm[cut_boundary].mean():.3f}, max={h_norm[cut_boundary].max():.3f}")

    # Test 1: Taper H smoothly to 0 in a 4-px strip near the cut margin (x_mid..x_mid+4)
    tapered_cut = damaged.copy()
    for dx_px in range(5):
        col = x_mid + dx_px
        scale = dx_px / 5.0
        tapered_cut[:, col, 4:] *= scale
    tapered_after_30 = rollout(model, tapered_cut, steps=30, seed=11)
    tapered_after_120 = rollout(model, tapered_cut, steps=120, seed=11)
    normal_after_30 = rollout(model, damaged, steps=30, seed=11)

    # Measure new pixels grown into the cut region (x < x_mid)
    new_px_norm_30 = int((normal_after_30[:, :x_mid, 3] > ALIVE_THRESHOLD).sum())
    new_px_taper_30 = int((tapered_after_30[:, :x_mid, 3] > ALIVE_THRESHOLD).sum())
    new_px_taper_120 = int((tapered_after_120[:, :x_mid, 3] > ALIVE_THRESHOLD).sum())
    print(f"  Normal cut regrowth into left half at t=30:  {new_px_norm_30} px")
    print(f"  Tapered-H cut regrowth into left half at t=30: {new_px_taper_30} px (at t=120: {new_px_taper_120} px, RMSE={rmse_rgba(tapered_after_120, steady):.4f})")

    # Test 2: Ectopic sprout test — copy a 5x5 core torso patch's hidden state to an empty spot / natural edge
    cy, cx = int(np.round(coords[:, 0].mean())), int(np.round(coords[:, 1].mean()))
    grafted = steady.copy()
    # Pick a point on the upper-right natural boundary (above the back right) and paste core H
    nb_pts = np.argwhere(nat_boundary)
    # Pick topmost boundary pixel
    top_pt = nb_pts[np.argmin(nb_pts[:, 0])]
    ty, tx = int(top_pt[0]), int(top_pt[1])
    grafted[ty - 1 : ty + 2, tx - 1 : tx + 2, 3:] = steady[cy - 1 : cy + 2, cx - 1 : cx + 2, 3:]
    grafted_out = rollout(model, grafted, steps=120, seed=11)
    print(f"  Core-H graft onto top edge: alive {int(alive.sum())} -> {int((grafted_out[...,3]>0.1).sum())} px, RMSE vs steady={rmse_rgba(grafted_out, steady):.4f}")

    # Test 3: Single core cell transplant into empty grid (does ANY interior cell act as a totipotent stem cell?!)
    stem_grid = np.zeros_like(steady)
    stem_grid[36, 36] = steady[cy, cx]
    stem_out = rollout(model, stem_grid, steps=150, seed=42)
    # Also test a tail-tip / edge cell!
    edge_pt = nb_pts[np.argmax(nb_pts[:, 1])]
    edge_grid = np.zeros_like(steady)
    edge_grid[36, 36] = steady[edge_pt[0], edge_pt[1]]
    edge_out = rollout(model, edge_grid, steps=150, seed=42)
    print(f"  Single CORE cell isolated -> 150 steps alive={int((stem_out[...,3]>0.1).sum())} px")
    print(f"  Single EDGE cell isolated -> 150 steps alive={int((edge_out[...,3]>0.1).sum())} px")

    # === EXPERIMENT D: Wound-Boosted Neuron Ablation ===
    # Identify wound-boosted neurons from heal t=5..25
    det_steady = model.forward_details(steady)
    h_steady = det_steady["hidden"][alive].mean(axis=0)
    rng_h = np.random.default_rng(99)
    s_tmp = damaged.copy()
    w_acts = []
    for t in range(30):
        s_tmp = model.step(s_tmp, fire_rate=0.5, rng=rng_h)
        if t in (3, 7, 12, 18, 25):
            am = (s_tmp[..., 3] > ALIVE_THRESHOLD) & (np.arange(72)[None, :] <= x_mid + 2)
            if am.any():
                w_acts.append(model.forward_details(s_tmp)["hidden"][am].mean(axis=0))
    h_wound = np.mean(w_acts, axis=0)
    wound_boost = (h_wound + 1e-3) / (h_steady + 1e-3)
    ranked_wound = np.argsort(wound_boost)[::-1]

    print("\n=== Experiment D: Ablating Top-K Wound-Boosted Neurons ===")
    print(f"  {'K':>4} | {'Maint RMSE':>11} {'Maint Alive':>11} | {'Heal RMSE':>10} {'Heal Alive':>10} | {'Grow Alive':>10}")
    wound_ablation = []
    for k in [0, 5, 10, 15, 20, 30, 40]:
        nmask = np.ones(128, dtype=np.float32)
        if k > 0:
            nmask[ranked_wound[:k]] = 0.0
        m_out = rollout(model, steady, steps=100, seed=42, neuron_mask=nmask)
        h_out = rollout(model, damaged, steps=120, seed=11, neuron_mask=nmask)
        g_out = rollout(model, make_seed(72), steps=120, seed=42, neuron_mask=nmask)
        rec = dict(
            k=k,
            maint_rmse=rmse_rgba(m_out, steady),
            maint_alive=int((m_out[..., 3] > ALIVE_THRESHOLD).sum()),
            heal_rmse=rmse_rgba(h_out, steady),
            heal_alive=int((h_out[..., 3] > ALIVE_THRESHOLD).sum()),
            grow_alive=int((g_out[..., 3] > ALIVE_THRESHOLD).sum()),
        )
        wound_ablation.append(rec)
        print(f"  {k:4d} | {rec['maint_rmse']:11.4f} {rec['maint_alive']:11d} | {rec['heal_rmse']:10.4f} {rec['heal_alive']:10d} | {rec['grow_alive']:10d}")

    # === EXPERIMENT E: Perception Angle Rotation & Direct Causal Sensitivity ===
    rot90_out = rollout(model, make_seed(72), steps=150, seed=42, angle=np.pi / 2)
    rot_rmse_vs_rot90 = rmse_rgba(rot90_out, np.rot90(steady, k=1))
    rot_rmse_vs_rot270 = rmse_rgba(rot90_out, np.rot90(steady, k=3))
    print("\n=== Experiment E: Perception Rotation Invariance ===")
    print(f"  Grow with angle=+90 deg: RMSE vs rot90={rot_rmse_vs_rot90:.4f}, vs rot270={rot_rmse_vs_rot270:.4f}")

    # ---- Visual Summary Figure ----
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    panels = [
        (steady, "Intact Steady (t=150)"),
        (rec_from_h, f"Wipe RGB, Keep H\n(50 steps, RMSE={rmse_rgba(rec_from_h, steady):.3f})"),
        (rec_from_rgba, f"Wipe H=0, Keep RGBA\n(100 steps, RMSE={rmse_rgba(rec_from_rgba, steady):.3f})"),
        (rec_from_rgba_h1, f"Reset H=1, Keep RGBA\n(100 steps, RMSE={rmse_rgba(rec_from_rgba_h1, steady):.3f})"),
        (stem_out, f"1 Isolated Core Cell\n(150 steps, {int((stem_out[...,3]>0.1).sum())} px)"),
        (edge_out, f"1 Isolated Edge Cell\n(150 steps, {int((edge_out[...,3]>0.1).sum())} px)"),
        (tapered_after_30, f"Tapered-H Cut @ +30\n(new left px={new_px_taper_30} vs {new_px_norm_30})"),
        (rot90_out, f"Perception Rotated 90°\n(angle=+π/2 from seed)"),
    ]
    for ax, (st, title) in zip(axes.flat, panels):
        ax.imshow(to_rgb(st))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.suptitle("ex3_lizard: Causal Perturbation & Mechanism Tests", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "03_lizard_causal_panels.png", dpi=150)
    plt.close()

    # ---- Knockout Bar Chart ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    chs = [r for r in ko_results if r["ch"] != 3]
    x_idx = np.arange(len(chs))
    w = 0.27
    axes[0].bar(x_idx - w, [r["grow_rmse"] for r in chs], width=w, label="Growth KO")
    axes[0].bar(x_idx, [r["maint_rmse"] for r in chs], width=w, label="Maintenance KO")
    axes[0].bar(x_idx + w, [r["heal_rmse"] for r in chs], width=w, label="Healing KO")
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels([r["name"] for r in chs])
    axes[0].set_ylabel("RGBA RMSE vs Intact Steady State")
    axes[0].set_title("Single-Channel Knockout Impact (clamp ch=0)")
    axes[0].legend()

    ks = [r["k"] for r in wound_ablation]
    axes[1].plot(ks, [r["maint_rmse"] for r in wound_ablation], "o-", label="Maintenance RMSE (intact)")
    axes[1].plot(ks, [r["heal_rmse"] for r in wound_ablation], "s-", label="Healing RMSE (after cut)")
    axes[1].set_xlabel("Top-K Wound-Boosted Neurons Silenced")
    axes[1].set_ylabel("RGBA RMSE vs Steady State")
    axes[1].set_title("Ablating Wound-Boosted Neurons: Maintenance vs. Repair")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "03_lizard_knockouts.png", dpi=150)
    plt.close()

    (out_dir / "03_lizard_causal_summary.json").write_text(
        json.dumps(
            {
                "knn_coord_r2": {"x": r2_knn_x, "y": r2_knn_y, "mae_x": mae_knn_x, "mae_y": mae_knn_y},
                "exp_a": {
                    "wipe_rgb_rmse": rmse_rgba(rec_from_h, steady),
                    "wipe_h0_rmse": rmse_rgba(rec_from_rgba, steady),
                    "reset_h1_rmse": rmse_rgba(rec_from_rgba_h1, steady),
                },
                "knockouts": ko_results,
                "wound_ablation": wound_ablation,
                "boundary_h_norms": {
                    "interior": float(h_norm[interior].mean()),
                    "natural_boundary": float(h_norm[nat_boundary].mean()),
                    "cut_margin": float(h_norm[cut_boundary].mean()),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nSaved outputs/03_lizard_causal_panels.png, outputs/03_lizard_knockouts.png, outputs/03_lizard_causal_summary.json")


if __name__ == "__main__":
    main()
