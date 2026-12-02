"""Step 4: Systematic cross-model comparative analysis across all 31 Distill models.

Compares:
1. Across 3 training regimes (ex1=Growing, ex2=Persistent, ex3=Regenerating) on 10 identical targets:
   - Weight norms, Sobel vs. Identity energy split, singular-value effective rank.
   - Local Reaction Jacobian J_id self-damping & stability (max real eigenvalue, fraction <= 0).
   - Steady-state drift ||ds|| at t=150 and persistence from t=100 -> t=300.
   - Regeneration RMSE after left-half cut, and single core-cell totipotency.
   - Interior vs. natural-boundary ||H|| contrast (morphogen taper).
2. Across 10+ different target shapes within ex3 (Regenerating):
   - Hidden-state intrinsic dimensionality (PCA 90% dims).
   - Linear vs. nonlinear (5-NN) spatial coordinate decodability (x, y).
   - Hidden-vs-RGBA separation (wipe RGB recovery RMSE vs wipe H survival).
   - Universal existence of a growth-brake (cancer-on-KO) or growth-promoter channel!
   - Pairwise weight & Jacobian similarity across shapes vs across regimes.
"""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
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


def effective_rank(mat: np.ndarray) -> float:
    sv = np.linalg.svd(mat, compute_uv=False)
    p = (sv**2) / np.sum(sv**2)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def analyze_model(entry: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    model = NCAModel.from_distill_json(entry["file"], name=f"{entry['regime']}_{entry['shape']}")
    # Grow to t=100 (target window in paper is 64-96) and t=250 (long-term persistence)
    s100 = rollout(model, make_seed(72), steps=100, seed=42)
    s250 = rollout(model, s100, steps=150, seed=43)

    alive100 = s100[..., 3] > ALIVE_THRESHOLD
    alive_px_100 = int(alive100.sum())
    alive_px_250 = int((s250[..., 3] > ALIVE_THRESHOLD).sum())
    persist_rmse = rmse_rgba(s100, s250)

    # Half-cut regeneration starting from s100
    damaged = apply_damage_half(s100, side="left")
    healed = rollout(model, damaged, steps=120, seed=11)
    heal_rmse = rmse_rgba(healed, s100)

    # Weight statistics
    W1, W2 = model.w1, model.w2
    e_id = float(np.sum(W1[0:16] ** 2))
    e_dx = float(np.sum(W1[16:32] ** 2))
    e_dy = float(np.sum(W1[32:48] ** 2))
    e_tot = e_id + e_dx + e_dy
    sobel_frac = (e_dx + e_dy) / e_tot

    # Local Jacobian J_id, J_dx, J_dy on alive cells at t=100
    det = model.forward_details(s100)
    if alive_px_100 >= 20:
        act_mask = (det["pre_hidden"] > 0).astype(np.float32)
        mean_act = act_mask[alive100].mean(axis=0)
        J_mean = W2.T @ np.diag(mean_act) @ W1.T
        J_id = J_mean[:, 0:16]
        J_dx = J_mean[:, 16:32]
        J_dy = J_mean[:, 32:48]
        j_id_diag_med = float(np.median(np.diag(J_id)))
        j_id_max_eig = float(np.linalg.eigvals(J_id).real.max())
        j_id_rgba_sobel_ratio = float(
            np.linalg.norm(J_mean[:4, 16:]) / (np.linalg.norm(J_mean[4:, 16:]) + 1e-8)
        )
        ds_mean = float(np.linalg.norm(det["ds"][alive100], axis=-1).mean())

        # Boundary vs interior ||H||
        interior = binary_erosion(alive100, structure=np.ones((3, 3)))
        nat_bdy = alive100 & (~interior)
        h_norm = np.linalg.norm(s100[..., 4:], axis=-1)
        h_int = float(h_norm[interior].mean()) if interior.any() else float(h_norm[alive100].mean())
        h_bdy = float(h_norm[nat_bdy].mean()) if nat_bdy.any() else float(h_norm[alive100].mean())
        h_taper_ratio = h_int / (h_bdy + 1e-6)

        # PCA & coordinate decoding
        coords = np.argwhere(alive100)
        H_alive = s100[alive100][:, 4:]
        pca = PCA().fit(H_alive)
        cum = np.cumsum(pca.explained_variance_ratio_)
        pca_dim90 = int(np.searchsorted(cum, 0.90) + 1)

        # Linear & 5-NN coord R2
        rng_cv = np.random.default_rng(0)
        perm = rng_cv.permutation(len(coords))
        split = max(10, int(0.8 * len(coords)))
        tr, te = perm[:split], perm[split:]
        if len(te) >= 5:
            lin_x = float(Ridge(alpha=1e-2).fit(H_alive[tr], coords[tr, 1]).score(H_alive[te], coords[te, 1]))
            lin_y = float(Ridge(alpha=1e-2).fit(H_alive[tr], coords[tr, 0]).score(H_alive[te], coords[te, 0]))
            k = min(5, len(tr))
            knn_x = float(KNeighborsRegressor(n_neighbors=k).fit(H_alive[tr], coords[tr, 1]).score(H_alive[te], coords[te, 1]))
            knn_y = float(KNeighborsRegressor(n_neighbors=k).fit(H_alive[tr], coords[tr, 0]).score(H_alive[te], coords[te, 0]))
        else:
            lin_x = lin_y = knn_x = knn_y = float("nan")

        # Single core cell totipotency
        cy, cx = int(np.round(coords[:, 0].mean())), int(np.round(coords[:, 1].mean()))
        # snap to nearest alive pixel
        dists = np.sum((coords - np.array([cy, cx])) ** 2, axis=1)
        cy, cx = coords[np.argmin(dists)]
        stem = np.zeros_like(s100)
        stem[36, 36] = s100[cy, cx]
        stem_out = rollout(model, stem, steps=120, seed=42)
        stem_alive = int((stem_out[..., 3] > ALIVE_THRESHOLD).sum())
        stem_ratio = stem_alive / max(alive_px_100, 1)

        # Wipe RGB (keep A+H) -> 40 steps
        w_rgb = s100.copy()
        w_rgb[..., :3] = 0.0
        rec_rgb = rollout(model, w_rgb, steps=40, seed=7)
        wipe_rgb_rmse = rmse_rgba(rec_rgb, s100)

        # Wipe H=0 (keep RGBA) -> 80 steps
        w_h = s100.copy()
        w_h[..., 4:] = 0.0
        rec_h = rollout(model, w_h, steps=80, seed=7)
        wipe_h_alive_frac = float((rec_h[..., 3] > ALIVE_THRESHOLD).sum()) / max(alive_px_100, 1)
    else:
        j_id_diag_med = j_id_max_eig = j_id_rgba_sobel_ratio = ds_mean = float("nan")
        h_int = h_bdy = h_taper_ratio = float("nan")
        pca_dim90 = 0
        lin_x = lin_y = knn_x = knn_y = float("nan")
        stem_alive = 0
        stem_ratio = wipe_rgb_rmse = wipe_h_alive_frac = float("nan")

    # For ex3 models, also check max single-channel KO explosion (does EVERY ex3 model have a brake channel?)
    max_ko_area_ratio = float("nan")
    min_ko_area_ratio = float("nan")
    brake_ch = -1
    promoter_ch = -1
    if entry["regime"] == "ex3" and alive_px_100 >= 20:
        area_ratios = []
        for c in range(4, 16):
            ko = rollout(model, make_seed(72), steps=100, seed=42, channel_clamp={c: 0.0})
            ar = int((ko[..., 3] > ALIVE_THRESHOLD).sum()) / max(alive_px_100, 1)
            area_ratios.append((c, ar))
        brake_ch, max_ko_area_ratio = max(area_ratios, key=lambda x: x[1])
        promoter_ch, min_ko_area_ratio = min(area_ratios, key=lambda x: x[1])

    rec = {
        "regime": entry["regime"],
        "shape": entry["shape"],
        "alive_100": alive_px_100,
        "alive_250": alive_px_250,
        "persist_rmse": persist_rmse,
        "heal_rmse": heal_rmse,
        "w1_norm": float(np.linalg.norm(W1)),
        "w2_norm": float(np.linalg.norm(W2)),
        "w1_erank": effective_rank(W1),
        "w2_erank": effective_rank(W2),
        "sobel_frac": sobel_frac,
        "j_id_diag_med": j_id_diag_med,
        "j_id_max_eig": j_id_max_eig,
        "j_rgba_sobel_ratio": j_id_rgba_sobel_ratio,
        "ds_mean_100": ds_mean,
        "h_int": h_int,
        "h_bdy": h_bdy,
        "h_taper_ratio": h_taper_ratio,
        "pca_dim90": pca_dim90,
        "lin_xy_r2": float(0.5 * (lin_x + lin_y)),
        "knn_xy_r2": float(0.5 * (knn_x + knn_y)),
        "stem_ratio": stem_ratio,
        "wipe_rgb_rmse": wipe_rgb_rmse,
        "wipe_h_alive_frac": wipe_h_alive_frac,
        "brake_ch": brake_ch,
        "max_ko_area_ratio": max_ko_area_ratio,
        "promoter_ch": promoter_ch,
        "min_ko_area_ratio": min_ko_area_ratio,
    }
    return rec, s100, healed


def main() -> None:
    out_dir = Path("outputs/foundations")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("data/models/manifest.json").read_text(encoding="utf-8"))

    results = []
    ex3_gallery = []
    regime_gallery = {}  # (regime, shape) -> (s100, healed)

    for entry in manifest:
        rec, s100, healed = analyze_model(entry)
        results.append(rec)
        regime_gallery[(entry["regime"], entry["shape"])] = (s100, healed)
        if entry["regime"] == "ex3":
            ex3_gallery.append((entry["shape"], s100, healed, rec))
        print(
            f"[{rec['regime']}_{rec['shape']:10s}] alive={rec['alive_100']:4d}->{rec['alive_250']:4d} "
            f"persist={rec['persist_rmse']:.3f} heal={rec['heal_rmse']:.3f} "
            f"J_diag={rec['j_id_diag_med']:+.2f} maxEig={rec['j_id_max_eig']:+.2f} "
            f"sobel={rec['sobel_frac']:.1%} taper={rec['h_taper_ratio']:.2f} "
            f"knnR2={rec['knn_xy_r2']:.2f} dim90={rec['pca_dim90']}"
        )

    # === 1. Regime Summary Table (ex1 vs ex2 vs ex3 across the 10 shared emoji shapes) ===
    print("\n=== REGIME COMPARISON (mean across 10 shared shapes) ===")
    metrics = [
        ("persist_rmse", "Persist RMSE (t100->250)"),
        ("heal_rmse", "Half-Cut Heal RMSE"),
        ("ds_mean_100", "Steady ||ds|| @ t=100"),
        ("j_id_diag_med", "J_id Self-Damping (med diag)"),
        ("j_id_max_eig", "J_id Max Real Eigenvalue"),
        ("sobel_frac", "W1 Sobel Energy Frac"),
        ("w1_norm", "W1 Frobenius Norm"),
        ("w2_norm", "W2 Frobenius Norm"),
        ("h_taper_ratio", "Interior/Boundary ||H||"),
        ("pca_dim90", "Hidden PCA 90% Dims"),
        ("lin_xy_r2", "Linear (x,y) R^2 from H"),
        ("knn_xy_r2", "5-NN (x,y) R^2 from H"),
        ("stem_ratio", "Single Core-Cell Regrow Ratio"),
        ("wipe_rgb_rmse", "Wipe-RGB Recovery RMSE"),
        ("wipe_h_alive_frac", "Wipe-H Survival Frac"),
    ]
    print(f"{'Metric':32s} | {'ex1 (Grow)':>12} | {'ex2 (Persist)':>13} | {'ex3 (Regen)':>12}")
    print("-" * 78)
    for key, label in metrics:
        vals = {}
        for r in ("ex1", "ex2", "ex3"):
            arr = [x[key] for x in results if x["regime"] == r and x["shape"] != "planarian" and not np.isnan(x[key])]
            vals[r] = float(np.mean(arr)) if arr else float("nan")
        print(f"{label:32s} | {vals['ex1']:12.3f} | {vals['ex2']:13.3f} | {vals['ex3']:12.3f}")

    # === 2. ex3 Per-Shape Growth-Brake & Promoter Summary ===
    print("\n=== ex3 (REGENERATING) PER-SHAPE STRUCTURAL PROPERTIES ===")
    print(f"{'Shape':11s} {'Alive':>5} {'Heal':>6} {'PCA90':>5} {'LinXY':>6} {'kNNXY':>6} {'Taper':>6} {'WipeRGB':>8} {'BrakeCh(AreaX)':>15} {'PromCh(AreaX)':>14}")
    for x in results:
        if x["regime"] == "ex3":
            print(
                f"{x['shape']:11s} {x['alive_100']:5d} {x['heal_rmse']:6.3f} {x['pca_dim90']:5d} "
                f"{x['lin_xy_r2']:6.2f} {x['knn_xy_r2']:6.2f} {x['h_taper_ratio']:6.2f} "
                f"{x['wipe_rgb_rmse']:8.3f} H{x['brake_ch']:2d} ({x['max_ko_area_ratio']:4.2f}x)     "
                f"H{x['promoter_ch']:2d} ({x['min_ko_area_ratio']:4.2f}x)"
            )

    # === 3. Plot Gallery of all 11 ex3 models (grown + healed) ===
    n_ex3 = len(ex3_gallery)
    fig, axes = plt.subplots(2, n_ex3, figsize=(2.1 * n_ex3, 4.4))
    for i, (shape, s100, healed, rec) in enumerate(ex3_gallery):
        axes[0, i].imshow(to_rgb(s100))
        axes[0, i].set_title(f"{shape}\n({rec['alive_100']}px)", fontsize=8)
        axes[0, i].axis("off")
        axes[1, i].imshow(to_rgb(healed))
        axes[1, i].set_title(f"heal={rec['heal_rmse']:.2f}\ndim90={rec['pca_dim90']}", fontsize=8)
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Grown t=100")
    axes[1, 0].set_ylabel("Half-Cut Healed")
    plt.suptitle("All 11 Regenerating (ex3) Distill Models: Growth & Half-Cut Repair", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "05_all_ex3_gallery.png", dpi=150)
    plt.close()

    # === 4. Plot Regime Comparison Dashboard (ex1 vs ex2 vs ex3) ===
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    regimes = ["ex1", "ex2", "ex3"]
    r_labels = ["ex1: Growing", "ex2: Persistent", "ex3: Regenerating"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    plot_specs = [
        ("persist_rmse", "Long-Term Instability (t100->250 RMSE)"),
        ("heal_rmse", "Half-Cut Repair Error (RMSE)"),
        ("j_id_diag_med", "Local Self-Damping diag(J_id)"),
        ("j_id_max_eig", "Max Real Eigenvalue of J_id"),
        ("sobel_frac", "Spatial Gradient Weight Share (Sobel)"),
        ("h_taper_ratio", "Morphogen Taper (Interior / Edge ||H||)"),
    ]
    for ax, (key, title) in zip(axes.flat, plot_specs):
        data = [[x[key] for x in results if x["regime"] == r and x["shape"] != "planarian" and not np.isnan(x[key])] for r in regimes]
        bp = ax.boxplot(data, tick_labels=r_labels, patch_artist=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        for idx, ys in enumerate(data, start=1):
            ax.scatter(np.full(len(ys), idx) + np.random.default_rng(idx).uniform(-0.08, 0.08, len(ys)), ys, color="black", s=16, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, axis="y")
    plt.suptitle("What Separates Growing (ex1), Persistent (ex2), and Regenerating (ex3) NCAs? (10 Shapes)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "05_regime_comparison.png", dpi=150)
    plt.close()

    (out_dir / "05_all_models_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved outputs/05_all_ex3_gallery.png, outputs/05_regime_comparison.png, outputs/05_all_models_summary.json")


if __name__ == "__main__":
    main()
