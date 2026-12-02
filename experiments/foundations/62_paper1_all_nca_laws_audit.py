"""Paper 1 Comprehensive Mechanistic Audit: Extract ALL Laws Across All 31 Pretrained Distill Growing NCAs.

Systematically audits all 31 pretrained Growing NCA models from Mordvintsev, Randazzo, Niklasson & Levin
(Distill, 2020) -- 10 ex1 (Growing), 10 ex2 (Persistent), 11 ex3 (Regenerating) -- to verify the original
6 empirical mechanisms and discover all additional quantitative laws of morphogenesis, homeostasis, and repair:

  Law 1: Spatial-Derivative Coordinate Frame (W1 Sobel dominance, directional isotropy, 90-deg rotation equivariance)
  Law 2: Hidden-Blueprint vs. Visible-Readout Asymmetry & Nonlinear Morphogen Manifold (Wipe-RGB vs Wipe-H, kNN vs Linear R^2, PCA/EffRank)
  Law 3: Negative-Diagonal Contractive Homeostasis & Direct Empirical Lyapunov Rate (J_id spectrum + CRN perturbation decay rho_emp)
  Law 4: Asynchronous Causal-Order Invariance (fire_rate in {0.25, 0.50, 0.75, 1.00} & independent RNG schedules)
  Law 5: Wound = Exposed Interior Morphogen & Causal Boundary-Taper Universality (across all 11 ex3 models)
  Law 6: Wound-Triggered Spatial Sparsity (wound-margin vs intact ||ds|| surge & spatial Gini concentration)
  Law 7: Sparse ReLU Circuitry & Causal Wound-Alarm Neuron Subcircuits (selective K=10 ablation across all 11 ex3)
  Law 8: Activator-Inhibitor Growth-Brake & Promoter Universality (single-channel knockouts across ex2 & ex3)
  Law 9: Interior Stem-Cell Totipotency vs. Boundary Terminal Differentiation (1-cell core vs 1-cell edge across ex2 & ex3)
  Law 10: Weight-Space Effective Rank & Paired Capability Phase Ladder (ex1 -> ex2 -> ex3 with Wilcoxon tests)

Outputs:
  - outputs/foundations/62_paper1_all_nca_laws_summary.json
  - outputs/foundations/62_paper1_all_nca_laws.png
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, maximum_filter
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.foundations.nca import ALIVE_THRESHOLD, NCAModel, apply_damage_half, make_seed


# ---------------------------------------------------------------------------
# Vectorized fast NCA step (exact match to NCAModel.step, ~10x faster on CPU)
# ---------------------------------------------------------------------------
def fast_perceive(state: np.ndarray, angle: float = 0.0) -> np.ndarray:
    """Exact wrap-padded Sobel correlation matching NCAModel.perceive (ca.js convention)."""
    p = np.pad(state, ((1, 1), (1, 1), (0, 0)), mode="wrap")
    dx = (
        (p[:-2, 2:] - p[:-2, :-2])
        + 2.0 * (p[1:-1, 2:] - p[1:-1, :-2])
        + (p[2:, 2:] - p[2:, :-2])
    ) * 0.125
    dy = (
        (p[2:, :-2] - p[:-2, :-2])
        + 2.0 * (p[2:, 1:-1] - p[:-2, 1:-1])
        + (p[2:, 2:] - p[:-2, 2:])
    ) * 0.125
    if angle != 0.0:
        c, s = float(np.cos(angle)), float(np.sin(angle))
        dx_r = c * dx - s * dy
        dy_r = s * dx + c * dy
        dx, dy = dx_r, dy_r
    return np.concatenate([state, dx, dy], axis=-1)


def fast_alive_mask(state: np.ndarray) -> np.ndarray:
    """3x3 max-pool (wrap) on alpha > ALIVE_THRESHOLD."""
    a = state[..., 3]
    p = np.pad(a, ((1, 1), (1, 1)), mode="wrap")
    m = np.maximum.reduce([
        p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
        p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
        p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
    ])
    return m > ALIVE_THRESHOLD


def fast_forward(
    model: NCAModel,
    state: np.ndarray,
    angle: float = 0.0,
    ablate_neurons: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    perc = fast_perceive(state, angle=angle)
    pre_h = perc @ model.w1 + model.b1
    h = np.maximum(pre_h, 0.0)
    if ablate_neurons is not None:
        h = h * ablate_neurons[None, None, :]
    ds = h @ model.w2 + model.b2
    return ds, pre_h, h


def fast_step(
    model: NCAModel,
    state: np.ndarray,
    fire_rate: float = 0.5,
    rng: np.random.Generator | None = None,
    angle: float = 0.0,
    mask: np.ndarray | None = None,
    clamp_ch: int | None = None,
    ablate_neurons: np.ndarray | None = None,
) -> np.ndarray:
    pre_alive = fast_alive_mask(state)
    ds, _, _ = fast_forward(model, state, angle=angle, ablate_neurons=ablate_neurons)
    if mask is None:
        if fire_rate < 1.0:
            if rng is None:
                rng = np.random.default_rng()
            mask = (rng.random(state.shape[:2]) <= fire_rate).astype(np.float32)
            state_next = state + ds * mask[..., None]
        else:
            state_next = state + ds
    else:
        state_next = state + ds * mask[..., None]
    post_alive = fast_alive_mask(state_next)
    alive = (pre_alive & post_alive).astype(np.float32)
    out = np.clip(state_next * alive[..., None], -10.0, 10.0)
    if clamp_ch is not None:
        out[..., clamp_ch] = 0.0
    return out


def verify_fast_step_exact() -> float:
    m = NCAModel.from_distill_json(ROOT / "data/models/ex3_lizard.json")
    s1 = make_seed(72)
    s2 = s1.copy()
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    for _ in range(40):
        s1 = m.step(s1, fire_rate=0.5, rng=rng1)
        s2 = fast_step(m, s2, fire_rate=0.5, rng=rng2)
    return float(np.max(np.abs(s1 - s2)))


def rollout(
    model: NCAModel,
    init: np.ndarray,
    steps: int,
    seed: int = 42,
    fire_rate: float = 0.5,
    angle: float = 0.0,
    clamp_ch: int | None = None,
    ablate_neurons: np.ndarray | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = init.copy()
    for _ in range(steps):
        s = fast_step(
            model, s, fire_rate=fire_rate, rng=rng, angle=angle,
            clamp_ch=clamp_ch, ablate_neurons=ablate_neurons,
        )
    return s


def rgba_rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a[..., :4] - b[..., :4]) ** 2)))


def gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64).ravel()
    if len(x) == 0 or np.all(x <= 1e-12):
        return 0.0
    x = np.sort(np.maximum(x, 0.0))
    n = len(x)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def effective_rank(mat: np.ndarray) -> float:
    """Roy & Vetterli (2007) spectral effective rank = exp(Shannon entropy of normalized singular values)."""
    sv = np.linalg.svd(mat, compute_uv=False)
    sv = sv[sv > 1e-12]
    if len(sv) == 0:
        return 0.0
    p = sv / sv.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-15))))


def center_align_rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Align centroids of alive masks before computing RGBA RMSE (for single-cell regrowth)."""
    ma = a[..., 3] > ALIVE_THRESHOLD
    mb = b[..., 3] > ALIVE_THRESHOLD
    if ma.sum() < 5 or mb.sum() < 5:
        return rgba_rmse(a, b)
    ca = np.argwhere(ma).mean(axis=0)
    cb = np.argwhere(mb).mean(axis=0)
    dy, dx = int(round(cb[0] - ca[0])), int(round(cb[1] - ca[1]))
    shifted = np.zeros_like(a)
    H, W = a.shape[:2]
    y_src_0, y_src_1 = max(0, -dy), min(H, H - dy)
    x_src_0, x_src_1 = max(0, -dx), min(W, W - dx)
    y_dst_0, y_dst_1 = max(0, dy), min(H, H + dy)
    x_dst_0, x_dst_1 = max(0, dx), min(W, W + dx)
    if y_src_1 > y_src_0 and x_src_1 > x_src_0:
        shifted[y_dst_0:y_dst_1, x_dst_0:x_dst_1] = a[y_src_0:y_src_1, x_src_0:x_src_1]
    return rgba_rmse(shifted, b)


# ---------------------------------------------------------------------------
# Per-Model Complete 10-Law Audit
# ---------------------------------------------------------------------------
def audit_single_model(entry: dict[str, Any]) -> dict[str, Any]:
    regime = entry["regime"]
    shape = entry["shape"]
    model = NCAModel.from_distill_json(ROOT / entry["file"])

    # Grow to steady state t=150
    steady = rollout(model, make_seed(72), steps=150, seed=42, fire_rate=0.5)
    alive = steady[..., 3] > ALIVE_THRESHOLD
    n_alive = int(alive.sum())

    # Persistence: t=150 -> t=300
    s_300 = rollout(model, steady, steps=150, seed=43, fire_rate=0.5)
    persist_rmse = rgba_rmse(s_300, steady)
    alive_300 = int((s_300[..., 3] > ALIVE_THRESHOLD).sum())
    area_drift_ratio = abs(alive_300 - n_alive) / max(n_alive, 1)

    # Half-cut regeneration: cut left half, run 150 steps
    damaged = apply_damage_half(steady, side="left")
    healed = rollout(model, damaged, steps=150, seed=99, fire_rate=0.5)
    heal_rmse = rgba_rmse(healed, steady)
    heal_alive_ratio = int((healed[..., 3] > ALIVE_THRESHOLD).sum()) / max(n_alive, 1)

    # =========================================================================
    # LAW 1: Spatial-Derivative Coordinate Frame & Directional Isotropy
    # =========================================================================
    W1 = model.w1  # (48, 128)
    W2 = model.w2  # (128, 16)
    e_id = float(np.sum(W1[0:16] ** 2))
    e_dx = float(np.sum(W1[16:32] ** 2))
    e_dy = float(np.sum(W1[32:48] ** 2))
    e_tot = e_id + e_dx + e_dy
    sobel_frac = (e_dx + e_dy) / e_tot
    sobel_per_ch_ratio = ((e_dx + e_dy) / 32.0) / max(e_id / 16.0, 1e-12)
    isotropy = min(np.sqrt(e_dx), np.sqrt(e_dy)) / max(np.sqrt(e_dx), np.sqrt(e_dy), 1e-8)

    # Hidden vs RGBA read norm ratio (per channel mean Frobenius norm)
    read_sobel_per_ch = np.sqrt(np.sum(W1[16:32] ** 2, axis=1) + np.sum(W1[32:48] ** 2, axis=1))
    read_id_per_ch = np.linalg.norm(W1[0:16], axis=1)
    hidden_vs_rgba_sobel = float(read_sobel_per_ch[4:].mean() / max(read_sobel_per_ch[:4].mean(), 1e-8))
    hidden_vs_rgba_id = float(read_id_per_ch[4:].mean() / max(read_id_per_ch[:4].mean(), 1e-8))

    # Perception Rotation Equivariance (exact C4 lattice symmetry; align center (36,36) on even 72x72 grid!)
    rot_grown = rollout(model, make_seed(72), steps=150, seed=42, fire_rate=0.5, angle=np.pi / 2.0)
    rot_ccw = np.roll(np.rot90(steady, k=1), shift=(1, 0), axis=(0, 1))
    rot_cw = np.roll(np.rot90(steady, k=3), shift=(0, 1), axis=(0, 1))
    rmse_rot90 = min(rgba_rmse(rot_grown, rot_ccw), rgba_rmse(rot_grown, rot_cw))
    rmse_rot_wrong = max(rgba_rmse(rot_grown, rot_ccw), rgba_rmse(rot_grown, rot_cw))
    rmse_rot0 = rgba_rmse(rot_grown, steady)

    # =========================================================================
    # LAW 2: Hidden-Blueprint vs Visible-Readout Asymmetry & Manifold
    # =========================================================================
    s_no_rgb = steady.copy()
    s_no_rgb[..., :3] = 0.0
    rec_rgb = rollout(model, s_no_rgb, steps=60, seed=55, fire_rate=0.5)
    wipe_rgb_rmse = rgba_rmse(rec_rgb, steady)
    wipe_rgb_alive_ratio = int((rec_rgb[..., 3] > ALIVE_THRESHOLD).sum()) / max(n_alive, 1)

    s_no_h = steady.copy()
    s_no_h[..., 4:] = 0.0
    rec_h = rollout(model, s_no_h, steps=80, seed=56, fire_rate=0.5)
    wipe_h_rmse = rgba_rmse(rec_h, steady)
    wipe_h_alive_ratio = int((rec_h[..., 3] > ALIVE_THRESHOLD).sum()) / max(n_alive, 1)

    coords = np.argwhere(alive)
    H_alive = steady[alive][:, 4:]
    RGBA_alive = steady[alive][:, :4]
    if len(coords) >= 20:
        pca = PCA().fit(H_alive)
        cum = np.cumsum(pca.explained_variance_ratio_)
        pca90_dims = int(np.searchsorted(cum, 0.90) + 1)
        pca95_dims = int(np.searchsorted(cum, 0.95) + 1)
        eff_rank_H = effective_rank(H_alive - H_alive.mean(axis=0, keepdims=True))

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        lin_x = float(np.mean(cross_val_score(Ridge(alpha=1e-2), H_alive, coords[:, 1], cv=kf, scoring="r2")))
        lin_y = float(np.mean(cross_val_score(Ridge(alpha=1e-2), H_alive, coords[:, 0], cv=kf, scoring="r2")))
        lin_xy_r2 = float(0.5 * (lin_x + lin_y))

        knn_x_r2 = float(np.mean(cross_val_score(KNeighborsRegressor(n_neighbors=5), H_alive, coords[:, 1], cv=kf, scoring="r2")))
        knn_y_r2 = float(np.mean(cross_val_score(KNeighborsRegressor(n_neighbors=5), H_alive, coords[:, 0], cv=kf, scoring="r2")))
        knn_xy_r2 = float(0.5 * (knn_x_r2 + knn_y_r2))
        knn_mae_px = float(0.5 * (
            -np.mean(cross_val_score(KNeighborsRegressor(n_neighbors=5), H_alive, coords[:, 1], cv=kf, scoring="neg_mean_absolute_error"))
            - np.mean(cross_val_score(KNeighborsRegressor(n_neighbors=5), H_alive, coords[:, 0], cv=kf, scoring="neg_mean_absolute_error"))
        ))

        # Compare out-of-sample 5-fold CV decoding of (x,y) from visible RGBA alone
        knn_rgba_x = float(np.mean(cross_val_score(KNeighborsRegressor(n_neighbors=5), RGBA_alive, coords[:, 1], cv=kf, scoring="r2")))
        knn_rgba_y = float(np.mean(cross_val_score(KNeighborsRegressor(n_neighbors=5), RGBA_alive, coords[:, 0], cv=kf, scoring="r2")))
        knn_rgba_xy_r2 = float(0.5 * (knn_rgba_x + knn_rgba_y))
    else:
        pca90_dims, pca95_dims, eff_rank_H = 0, 0, 0.0
        lin_xy_r2, knn_xy_r2, knn_mae_px, knn_rgba_xy_r2 = 0.0, 0.0, 99.0, 0.0

    # =========================================================================
    # LAW 3: Negative-Diagonal Contractive Homeostasis & Empirical Lyapunov rho
    # =========================================================================
    ds_steady, pre_h_steady, act_steady = fast_forward(model, steady)
    act_mask = (pre_h_steady > 0).astype(np.float32)
    steady_ds_mean = float(np.linalg.norm(ds_steady[alive], axis=-1).mean()) if n_alive > 0 else 0.0

    if n_alive > 0:
        mean_act = act_mask[alive].mean(axis=0)
        J_id_mean = (W2.T * mean_act[None, :]) @ W1[:16].T
        J_dx_mean = (W2.T * mean_act[None, :]) @ W1[16:32].T
        J_dy_mean = (W2.T * mean_act[None, :]) @ W1[32:48].T
        j_diag_med = float(np.median(np.diag(J_id_mean)))
        j_diag_frac_neg = float((np.diag(J_id_mean) < 0).mean())
        eigs_mean = np.linalg.eigvals(J_id_mean)
        j_max_eig = float(eigs_mean.real.max())
        rho_lin = float(np.max(np.abs(1.0 + 0.5 * eigs_mean)))

        # Full spatial Fourier-symbol stability including Sobel coupling J_dx, J_dy:
        # J_hat(wx, wy) = J_id + (i/2)*sin(wx)*(1+cos(wy))*J_dx + (i/2)*sin(wy)*(1+cos(wx))*J_dy
        w_grid = np.linspace(-np.pi, np.pi, 9)
        f_max_re = -1e9
        f_rho_sync = 0.0
        f_rho_half = 0.0
        for wx in w_grid:
            cx, sx = np.cos(wx), np.sin(wx)
            for wy in w_grid:
                cy, sy = np.cos(wy), np.sin(wy)
                kx = 0.5j * sx * (1.0 + cy)
                ky = 0.5j * sy * (1.0 + cx)
                J_hat = J_id_mean + kx * J_dx_mean + ky * J_dy_mean
                ev_f = np.linalg.eigvals(J_hat)
                f_max_re = max(f_max_re, float(ev_f.real.max()))
                f_rho_sync = max(f_rho_sync, float(np.max(np.abs(1.0 + ev_f))))
                f_rho_half = max(f_rho_half, float(np.max(np.abs(1.0 + 0.5 * ev_f))))
        fourier_max_re_eig = float(f_max_re)
        fourier_rho_sync = float(f_rho_sync)
        fourier_rho_half = float(f_rho_half)

        # Per-pixel Jacobian stability (both continuous Re<=0 AND exact discrete disk |1+a*lambda|<1)
        s_idx = np.linspace(0, len(coords) - 1, min(80, len(coords)), dtype=int)
        pix_max_eigs = []
        pix_disc_p1 = []
        pix_disc_p05 = []
        for idx in s_idx:
            y, x = coords[idx]
            m_loc = act_mask[y, x]
            J_loc = (W2.T * m_loc[None, :]) @ W1[:16].T
            ev_loc = np.linalg.eigvals(J_loc)
            pix_max_eigs.append(float(ev_loc.real.max()))
            pix_disc_p1.append(float(np.max(np.abs(1.0 + ev_loc))))
            pix_disc_p05.append(float(np.max(np.abs(1.0 + 0.5 * ev_loc))))
        pix_max_eigs = np.array(pix_max_eigs)
        pix_disc_p1 = np.array(pix_disc_p1)
        pix_disc_p05 = np.array(pix_disc_p05)
        frac_pix_stable = float((pix_max_eigs <= 0.0).mean())
        frac_pix_disc_stable_p1 = float((pix_disc_p1 < 1.0).mean())
        frac_pix_disc_stable_p05 = float((pix_disc_p05 < 1.0).mean())
        med_pix_max_eig = float(np.median(pix_max_eigs))
        mean_pix_max_eig = float(np.mean(pix_max_eigs))
    else:
        j_diag_med, j_diag_frac_neg, j_max_eig, rho_lin = 0.0, 0.0, 0.0, 1.0
        fourier_max_re_eig, fourier_rho_sync, fourier_rho_half = 0.0, 1.0, 1.0
        frac_pix_stable, frac_pix_disc_stable_p1, frac_pix_disc_stable_p05 = 0.0, 0.0, 0.0
        med_pix_max_eig, mean_pix_max_eig = 0.0, 0.0

    # Direct Empirical Lyapunov Contraction Rate (Common Random Numbers perturbation decay!)
    rng_pert = np.random.default_rng(777)
    eps = np.zeros_like(steady)
    eps[alive, 4:] = rng_pert.normal(0.0, 0.05, size=(n_alive, 12)).astype(np.float32)
    init_norm = float(np.linalg.norm(eps))
    s_base = steady.copy()
    s_pert = steady + eps
    rng_crn = np.random.default_rng(888)
    lyap_steps = 40
    for _ in range(lyap_steps):
        mask = (rng_crn.random(steady.shape[:2]) <= 0.5).astype(np.float32)
        s_base = fast_step(model, s_base, mask=mask)
        s_pert = fast_step(model, s_pert, mask=mask)
    final_norm = float(np.linalg.norm(s_pert - s_base))
    decay_ratio_40 = final_norm / max(init_norm, 1e-8)
    rho_emp = float(max(decay_ratio_40, 1e-8) ** (1.0 / lyap_steps))

    # =========================================================================
    # LAW 4: Asynchronous Causal-Order Invariance (fire_rate & RNG schedule)
    # =========================================================================
    s_fr05_b = rollout(model, make_seed(72), steps=150, seed=123, fire_rate=0.50)
    s_fr025 = rollout(model, make_seed(72), steps=300, seed=42, fire_rate=0.25)
    s_fr075 = rollout(model, make_seed(72), steps=100, seed=42, fire_rate=0.75)
    s_fr100 = rollout(model, make_seed(72), steps=75, seed=42, fire_rate=1.00)
    inv_seed_rmse = rgba_rmse(s_fr05_b, steady)
    inv_fr025_rmse = rgba_rmse(s_fr025, steady)
    inv_fr075_rmse = rgba_rmse(s_fr075, steady)
    inv_fr100_rmse = rgba_rmse(s_fr100, steady)
    inv_async_mean_rmse = float(np.mean([inv_seed_rmse, inv_fr025_rmse, inv_fr075_rmse]))

    # =========================================================================
    # LAW 5: Wound = Exposed Interior Morphogen & Causal Taper Ablation
    # =========================================================================
    interior = binary_erosion(alive, structure=np.ones((5, 5)))
    nat_boundary = alive & (~binary_erosion(alive, structure=np.ones((3, 3))))
    h_norm = np.linalg.norm(steady[..., 4:], axis=-1)
    h_int = float(h_norm[interior].mean()) if interior.any() else float(h_norm[alive].mean())
    h_bnd = float(h_norm[nat_boundary].mean()) if nat_boundary.any() else 1e-6
    taper_ratio = h_int / max(h_bnd, 1e-6)

    # Identify exact cut column and cut margin (alive cells right next to the left half cut)
    xs_alive = coords[:, 1]
    cx_cut = int(np.median(xs_alive)) if len(xs_alive) > 0 else 36
    # Actually apply_damage_half cuts at bounding-box midpoint x_mid = (xmin+xmax)//2!
    # Let's detect the exact cut mask from `damaged` vs `steady`:
    cut_removed = alive & (~(damaged[..., 3] > ALIVE_THRESHOLD))
    dist_to_cut = distance_transform_edt(~cut_removed)
    surv_alive = damaged[..., 3] > ALIVE_THRESHOLD
    cut_margin = surv_alive & (dist_to_cut <= 2.5)
    intact_far = surv_alive & (dist_to_cut >= 8.0)
    h_cut_margin = float(h_norm[cut_margin].mean()) if cut_margin.any() else h_int
    cut_vs_nat_h_ratio = h_cut_margin / max(h_bnd, 1e-6)

    # Causal Taper Ablation (universal check across all ex3 -- and fast enough for all 31!)
    regrow_norm_30 = rollout(model, damaged, steps=30, seed=99, fire_rate=0.5)
    regrow_px_norm = int(((regrow_norm_30[..., 3] > ALIVE_THRESHOLD) & cut_removed).sum())

    tapered_dmg = damaged.copy()
    # Smoothly damp H within 3px of cut to mimic a natural tapered boundary
    for dist_thresh, factor in [(1.5, 0.25), (2.5, 0.45), (3.5, 0.70)]:
        band = surv_alive & (dist_to_cut <= dist_thresh) & (dist_to_cut > (dist_thresh - 1.0))
        tapered_dmg[band, 4:] *= factor
    regrow_tap_30 = rollout(model, tapered_dmg, steps=30, seed=99, fire_rate=0.5)
    regrow_px_tap = int(((regrow_tap_30[..., 3] > ALIVE_THRESHOLD) & cut_removed).sum())
    taper_suppress_pct = float(1.0 - (regrow_px_tap / max(regrow_px_norm, 1))) if regrow_px_norm > 0 else 0.0

    # =========================================================================
    # LAW 6: Wound-Triggered Spatial Sparsity (||ds|| Surge & Gini)
    # =========================================================================
    ds_steady_map = np.linalg.norm(ds_steady, axis=-1)
    ds_gini_steady = gini(ds_steady_map[alive])

    # Run 5 steps after cut so the wound frontier is actively firing
    s_wound5 = rollout(model, damaged, steps=5, seed=99, fire_rate=0.5)
    ds_w5, pre_h_w5, act_w5 = fast_forward(model, s_wound5)
    ds_w5_map = np.linalg.norm(ds_w5, axis=-1)
    w5_alive = s_wound5[..., 3] > ALIVE_THRESHOLD
    w5_frontier = w5_alive & (dist_to_cut <= 4.5)
    w5_intact = w5_alive & (dist_to_cut >= 8.0)

    ds_wound_frontier = float(ds_w5_map[w5_frontier].mean()) if w5_frontier.any() else steady_ds_mean
    ds_wound_intact = float(ds_w5_map[w5_intact].mean()) if w5_intact.any() else steady_ds_mean
    wound_surge_ratio = ds_wound_frontier / max(ds_wound_intact, 1e-6)
    ds_gini_wound = gini(ds_w5_map[w5_alive])
    quiet_intact_frac = float((ds_w5_map[w5_intact] < 0.25 * ds_wound_frontier).mean()) if w5_intact.any() else 0.0

    # =========================================================================
    # LAW 7: Sparse ReLU Circuitry & Causal Wound-Alarm Neuron Subcircuits
    # =========================================================================
    mean_steady_n = act_steady[alive].mean(axis=0) if n_alive > 0 else np.zeros(128)
    mean_wound_n = act_w5[w5_frontier].mean(axis=0) if w5_frontier.any() else mean_steady_n
    boost = (mean_wound_n + 1e-4) / (mean_steady_n + 1e-4)
    n_always_dead = int(((act_steady[alive] > 0).sum(axis=0) == 0).sum()) if n_alive > 0 else 0
    n_steady_active = int(((act_steady[alive] > 0).mean(axis=0) > 0.10).sum()) if n_alive > 0 else 0
    n_wound_alarm = int(((boost > 2.0) & (mean_wound_n > 0.01)).sum())

    # Selective Causal Ablation of Top-10 Wound-Alarm neurons vs. Random-10 control (equal 120-step heal horizon!)
    alarm_maint_rmse, alarm_heal_rmse, alarm_base_maint_rmse, alarm_base_heal_rmse = 0.0, 0.0, 0.0, 0.0
    rand10_maint_rmse, rand10_heal_rmse = 0.0, 0.0
    if regime in ("ex2", "ex3"):
        top10 = np.argsort(boost)[::-1][:10]
        keep_mask = np.ones(128, dtype=np.float32)
        keep_mask[top10] = 0.0
        base_m = rollout(model, steady, steps=80, seed=61, fire_rate=0.5)
        base_h = rollout(model, damaged, steps=120, seed=99, fire_rate=0.5)
        ab_m = rollout(model, steady, steps=80, seed=61, fire_rate=0.5, ablate_neurons=keep_mask)
        ab_h = rollout(model, damaged, steps=120, seed=99, fire_rate=0.5, ablate_neurons=keep_mask)
        alarm_base_maint_rmse = rgba_rmse(base_m, steady)
        alarm_base_heal_rmse = rgba_rmse(base_h, steady)
        alarm_maint_rmse = rgba_rmse(ab_m, steady)
        alarm_heal_rmse = rgba_rmse(ab_h, steady)

        # Random-10 neuron ablation control (mean of 3 draws of 10 random neurons)
        rng_ab = np.random.default_rng(1234)
        rm_list, rh_list = [], []
        for _ in range(3):
            r_idx = rng_ab.choice(128, size=10, replace=False)
            r_mask = np.ones(128, dtype=np.float32)
            r_mask[r_idx] = 0.0
            rm_list.append(rgba_rmse(rollout(model, steady, steps=80, seed=61, fire_rate=0.5, ablate_neurons=r_mask), steady))
            rh_list.append(rgba_rmse(rollout(model, damaged, steps=120, seed=99, fire_rate=0.5, ablate_neurons=r_mask), steady))
        rand10_maint_rmse = float(np.mean(rm_list))
        rand10_heal_rmse = float(np.mean(rh_list))

    # =========================================================================
    # LAW 8: Activator-Inhibitor Growth-Brake & Promoter Universality
    # =========================================================================
    max_brake_ratio, brake_ch = 1.0, -1
    min_prom_ratio, prom_ch = 1.0, -1
    n_brake_channels, n_prom_channels = 0, 0
    if regime in ("ex2", "ex3"):
        base_g120 = rollout(model, make_seed(72), steps=120, seed=42, fire_rate=0.5)
        n_base_g = max(int((base_g120[..., 3] > ALIVE_THRESHOLD).sum()), 1)
        for ch in range(4, 16):
            ko_g = rollout(model, make_seed(72), steps=120, seed=42, fire_rate=0.5, clamp_ch=ch)
            ratio = int((ko_g[..., 3] > ALIVE_THRESHOLD).sum()) / n_base_g
            if ratio > max_brake_ratio:
                max_brake_ratio = float(ratio)
                brake_ch = ch
            if ratio < min_prom_ratio:
                min_prom_ratio = float(ratio)
                prom_ch = ch
            if ratio > 1.50:
                n_brake_channels += 1
            if ratio < 0.50:
                n_prom_channels += 1

    # =========================================================================
    # LAW 9: Interior Stem-Cell Totipotency vs Boundary Terminal Differentiation
    # =========================================================================
    core_alive_ratio, core_aligned_rmse = 0.0, 1.0
    edge_alive_ratio, edge_died = 0.0, False
    if n_alive > 0:
        dt_in = distance_transform_edt(alive)
        cy_c, cx_c = np.unravel_index(int(np.argmax(dt_in)), dt_in.shape)
        s_core = np.zeros_like(steady)
        s_core[cy_c, cx_c] = steady[cy_c, cx_c]
        r_core = rollout(model, s_core, steps=150, seed=71, fire_rate=0.5)
        core_alive_ratio = int((r_core[..., 3] > ALIVE_THRESHOLD).sum()) / max(n_alive, 1)
        core_aligned_rmse = center_align_rmse(r_core, steady)

        # Pick natural boundary pixel with lowest alpha among alive boundary pixels (still > ALIVE_THRESHOLD)
        bnd_pts = np.argwhere(nat_boundary)
        if len(bnd_pts) > 0:
            # Choose median-norm boundary cell so it is representative, not an outlier
            bnd_h = h_norm[nat_boundary]
            med_i = int(np.argsort(bnd_h)[len(bnd_h) // 2])
            ey, ex = bnd_pts[med_i]
            s_edge = np.zeros_like(steady)
            s_edge[ey, ex] = steady[ey, ex]
            r_edge = rollout(model, s_edge, steps=150, seed=72, fire_rate=0.5)
            edge_alive_n = int((r_edge[..., 3] > ALIVE_THRESHOLD).sum())
            edge_alive_ratio = edge_alive_n / max(n_alive, 1)
            edge_died = edge_alive_n == 0

    # =========================================================================
    # LAW 10: Weight-Space Spectral Structure
    # =========================================================================
    eff_rank_W1 = effective_rank(W1)
    eff_rank_W2 = effective_rank(W2)
    eff_rank_W2W1id = effective_rank(W2.T @ W1[:16].T)
    w1_frob = float(np.linalg.norm(W1))
    w2_frob = float(np.linalg.norm(W2))

    return dict(
        regime=regime,
        shape=shape,
        n_alive=n_alive,
        persist_rmse=persist_rmse,
        area_drift_ratio=area_drift_ratio,
        heal_rmse=heal_rmse,
        heal_alive_ratio=heal_alive_ratio,
        # Law 1
        sobel_frac=sobel_frac,
        sobel_per_ch_ratio=sobel_per_ch_ratio,
        isotropy=isotropy,
        hidden_vs_rgba_sobel=hidden_vs_rgba_sobel,
        hidden_vs_rgba_id=hidden_vs_rgba_id,
        rmse_rot90=rmse_rot90,
        rmse_rot_wrong=rmse_rot_wrong,
        rmse_rot0=rmse_rot0,
        # Law 2
        wipe_rgb_rmse=wipe_rgb_rmse,
        wipe_rgb_alive_ratio=wipe_rgb_alive_ratio,
        wipe_h_rmse=wipe_h_rmse,
        wipe_h_alive_ratio=wipe_h_alive_ratio,
        pca90_dims=pca90_dims,
        pca95_dims=pca95_dims,
        eff_rank_H=eff_rank_H,
        lin_xy_r2=lin_xy_r2,
        knn_xy_r2=knn_xy_r2,
        knn_mae_px=knn_mae_px,
        knn_rgba_xy_r2=knn_rgba_xy_r2,
        # Law 3
        steady_ds_mean=steady_ds_mean,
        j_diag_med=j_diag_med,
        j_diag_frac_neg=j_diag_frac_neg,
        j_max_eig=j_max_eig,
        rho_lin=rho_lin,
        fourier_max_re_eig=fourier_max_re_eig,
        fourier_rho_sync=fourier_rho_sync,
        fourier_rho_half=fourier_rho_half,
        frac_pix_stable=frac_pix_stable,
        frac_pix_disc_stable_p1=frac_pix_disc_stable_p1,
        frac_pix_disc_stable_p05=frac_pix_disc_stable_p05,
        med_pix_max_eig=med_pix_max_eig,
        mean_pix_max_eig=mean_pix_max_eig,
        decay_ratio_40=decay_ratio_40,
        rho_emp=rho_emp,
        # Law 4
        inv_seed_rmse=inv_seed_rmse,
        inv_fr025_rmse=inv_fr025_rmse,
        inv_fr075_rmse=inv_fr075_rmse,
        inv_fr100_rmse=inv_fr100_rmse,
        inv_async_mean_rmse=inv_async_mean_rmse,
        # Law 5
        taper_ratio=taper_ratio,
        cut_vs_nat_h_ratio=cut_vs_nat_h_ratio,
        regrow_px_norm=regrow_px_norm,
        regrow_px_tap=regrow_px_tap,
        taper_suppress_pct=taper_suppress_pct,
        # Law 6
        ds_gini_steady=ds_gini_steady,
        ds_gini_wound=ds_gini_wound,
        ds_wound_frontier=ds_wound_frontier,
        ds_wound_intact=ds_wound_intact,
        wound_surge_ratio=wound_surge_ratio,
        quiet_intact_frac=quiet_intact_frac,
        # Law 7
        n_always_dead=n_always_dead,
        n_steady_active=n_steady_active,
        n_wound_alarm=n_wound_alarm,
        alarm_base_maint_rmse=alarm_base_maint_rmse,
        alarm_base_heal_rmse=alarm_base_heal_rmse,
        alarm_maint_rmse=alarm_maint_rmse,
        alarm_heal_rmse=alarm_heal_rmse,
        rand10_maint_rmse=rand10_maint_rmse,
        rand10_heal_rmse=rand10_heal_rmse,
        # Law 8
        brake_ch=brake_ch,
        max_brake_ratio=max_brake_ratio,
        n_brake_channels=n_brake_channels,
        prom_ch=prom_ch,
        min_prom_ratio=min_prom_ratio,
        n_prom_channels=n_prom_channels,
        # Law 9
        core_alive_ratio=core_alive_ratio,
        core_aligned_rmse=core_aligned_rmse,
        edge_alive_ratio=edge_alive_ratio,
        edge_died=edge_died,
        # Law 10
        eff_rank_W1=eff_rank_W1,
        eff_rank_W2=eff_rank_W2,
        eff_rank_W2W1id=eff_rank_W2W1id,
        w1_frob=w1_frob,
        w2_frob=w2_frob,
    )


def paired_wilcoxon_p(rows: list[dict[str, Any]], key: str, r1: str, r2: str) -> float:
    m1 = {r["shape"]: r[key] for r in rows if r["regime"] == r1}
    m2 = {r["shape"]: r[key] for r in rows if r["regime"] == r2}
    shared = sorted(set(m1.keys()) & set(m2.keys()))
    a = np.array([m1[s] for s in shared], dtype=np.float64)
    b = np.array([m2[s] for s in shared], dtype=np.float64)
    if np.allclose(a, b):
        return 1.0
    try:
        _, p = wilcoxon(a, b)
        return float(p)
    except Exception:
        return 1.0


def build_dashboard(rows: list[dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0b101b",
        "axes.facecolor": "#121a2b",
        "axes.edgecolor": "#2c3c5a",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#23304a",
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=150)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.075, wspace=0.25, hspace=0.34)

    regimes = ["ex1", "ex2", "ex3"]
    reg_labels = ["ex1 (Grow)", "ex2 (Persist)", "ex3 (Regen)"]
    reg_colors = {"ex1": "#f97316", "ex2": "#38bdf8", "ex3": "#34d399"}

    by_reg = {r: [x for x in rows if x["regime"] == r] for r in regimes}
    shared_shapes = sorted({x["shape"] for x in by_reg["ex1"]})

    # ------------------------------------------------------------------
    # Panel 1: Contractive Homeostasis (Empirical Lyapunov rho_emp vs J_id Max Eig)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    for r, lbl in zip(regimes, reg_labels):
        xs = [x["j_max_eig"] for x in by_reg[r]]
        ys = [x["rho_emp"] for x in by_reg[r]]
        ax.scatter(xs, ys, s=68, alpha=0.9, color=reg_colors[r], edgecolors="#0b101b", linewidth=0.7, label=lbl, zorder=4)
    ax.axhline(1.0, color="#ef4444", linestyle="--", linewidth=1.3, alpha=0.85, label=r"Instability ($\rho_{\mathrm{emp}}=1$)")
    ax.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.1, alpha=0.7)
    ax.set_title("Law 3: Contractive Homeostasis (31 Models)", fontsize=11, fontweight="bold", color="#f8fafc", pad=8)
    ax.set_xlabel(r"Mean Reaction Jacobian $\max\,\mathrm{Re}(\lambda(J_{\mathrm{id}}))$")
    ax.set_ylabel(r"Empirical Lyapunov Rate $\rho_{\mathrm{emp}}$ (40-step CRN)")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel 2: Asynchronous Causal-Order Invariance (fire_rate sweep)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    fr_keys = ["inv_seed_rmse", "inv_fr025_rmse", "inv_fr075_rmse", "inv_fr100_rmse"]
    fr_lbls = ["Diff RNG\n(p=0.50)", "p=0.25\n(300 st)", "p=0.75\n(100 st)", "Sync p=1.0\n(75 st)"]
    x_pos = np.arange(len(fr_keys))
    w = 0.25
    for i, (r, lbl) in enumerate(zip(regimes, reg_labels)):
        means = [float(np.mean([row[k] for row in by_reg[r]])) for k in fr_keys]
        stds = [float(np.std([row[k] for row in by_reg[r]])) for k in fr_keys]
        bars = ax.bar(x_pos + (i - 1) * w, means, width=w, color=reg_colors[r], alpha=0.9, label=lbl, yerr=stds,
                      error_kw=dict(ecolor="#94a3b8", lw=0.9, capsize=2.5))
    ax.set_xticks(x_pos)
    ax.set_xticklabels(fr_lbls, fontsize=8.5)
    ax.set_ylabel("RGBA RMSE vs Baseline (p=0.50)")
    ax.set_title("Law 4: Clock-Free Causal-Order Invariance", fontsize=11, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel 3: Hidden-Blueprint vs Visible-Readout & Coordinate Unfolding
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    m_keys = ["lin_xy_r2", "knn_xy_r2", "knn_rgba_xy_r2"]
    m_lbls = ["Linear (x,y) R²\nfrom Hidden H", "5-NN (x,y) R²\nfrom Hidden H", "5-NN (x,y) R²\nfrom RGBA only"]
    x_pos = np.arange(len(m_keys))
    for i, (r, lbl) in enumerate(zip(regimes, reg_labels)):
        means = [float(np.mean([row[k] for row in by_reg[r]])) for k in m_keys]
        stds = [float(np.std([row[k] for row in by_reg[r]])) for k in m_keys]
        ax.bar(x_pos + (i - 1) * w, means, width=w, color=reg_colors[r], alpha=0.9, label=lbl, yerr=stds,
               error_kw=dict(ecolor="#94a3b8", lw=0.9, capsize=2.5))
    ax.set_xticks(x_pos)
    ax.set_xticklabels(m_lbls, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Body-Frame Coordinate R²")
    ax.set_title("Law 2: Morphogen Blueprint Unfolding", fontsize=11, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="y", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel 4: Wound-Triggered Spatial Sparsity (||ds|| Surge & Taper Suppression, all 11 ex3)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ex3_rows = sorted(by_reg["ex3"], key=lambda d: d["wound_surge_ratio"], reverse=True)
    shapes_ex3 = [d["shape"] for d in ex3_rows]
    surges = [d["wound_surge_ratio"] for d in ex3_rows]
    y_idx = np.arange(len(shapes_ex3))
    bars = ax.barh(y_idx, surges, color="#34d399", alpha=0.88, edgecolor="#0b101b", height=0.68)
    ax.axvline(1.0, color="#ef4444", linestyle="--", linewidth=1.2, alpha=0.85, label="Uniform (1.0x)")
    for yi, val in zip(y_idx, surges):
        ax.text(val + 0.08, yi, f"{val:.2f}x", va="center", ha="left", fontsize=8, color="#e2e8f0")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(shapes_ex3, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(surges) * 1.22)
    ax.set_xlabel(r"Wound-Margin / Intact-Interior $\|\Delta s\|$ Surge Ratio")
    ax.set_title("Law 6: Wound-Triggered Spatial Sparsity (ex3)", fontsize=11, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="x", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel 5: Activator-Inhibitor Growth Brakes (Cancer-on-KO, ex2 vs ex3)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ex3_br = sorted(by_reg["ex3"], key=lambda d: d["max_brake_ratio"], reverse=True)
    sh_br = [d["shape"] for d in ex3_br]
    ex2_map = {d["shape"]: d["max_brake_ratio"] for d in by_reg["ex2"]}
    y_idx = np.arange(len(sh_br))
    vals_ex3 = [d["max_brake_ratio"] for d in ex3_br]
    vals_ex2 = [ex2_map.get(s, 0.0) for s in sh_br]
    ax.barh(y_idx - 0.17, vals_ex3, height=0.34, color="#34d399", alpha=0.92, label="ex3 (Regen)")
    ax.barh(y_idx + 0.17, vals_ex2, height=0.34, color="#38bdf8", alpha=0.85, label="ex2 (Persist)")
    ax.axvline(1.5, color="#facc15", linestyle="--", linewidth=1.2, alpha=0.9, label="Cancer (>1.5x)")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(sh_br, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Max Single-Channel Knockout Area Ratio (KO / Base)")
    ax.set_title("Law 8: Activator-Inhibitor Growth Brakes", fontsize=11, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="x", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel 6: Selective Wound-Alarm Neuron Ablation & Core vs Edge Totipotency (all 11 ex3)
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    cats = [
        "Maint\n(Base)", "Maint\n(-10 Alarm)", "Heal\n(Base)", "Heal\n(-10 Alarm)",
        "1-Core Cell\nRegrow Area", "1-Edge Cell\nRegrow Area",
    ]
    ex3_all = by_reg["ex3"]
    vals = [
        float(np.mean([d["alarm_base_maint_rmse"] for d in ex3_all])),
        float(np.mean([d["alarm_maint_rmse"] for d in ex3_all])),
        float(np.mean([d["heal_rmse"] for d in ex3_all])),
        float(np.mean([d["alarm_heal_rmse"] for d in ex3_all])),
        float(np.mean([d["core_alive_ratio"] for d in ex3_all])),
        float(np.mean([d["edge_alive_ratio"] for d in ex3_all])),
    ]
    errs = [
        float(np.std([d["alarm_base_maint_rmse"] for d in ex3_all])),
        float(np.std([d["alarm_maint_rmse"] for d in ex3_all])),
        float(np.std([d["heal_rmse"] for d in ex3_all])),
        float(np.std([d["alarm_heal_rmse"] for d in ex3_all])),
        float(np.std([d["core_alive_ratio"] for d in ex3_all])),
        float(np.std([d["edge_alive_ratio"] for d in ex3_all])),
    ]
    bar_cols = ["#38bdf8", "#f59e0b", "#34d399", "#ef4444", "#a78bfa", "#64748b"]
    xp = np.arange(len(cats))
    ax.bar(xp, vals, color=bar_cols, alpha=0.9, yerr=errs, error_kw=dict(ecolor="#cbd5e1", lw=1.0, capsize=3))
    for xi, v in zip(xp, vals):
        ax.text(xi, v + errs[xi] + 0.025, f"{v:.3f}" if xi < 4 else f"{v:.2f}x", ha="center", va="bottom", fontsize=8, color="#f8fafc")
    ax.axvline(3.5, color="#475569", linestyle="--", linewidth=1.1)
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.22)
    ax.set_ylabel("RGBA RMSE (left)  |  Area Ratio (right)")
    ax.set_title("Laws 7 & 9: Alarm Subcircuits & Stem Totipotency", fontsize=11, fontweight="bold", color="#f8fafc", pad=8)
    ax.grid(True, axis="y", alpha=0.45)

    fig.suptitle(
        "Paper 1 — Complete Mechanistic Audit of All 31 Pretrained Distill Growing NCAs (ex1 / ex2 / ex3)",
        fontsize=14.5, fontweight="bold", color="#f8fafc", y=0.965,
    )
    fig.text(
        0.5, 0.927,
        "10 Quantitative Laws of Morphogenesis, Contractive Homeostasis, Clock-Free Invariance & Wound-Triggered Sparsity  (Credit: Mordvintsev et al., Distill 2020)",
        ha="center", fontsize=10, color="#94a3b8",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        val = min(prev, p_values[idx] * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def main() -> None:
    t0 = time.perf_counter()
    max_diff = verify_fast_step_exact()
    print(f"[Verify] Vectorized fast_step max abs diff vs NCAModel.step (40 steps): {max_diff:.2e}")
    assert max_diff < 1e-4, f"fast_step diverged: {max_diff}"

    manifest = json.loads((ROOT / "data/models/manifest.json").read_text())
    n_workers = min(len(manifest), max(1, (os.cpu_count() or 4) // 2))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows: list[dict[str, Any]] = list(ex.map(audit_single_model, manifest))
    for r in rows:
        print(
            f"[{r['regime']}_{r['shape']:<10}] alive={r['n_alive']:4d} | pers={r['persist_rmse']:.3f} "
            f"heal={r['heal_rmse']:.3f} | rho_emp={r['rho_emp']:.4f} J_max={r['j_max_eig']:+.3f} "
            f"F_rho1={r['fourier_rho_sync']:.3f} | knnCV={r['knn_xy_r2']:.3f} | rot90={r['rmse_rot90']:.3f}"
        )

    # Aggregate statistics per regime (10 shared shapes for ex1/ex2/ex3, plus all 11 ex3)
    shared = sorted({r["shape"] for r in rows if r["regime"] == "ex1"})
    by_reg_shared = {
        reg: [r for r in rows if r["regime"] == reg and r["shape"] in shared]
        for reg in ("ex1", "ex2", "ex3")
    }
    ex3_all = [r for r in rows if r["regime"] == "ex3"]
    ex2_all = [r for r in rows if r["regime"] == "ex2"]

    headline_metrics = [
        ("Persist RMSE (t150->300)", "persist_rmse"),
        ("Area Drift Ratio (t150->300)", "area_drift_ratio"),
        ("Half-Cut Heal RMSE", "heal_rmse"),
        ("Law 1: W1 Sobel Energy Frac", "sobel_frac"),
        ("Law 1: Sobel/Id Per-Ch Ratio", "sobel_per_ch_ratio"),
        ("Law 1: Directional Isotropy", "isotropy"),
        ("Law 1: Hidden/RGBA Sobel Read", "hidden_vs_rgba_sobel"),
        ("Law 1: 90-deg Rotation RMSE", "rmse_rot90"),
        ("Law 2: Wipe-RGB Recovery RMSE", "wipe_rgb_rmse"),
        ("Law 2: Wipe-H Damage RMSE", "wipe_h_rmse"),
        ("Law 2: 5-Fold CV Lin (x,y) R^2", "lin_xy_r2"),
        ("Law 2: 5-Fold CV 5-NN (x,y) R^2", "knn_xy_r2"),
        ("Law 2: 5-Fold CV 5-NN RGBA R^2", "knn_rgba_xy_r2"),
        ("Law 2: Hidden PCA 90% Dims", "pca90_dims"),
        ("Law 2: Hidden EffRank", "eff_rank_H"),
        ("Law 3: J_id Median Diag", "j_diag_med"),
        ("Law 3: J_id(mean) Max Real Eig", "j_max_eig"),
        ("Law 3: Per-Pix Mean Max Re Eig", "mean_pix_max_eig"),
        ("Law 3: Frac Pix Re(lam)<=0", "frac_pix_stable"),
        ("Law 3: Frac Pix |1+lam|<1", "frac_pix_disc_stable_p1"),
        ("Law 3: Frac Pix |1+0.5lam|<1", "frac_pix_disc_stable_p05"),
        ("Law 3: Fourier Max Re Eig", "fourier_max_re_eig"),
        ("Law 3: Fourier Rho (alpha=1)", "fourier_rho_sync"),
        ("Law 3: Fourier Rho (alpha=0.5)", "fourier_rho_half"),
        ("Law 3: Empirical Contraction rho", "rho_emp"),
        ("Law 3: 40-Step Perturb Decay", "decay_ratio_40"),
        ("Law 4: Async Schedule Inv RMSE", "inv_async_mean_rmse"),
        ("Law 4: Sync (p=1.0) vs Async RMSE", "inv_fr100_rmse"),
        ("Law 5: Interior/Boundary ||H||", "taper_ratio"),
        ("Law 5: Cut/Nat-Boundary ||H||", "cut_vs_nat_h_ratio"),
        ("Law 5: Taper-Ablation Suppress %", "taper_suppress_pct"),
        ("Law 6: Wound/Intact ||ds|| Surge", "wound_surge_ratio"),
        ("Law 6: Spatial ||ds|| Gini (Wound)", "ds_gini_wound"),
        ("Law 6: Quiet Intact Frac (<25%)", "quiet_intact_frac"),
        ("Law 7: Wound-Alarm Neurons (>2x)", "n_wound_alarm"),
        ("Law 9: 1-Core Cell Regrow Ratio", "core_alive_ratio"),
        ("Law 9: 1-Edge Cell Regrow Ratio", "edge_alive_ratio"),
        ("Law 10: W1 Effective Rank", "eff_rank_W1"),
        ("Law 10: W2 Effective Rank", "eff_rank_W2"),
    ]

    raw_p12 = [paired_wilcoxon_p(rows, key, "ex1", "ex2") for _, key in headline_metrics]
    raw_p23 = [paired_wilcoxon_p(rows, key, "ex2", "ex3") for _, key in headline_metrics]
    q12 = benjamini_hochberg(raw_p12)
    q23 = benjamini_hochberg(raw_p23)

    print("\n" + "=" * 120)
    print("PAIRED REGIME COMPARISON (10 Shared Shapes: mean +/- std, Wilcoxon p & BH-FDR q)")
    print("=" * 120)
    print(f"{'Metric':<35} | {'ex1 (Grow)':>14} | {'ex2 (Persist)':>14} | {'ex3 (Regen)':>14} | {'p/q(1v2)':>15} | {'p/q(2v3)':>15}")
    print("-" * 120)
    summary_table = {}
    for idx_m, (label, key) in enumerate(headline_metrics):
        s1 = [r[key] for r in by_reg_shared["ex1"]]
        s2 = [r[key] for r in by_reg_shared["ex2"]]
        s3 = [r[key] for r in by_reg_shared["ex3"]]
        p12, p23 = raw_p12[idx_m], raw_p23[idx_m]
        print(
            f"{label:<35} | {np.mean(s1):6.3f}+/-{np.std(s1):5.3f} | "
            f"{np.mean(s2):6.3f}+/-{np.std(s2):5.3f} | "
            f"{np.mean(s3):6.3f}+/-{np.std(s3):5.3f} | {p12:6.4f}/{q12[idx_m]:6.4f} | {p23:6.4f}/{q23[idx_m]:6.4f}"
        )
        summary_table[key] = {
            "label": label,
            "ex1_mean": float(np.mean(s1)), "ex1_std": float(np.std(s1)),
            "ex2_mean": float(np.mean(s2)), "ex2_std": float(np.std(s2)),
            "ex3_mean": float(np.mean(s3)), "ex3_std": float(np.std(s3)),
            "ex3_all11_mean": float(np.mean([r[key] for r in ex3_all])),
            "ex3_all11_std": float(np.std([r[key] for r in ex3_all])),
            "p_ex1_vs_ex2": p12,
            "q_ex1_vs_ex2": q12[idx_m],
            "p_ex2_vs_ex3": p23,
            "q_ex2_vs_ex3": q23[idx_m],
        }

    # Additional crisp aggregate prevalence facts
    prevalence = {
        "n_models_total": len(rows),
        "ex1_count": len(by_reg_shared["ex1"]),
        "ex2_count": len(ex2_all),
        "ex3_count": len(ex3_all),
        "sobel_frac_all31_mean": float(np.mean([r["sobel_frac"] for r in rows])),
        "sobel_frac_all31_min": float(np.min([r["sobel_frac"] for r in rows])),
        "sobel_frac_all31_max": float(np.max([r["sobel_frac"] for r in rows])),
        "sobel_per_ch_ratio_all31_mean": float(np.mean([r["sobel_per_ch_ratio"] for r in rows])),
        "ex3_rot90_beats_rot0_count": int(sum(r["rmse_rot90"] < r["rmse_rot0"] for r in ex3_all)),
        "ex3_rot90_beats_wrong_count": int(sum(r["rmse_rot90"] < r["rmse_rot_wrong"] for r in ex3_all)),
        "ex1_contractive_rho_lt_1": int(sum(r["rho_emp"] < 1.0 for r in by_reg_shared["ex1"])),
        "ex2_contractive_rho_lt_1": int(sum(r["rho_emp"] < 1.0 for r in ex2_all)),
        "ex3_contractive_rho_lt_1": int(sum(r["rho_emp"] < 1.0 for r in ex3_all)),
        "ex2_has_brake_gt_1p5": int(sum(r["max_brake_ratio"] > 1.5 for r in ex2_all)),
        "ex3_has_brake_gt_1p5": int(sum(r["max_brake_ratio"] > 1.5 for r in ex3_all)),
        "ex2_has_prom_lt_0p5": int(sum(r["min_prom_ratio"] < 0.5 for r in ex2_all)),
        "ex3_has_prom_lt_0p5": int(sum(r["min_prom_ratio"] < 0.5 for r in ex3_all)),
        "ex3_taper_suppresses_regrowth": int(sum(r["taper_suppress_pct"] > 0.05 for r in ex3_all)),
        "ex3_wound_surge_gt_1p5": int(sum(r["wound_surge_ratio"] > 1.5 for r in ex3_all)),
        "ex3_alarm_k10_maint_mean": float(np.mean([r["alarm_maint_rmse"] for r in ex3_all])),
        "ex3_alarm_k0_maint_mean": float(np.mean([r["alarm_base_maint_rmse"] for r in ex3_all])),
        "ex3_rand10_maint_mean": float(np.mean([r["rand10_maint_rmse"] for r in ex3_all])),
        "ex3_alarm_k10_heal_mean": float(np.mean([r["alarm_heal_rmse"] for r in ex3_all])),
        "ex3_alarm_k0_heal120_mean": float(np.mean([r["alarm_base_heal_rmse"] for r in ex3_all])),
        "ex3_rand10_heal_mean": float(np.mean([r["rand10_heal_rmse"] for r in ex3_all])),
        "ex3_core_totipotent_gt_0p7": int(sum(r["core_alive_ratio"] > 0.70 for r in ex3_all)),
        "ex3_edge_died_count": int(sum(r["edge_died"] for r in ex3_all)),
        "ex2_core_totipotent_gt_0p7": int(sum(r["core_alive_ratio"] > 0.70 for r in ex2_all)),
        "ex2_edge_died_count": int(sum(r["edge_died"] for r in ex2_all)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    print("\n=== PREVALENCE & UNIVERSALITY COUNTS ===")
    for k, v in prevalence.items():
        print(f"  {k:<36}: {v}")

    out_dir = ROOT / "outputs/foundations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "62_paper1_all_nca_laws_summary.json"
    out_png = out_dir / "62_paper1_all_nca_laws.png"

    out_json.write_text(json.dumps({
        "fast_step_max_diff": max_diff,
        "prevalence": prevalence,
        "summary_table": summary_table,
        "models": rows,
    }, indent=2))
    build_dashboard(rows, out_png)
    print(f"\nSaved {out_json} and {out_png} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
