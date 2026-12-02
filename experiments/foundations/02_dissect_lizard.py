"""Step 2: Deep dissection of a single Growing NCA model (ex3_lizard).

Analyzes:
1. Spatial maps of all 16 channels at steady state and during growth/healing.
2. Linear & nonlinear decoding of spatial coordinates (x, y, r) from hidden channels.
3. PCA / intrinsic dimensionality of hidden states across alive cells.
4. Weight matrix energy split across Identity / Sobel-X / Sobel-Y and per-channel read/write norms.
5. Local PDE Jacobian decomposition (reaction J_id, advection J_dx, J_dy) & fixed-point stability.
6. Hidden neuron (128 ReLU) specialization: steady-state vs. growth-front vs. wound-healing neurons.
"""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.foundations.nca import ALIVE_THRESHOLD, NCAModel, apply_damage_half, make_seed, to_rgb


def run_rollout(model: NCAModel, init_state: np.ndarray, steps: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    states = [init_state.copy()]
    s = init_state.copy()
    for _ in range(steps):
        s = model.step(s, fire_rate=0.5, rng=rng)
        states.append(s.copy())
    return states


def main() -> None:
    out_dir = Path("outputs/foundations")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = NCAModel.from_distill_json("data/models/ex3_lizard.json")

    # 1. Grow to steady state (t=150) and also run a healing rollout after cutting left half
    grow_traj = run_rollout(model, make_seed(72), steps=150, seed=42)
    steady = grow_traj[-1]
    alive = steady[..., 3] > ALIVE_THRESHOLD

    damaged = apply_damage_half(steady, side="left")
    heal_traj = run_rollout(model, damaged, steps=100, seed=99)

    # ---- Plot all 16 channels at steady state ----
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    ch_names = ["R", "G", "B", "A"] + [f"H{i}" for i in range(4, 16)]
    for c in range(16):
        ax = axes[c // 4, c % 4]
        img = steady[..., c]
        vmax = max(float(np.abs(img[alive]).max()), 1e-3)
        im = ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"{ch_names[c]} (max={vmax:.2f})", fontsize=9)
        ax.axis("off")
    plt.suptitle("ex3_lizard: All 16 Channels at Steady State (t=150)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "02_lizard_channels_steady.png", dpi=150)
    plt.close()

    # ---- 2. Spatial coordinate decoding (morphogen analysis) ----
    coords = np.argwhere(alive)  # (N, 2) -> y, x
    y_norm = (coords[:, 0] - coords[:, 0].mean()) / coords[:, 0].std()
    x_norm = (coords[:, 1] - coords[:, 1].mean()) / coords[:, 1].std()
    r_norm = np.sqrt(x_norm**2 + y_norm**2)
    H_alive = steady[alive][:, 4:]  # (N, 12)
    RGBA_alive = steady[alive][:, :4]

    # Single-channel correlations with x, y, r, and linear R^2 with (x, y)
    print("=== Single-Channel Spatial Correlations (alive cells at t=150) ===")
    print(f"{'Ch':>4} {'mean':>7} {'std':>7} {'corr_x':>8} {'corr_y':>8} {'corr_r':>8} {'R2_xy':>8} {'trans_ratio':>12}")
    # Also compute transient activity: max std during growth (t=15..40) vs steady (t=150)
    early_stds = np.mean([grow_traj[t][grow_traj[t][..., 3] > ALIVE_THRESHOLD].std(axis=0) for t in range(15, 45, 5)], axis=0)
    steady_stds = steady[alive].std(axis=0)

    X_xy = np.stack([x_norm, y_norm], axis=1)
    ch_stats = []
    for c in range(16):
        v = steady[alive][:, c]
        cx = float(np.corrcoef(v, x_norm)[0, 1]) if v.std() > 1e-6 else 0.0
        cy = float(np.corrcoef(v, y_norm)[0, 1]) if v.std() > 1e-6 else 0.0
        cr = float(np.corrcoef(v, r_norm)[0, 1]) if v.std() > 1e-6 else 0.0
        reg = Ridge(alpha=1e-4).fit(X_xy, v)
        r2_xy = float(reg.score(X_xy, v))
        tr = float(early_stds[c] / (steady_stds[c] + 1e-6))
        ch_stats.append(dict(ch=c, name=ch_names[c], mean=float(v.mean()), std=float(v.std()),
                             corr_x=cx, corr_y=cy, corr_r=cr, r2_xy=r2_xy, trans_ratio=tr))
        print(f"{ch_names[c]:>4} {v.mean():7.3f} {v.std():7.3f} {cx:8.3f} {cy:8.3f} {cr:8.3f} {r2_xy:8.3f} {tr:12.2f}")

    # Linear decoding of (x, y) from all 12 hidden channels combined
    reg_x = Ridge(alpha=1e-2).fit(H_alive, coords[:, 1])
    reg_y = Ridge(alpha=1e-2).fit(H_alive, coords[:, 0])
    r2_decode_x = float(reg_x.score(H_alive, coords[:, 1]))
    r2_decode_y = float(reg_y.score(H_alive, coords[:, 0]))
    mae_x = float(np.mean(np.abs(reg_x.predict(H_alive) - coords[:, 1])))
    mae_y = float(np.mean(np.abs(reg_y.predict(H_alive) - coords[:, 0])))
    print(f"\nLinear coordinate decoding from 12 hidden channels:")
    print(f"  x: R^2 = {r2_decode_x:.4f}, MAE = {mae_x:.2f} px")
    print(f"  y: R^2 = {r2_decode_y:.4f}, MAE = {mae_y:.2f} px")

    # Also test decoding RGBA from hidden channels alone vs from (x, y) alone
    reg_rgba_from_h = Ridge(alpha=1e-2).fit(H_alive, RGBA_alive)
    print(f"  Linear RGBA decoded from hidden H: R^2 = {reg_rgba_from_h.score(H_alive, RGBA_alive):.4f}")

    # ---- 3. PCA of hidden channels ----
    pca = PCA().fit(H_alive)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    print("\nPCA of 12 hidden channels (cumulative explained variance):")
    print("  " + ", ".join(f"PC{i+1}:{v:.3f}" for i, v in enumerate(cum_var[:8])))

    # ---- 4. Weight matrix structure ----
    W1 = model.w1  # (48, 128) = [id(0:16), dx(16:32), dy(32:48)]
    W2 = model.w2  # (128, 16)
    e_id = float(np.sum(W1[0:16] ** 2))
    e_dx = float(np.sum(W1[16:32] ** 2))
    e_dy = float(np.sum(W1[32:48] ** 2))
    e_tot = e_id + e_dx + e_dy
    print(f"\nW1 squared-weight energy split: Identity={e_id/e_tot:.1%}, Sobel-X={e_dx/e_tot:.1%}, Sobel-Y={e_dy/e_tot:.1%}")
    print(f"W1 Frobenius={np.linalg.norm(W1):.3f}, b1 norm={np.linalg.norm(model.b1):.3f}")
    print(f"W2 Frobenius={np.linalg.norm(W2):.3f}, b2 norm={np.linalg.norm(model.b2):.3f}")

    # Per-channel read norm (id, dx, dy) and write norm (W2)
    read_id = np.linalg.norm(W1[0:16], axis=1)
    read_dx = np.linalg.norm(W1[16:32], axis=1)
    read_dy = np.linalg.norm(W1[32:48], axis=1)
    write_n = np.linalg.norm(W2, axis=0)
    print("\nPer-channel Weight Norms (Read ID / DX / DY vs Write W2):")
    for c in range(16):
        print(f"  {ch_names[c]:>4}: read_id={read_id[c]:.2f}, read_dx={read_dx[c]:.2f}, read_dy={read_dy[c]:.2f}, write={write_n[c]:.2f}")

    # ---- 5. Local PDE Jacobian at steady state (interior vs boundary) ----
    det_steady = model.forward_details(steady)
    # Active mask of neurons at each pixel: (H, W, 128)
    act_mask = (det_steady["pre_hidden"] > 0).astype(np.float32)
    ds_norm_steady = np.linalg.norm(det_steady["ds"][alive], axis=-1)
    print(f"\nSteady-state ||ds|| on alive cells: mean={ds_norm_steady.mean():.4f}, median={np.median(ds_norm_steady):.4f}, max={ds_norm_steady.max():.4f}")

    # Compute average Jacobian J_id, J_dx, J_dy over alive cells
    mean_act = act_mask[alive].mean(axis=0)  # (128,)
    J_mean = model.w2.T @ np.diag(mean_act) @ model.w1.T  # (16, 48)
    J_id = J_mean[:, 0:16]
    J_dx = J_mean[:, 16:32]
    J_dy = J_mean[:, 32:48]
    eigs_id = np.linalg.eigvals(J_id)
    print(f"Mean J_id diag (self-damping) min={np.diag(J_id).min():.3f}, median={np.median(np.diag(J_id)):.3f}, max={np.diag(J_id).max():.3f}")
    print(f"Mean J_id eigenvalues real parts: min={eigs_id.real.min():.3f}, max={eigs_id.real.max():.3f} (num > 0: {(eigs_id.real > 0).sum()}/16)")

    # Check per-pixel local stability: max real eigenvalue of J_id(y,x)
    # Sample 100 alive pixels
    sample_idx = np.linspace(0, len(coords) - 1, min(100, len(coords)), dtype=int)
    max_eigs = []
    for idx in sample_idx:
        y, x = coords[idx]
        m = act_mask[y, x]
        Jloc = (model.w2.T * m[None, :]) @ model.w1[:16].T
        max_eigs.append(np.linalg.eigvals(Jloc).real.max())
    max_eigs = np.array(max_eigs)
    print(f"Per-pixel J_id max real eig: median={np.median(max_eigs):.3f}, frac<=0={(max_eigs<=0).mean():.1%}")

    # ---- 6. Neuron specialization: steady vs growth vs wound-healing ----
    # Measure mean activation of each of the 128 neurons in:
    # (a) Steady state alive cells
    # (b) Early growth alive cells (t=10..35)
    # (c) Wound frontier cells during healing (heal t=5..25, cells near cut x_mid)
    h_steady = det_steady["hidden"][alive].mean(axis=0)  # (128,)
    h_steady_freq = (det_steady["hidden"][alive] > 0).mean(axis=0)

    grow_h_list = []
    for t in [5, 10, 15, 20, 25, 35]:
        st = grow_traj[t]
        am = st[..., 3] > ALIVE_THRESHOLD
        grow_h_list.append(model.forward_details(st)["hidden"][am].mean(axis=0))
    h_grow = np.mean(grow_h_list, axis=0)

    # Wound cells: cells that were zeroed by left-half damage AND are alive/frontier during healing
    x_mid = int(np.round(coords[:, 1].mean()))
    wound_h_list = []
    for t in [2, 5, 10, 15, 20, 30]:
        st = heal_traj[t]
        # Frontier: alive cells in the left half or within 3px of cut
        am = (st[..., 3] > ALIVE_THRESHOLD) & (np.arange(72)[None, :] <= x_mid + 2)
        if am.any():
            wound_h_list.append(model.forward_details(st)["hidden"][am].mean(axis=0))
    h_wound = np.mean(wound_h_list, axis=0)

    dead_neurons = int(((h_steady < 1e-4) & (h_grow < 1e-4) & (h_wound < 1e-4)).sum())
    wound_boost = (h_wound + 1e-3) / (h_steady + 1e-3)
    grow_boost = (h_grow + 1e-3) / (h_steady + 1e-3)
    top_wound_neurons = np.argsort(wound_boost)[::-1][:10]
    top_steady_neurons = np.argsort(h_steady)[::-1][:10]

    print(f"\n=== 128 Hidden ReLU Neurons ===")
    print(f"Always-dead neurons: {dead_neurons}/128")
    print(f"Neurons active (>10% alive pixels) in steady state: {(h_steady_freq > 0.1).sum()}/128")
    print(f"Neurons >2x more active at wound frontier than steady: {(wound_boost > 2.0).sum()}/128")
    print(f"Top 10 wound-boosted neurons: {top_wound_neurons.tolist()}")
    for n in top_wound_neurons[:6]:
        # Check which perception band drives this neuron most, and which output channels it drives (especially alpha=ch3)
        w_in = model.w1[:, n]
        w_out = model.w2[n, :]
        id_e = float(np.linalg.norm(w_in[:16]))
        dx_e = float(np.linalg.norm(w_in[16:32]))
        dy_e = float(np.linalg.norm(w_in[32:48]))
        print(f"  Neuron {n:3d}: steady={h_steady[n]:.3f}, grow={h_grow[n]:.3f}, wound={h_wound[n]:.3f} "
              f"(boost={wound_boost[n]:.1f}x) | W1(id/dx/dy)=({id_e:.2f}/{dx_e:.2f}/{dy_e:.2f}) | dAlpha={w_out[3]:+.3f}")

    # ---- Plot Summary Figure: Coordinates, PCA, Jacobians, Wound vs Steady Neurons ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # (0,0) Predicted X from hidden channels
    pred_x_img = np.full((72, 72), np.nan)
    pred_x_img[alive] = reg_x.predict(H_alive)
    im0 = axes[0, 0].imshow(pred_x_img, cmap="viridis")
    axes[0, 0].set_title(f"Linear X decoded from H (R²={r2_decode_x:.3f})")
    axes[0, 0].axis("off")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    # (0,1) Predicted Y from hidden channels
    pred_y_img = np.full((72, 72), np.nan)
    pred_y_img[alive] = reg_y.predict(H_alive)
    im1 = axes[0, 1].imshow(pred_y_img, cmap="plasma")
    axes[0, 1].set_title(f"Linear Y decoded from H (R²={r2_decode_y:.3f})")
    axes[0, 1].axis("off")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    # (0,2) Top wound neuron activation map at heal t=10
    top_n = int(top_wound_neurons[0])
    h_heal10 = model.forward_details(heal_traj[10])["hidden"][..., top_n]
    im2 = axes[0, 2].imshow(h_heal10, cmap="magma")
    axes[0, 2].set_title(f"Wound-boosted Neuron #{top_n} at Heal t=10")
    axes[0, 2].axis("off")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    # (1,0) Mean J_id matrix (16x16)
    vlim = float(np.abs(J_id).max())
    im3 = axes[1, 0].imshow(J_id, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    axes[1, 0].set_title("Mean Local Reaction Jacobian J_id (dΔs/ds)")
    axes[1, 0].set_xticks(range(0, 16, 2))
    axes[1, 0].set_yticks(range(0, 16, 2))
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    # (1,1) Mean J_dx matrix (16x16)
    vlim_dx = float(np.abs(J_dx).max())
    im4 = axes[1, 1].imshow(J_dx, cmap="RdBu_r", vmin=-vlim_dx, vmax=vlim_dx)
    axes[1, 1].set_title("Mean Horizontal Advection J_dx (dΔs/d∂x)")
    axes[1, 1].set_xticks(range(0, 16, 2))
    axes[1, 1].set_yticks(range(0, 16, 2))
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    # (1,2) Steady vs Wound neuron scatter
    axes[1, 2].scatter(h_steady, h_wound, s=18, alpha=0.75, c=model.w2[:, 3], cmap="coolwarm", vmin=-0.5, vmax=0.5)
    lim = max(h_steady.max(), h_wound.max()) * 1.05
    axes[1, 2].plot([0, lim], [0, lim], "k--", lw=1, alpha=0.5)
    axes[1, 2].set_xlabel("Steady-state mean activation")
    axes[1, 2].set_ylabel("Wound-frontier mean activation")
    axes[1, 2].set_title("128 Neurons: Steady vs Wound (color=dAlpha)")

    plt.suptitle("ex3_lizard Mechanistic Dissection", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / "02_lizard_dissection.png", dpi=150)
    plt.close()

    # Save JSON summary for later cross-model comparison
    summary = {
        "model": model.name,
        "r2_decode_x": r2_decode_x,
        "r2_decode_y": r2_decode_y,
        "mae_x": mae_x,
        "mae_y": mae_y,
        "pca_cum_var": cum_var.tolist(),
        "w1_energy_split": {"id": e_id / e_tot, "dx": e_dx / e_tot, "dy": e_dy / e_tot},
        "steady_ds_mean": float(ds_norm_steady.mean()),
        "j_id_diag_median": float(np.median(np.diag(J_id))),
        "channel_stats": ch_stats,
    }
    (out_dir / "02_lizard_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved outputs/02_lizard_channels_steady.png, outputs/02_lizard_dissection.png, outputs/02_lizard_summary.json")


if __name__ == "__main__":
    main()
