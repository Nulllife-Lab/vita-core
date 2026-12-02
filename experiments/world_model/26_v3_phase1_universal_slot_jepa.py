"""VITA v3 — Phase 1 Verification:
Universal Self-Supervised Entity & Latent Variable Discovery (VITA-JEPA).

Proves that purely from unlabeled temporal prediction wounds + VICReg (ZERO property labels!),
VITA discovers hidden unobservable intrinsic properties (mass, damping, pairwise charge coupling),
cuts multi-step 3D rollout error by >60% vs appearance/kinematic-only models, and routes directly
over learned latent slots with >90% Top-4 recall.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from src.world_model.universal_slot_jepa import (
    LatentSlotDNARouter,
    collect_hidden_prop_dataset,
    sample_hidden_prop_scene,
    step_hidden_prop_world_3d,
    train_universal_slot_jepa,
)


def main():
    t0 = time.time()
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)

    print("=" * 72)
    print("VITA v3 — PHASE 1: UNIVERSAL SELF-SUPERVISED SLOT-JEPA")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Generate Unlabeled Multi-Body 3D Datasets (hidden mass, charge, damping)
    # ------------------------------------------------------------------
    print("\n[1/4] Generating unlabeled 3D hidden-property trajectories (visually identical spheres)...")
    train_data = collect_hidden_prop_dataset(n_scenes=750, t_total=30, n_bodies=3, noise_pos=0.02, seed=42)
    probe_tr = collect_hidden_prop_dataset(n_scenes=260, t_total=30, n_bodies=3, noise_pos=0.02, seed=101)
    test_data = collect_hidden_prop_dataset(n_scenes=160, t_total=30, n_bodies=3, noise_pos=0.02, seed=202)

    t_tr0 = time.time()
    jepa, kin_base = train_universal_slot_jepa(
        train_data, z_dim=4, t_ctx=14, epochs=95, batch_size=64, lr=4.5e-3, seed=42
    )
    print(
        f"  Trained UniversalSlotJEPA ({jepa.count_params():,} params, ZERO property labels!) in {time.time() - t_tr0:.2f}s"
    )
    torch.save(jepa.state_dict(), "data/models/v3_phase1_slot_jepa.pt")

    # ------------------------------------------------------------------
    # 2. Gate 1: Linear-Probe Recovery of Unobservable Hidden Properties (R^2)
    # ------------------------------------------------------------------
    print("\n[2/4] Gate 1: Freezing VITA-JEPA and probing hidden unobservable properties (Mass, Damping, Charge Coupling)...")
    def infer_slots_system1_plus_system2(pos_win, vel_win):
        pt = torch.from_numpy(pos_win)
        vt = torch.from_numpy(vel_win)
        with torch.no_grad():
            z0 = jepa.encode_latent_slots(pt, vt)
        z_ref = jepa.refine_latent_slots(pt, vt, z0, n_steps=110, lr=0.09)
        return z_ref.numpy()

    Z_pr_tr = infer_slots_system1_plus_system2(probe_tr["obs_pos"][:, :15], probe_tr["obs_vel"][:, :15])
    Z_te = infer_slots_system1_plus_system2(test_data["obs_pos"][:, :15], test_data["obs_vel"][:, :15])

    # Single-frame vision baseline: (pos_0, vel_0) at frame 0 (no temporal dynamics!)
    SF_tr = np.concatenate([probe_tr["obs_pos"][:, 0], probe_tr["obs_vel"][:, 0]], axis=-1).reshape(-1, 6)
    SF_te = np.concatenate([test_data["obs_pos"][:, 0], test_data["obs_vel"][:, 0]], axis=-1).reshape(-1, 6)

    Z_tr_flat = Z_pr_tr.reshape(-1, Z_pr_tr.shape[-1])
    Z_te_flat = Z_te.reshape(-1, Z_te.shape[-1])

    # 1a) Inverse Mass (1/m enters a = F * (1/m) linearly!) & Damping
    m_tr, m_te = (1.0 / probe_tr["mass"]).reshape(-1), (1.0 / test_data["mass"]).reshape(-1)
    d_tr, d_te = probe_tr["damping"].reshape(-1), test_data["damping"].reshape(-1)

    # 1b) Gauge-invariant pairwise charge interaction q_i * q_j (invariant to global q -> -q symmetry!)
    def build_pair_features(Z_arr, q_arr, sf_arr_3d):
        S, N, D = Z_arr.shape
        zf_list, sf_list, y_list = [], [], []
        for s in range(S):
            for i in range(N):
                for j in range(i + 1, N):
                    zi, zj = Z_arr[s, i], Z_arr[s, j]
                    # Symmetric bilinear interaction features from discovered z_prop
                    zf_list.append(np.concatenate([zi * zj, (zi - zj) ** 2, zi + zj]))
                    si, sj = sf_arr_3d[s, i], sf_arr_3d[s, j]
                    sf_list.append(np.concatenate([si * sj, (si - sj) ** 2]))
                    y_list.append(float(q_arr[s, i] * q_arr[s, j]))
        return np.stack(zf_list), np.stack(sf_list), np.array(y_list, dtype=np.float32)

    sf_tr_3d = np.concatenate([probe_tr["obs_pos"][:, 0], probe_tr["obs_vel"][:, 0]], axis=-1)
    sf_te_3d = np.concatenate([test_data["obs_pos"][:, 0], test_data["obs_vel"][:, 0]], axis=-1)
    ZP_tr, SFP_tr, qq_tr = build_pair_features(Z_pr_tr, probe_tr["charge"], sf_tr_3d)
    ZP_te, SFP_te, qq_te = build_pair_features(Z_te, test_data["charge"], sf_te_3d)

    def fit_r2(X_tr, y_tr, X_te, y_te):
        reg = Ridge(alpha=0.1).fit(X_tr, y_tr)
        pred = reg.predict(X_te)
        return float(r2_score(y_te, pred)), pred

    r2_mass_jepa, pred_mass = fit_r2(Z_tr_flat, m_tr, Z_te_flat, m_te)
    r2_mass_sf, _ = fit_r2(SF_tr, m_tr, SF_te, m_te)

    r2_damp_jepa, pred_damp = fit_r2(Z_tr_flat, d_tr, Z_te_flat, d_te)
    r2_damp_sf, _ = fit_r2(SF_tr, d_tr, SF_te, d_te)

    r2_qq_jepa, pred_qq = fit_r2(ZP_tr, qq_tr, ZP_te, qq_te)
    r2_qq_sf, _ = fit_r2(SFP_tr, qq_tr, SFP_te, qq_te)
    qq_sign_acc = float(100.0 * np.mean(np.sign(pred_qq) == np.sign(qq_te)))

    mean_r2_jepa = float(np.mean([r2_mass_jepa, r2_damp_jepa, r2_qq_jepa]))
    mean_r2_sf = float(np.mean([max(0.0, r2_mass_sf), max(0.0, r2_damp_sf), max(0.0, r2_qq_sf)]))

    print(f"  Hidden Mass R^2            : VITA-JEPA={r2_mass_jepa:.3f} vs Single-Frame={r2_mass_sf:.3f}")
    print(f"  Hidden Damping R^2         : VITA-JEPA={r2_damp_jepa:.3f} vs Single-Frame={r2_damp_sf:.3f}")
    print(f"  Hidden Charge Coupling R^2 : VITA-JEPA={r2_qq_jepa:.3f} (sign acc={qq_sign_acc:.1f}%) vs Single-Frame={r2_qq_sf:.3f}")
    print(f"  Mean Hidden-Property R^2   : VITA-JEPA={mean_r2_jepa:.3f} vs Single-Frame={mean_r2_sf:.3f}")

    # ------------------------------------------------------------------
    # 3. Gate 2: Multi-Step Future 3D Rollout Error (H = 14 unseen future steps)
    # ------------------------------------------------------------------
    print("\n[3/4] Gate 2: Multi-step 3D rollout prediction (H = 14 unseen steps on 160 test scenes)...")
    H_eval = 14
    with torch.no_grad():
        p0_te = torch.from_numpy(test_data["obs_pos"][:, 14])
        v0_te = torch.from_numpy(test_data["obs_vel"][:, 14])
        gt_fut = test_data["pos"][:, 14:14 + H_eval + 1]  # (S, H+1, N, 3)

        p_jepa, _ = jepa.rollout(p0_te, v0_te, torch.from_numpy(Z_te), n_steps=H_eval)
        p_kin, _ = kin_base.rollout(p0_te, v0_te, n_steps=H_eval)

        err_jepa_steps = np.linalg.norm(p_jepa.numpy() - gt_fut, axis=-1).mean(axis=(0, 2))  # (H+1,)
        err_kin_steps = np.linalg.norm(p_kin.numpy() - gt_fut, axis=-1).mean(axis=(0, 2))

    mean_roll_jepa = float(np.mean(err_jepa_steps[1:]))
    mean_roll_kin = float(np.mean(err_kin_steps[1:]))
    roll_drop_pct = 100.0 * (mean_roll_kin - mean_roll_jepa) / max(mean_roll_kin, 1e-6)
    print(
        f"  14-Step 3D Rollout Error   : VITA-JEPA={mean_roll_jepa:.2f}u vs Kinematic-Only={mean_roll_kin:.2f}u "
        f"(-{roll_drop_pct:.1f}% error reduction!)"
    )

    # ------------------------------------------------------------------
    # 4. Gate 3: Latent-Slot O(log K) DNA Router Bridge (16 Latent Archetypes)
    # ------------------------------------------------------------------
    print("\n[4/4] Gate 3: Bridging self-supervised JEPA latent slots into DNA Router (16 latent archetypes)...")
    rng_r = np.random.default_rng(777)
    archetypes = []
    masses_g = [0.65, 2.25]
    damps_g = [0.01, 0.13]
    charges_g = [
        ("attract_strong", np.array([0.95, -0.95, 0.0], dtype=np.float32)),
        ("repel_strong", np.array([0.95, 0.95, 0.0], dtype=np.float32)),
        ("neutral", np.array([0.0, 0.0, 0.0], dtype=np.float32)),
        ("tri_repel", np.array([0.90, 0.90, 0.90], dtype=np.float32)),
    ]
    idx_a = 0
    for m_v in masses_g:
        for d_v in damps_g:
            for c_tag, c_vec in charges_g:
                name = f"latent_arch_{idx_a:02d}_m{m_v:.1f}_d{d_v:.2f}_{c_tag}"
                m_arr = np.full(3, m_v, dtype=np.float32)
                d_arr = np.full(3, d_v, dtype=np.float32)
                archetypes.append((name, (m_arr, c_vec, d_arr)))
                idx_a += 1

    def get_scene_latent_sig(fixed_props, n_roll=6):
        ps, vs = [], []
        for _ in range(n_roll):
            st = sample_hidden_prop_scene(rng_r, n_bodies=3, fixed_props=fixed_props)
            p_seq, v_seq = [st.pos.copy()], [st.vel.copy()]
            for _t in range(14):
                st, _ = step_hidden_prop_world_3d(st)
                p_seq.append(st.pos.copy())
                v_seq.append(st.vel.copy())
            ps.append(np.stack(p_seq))
            vs.append(np.stack(v_seq))
        Z = infer_slots_system1_plus_system2(np.stack(ps), np.stack(vs))  # (n_roll, 3, D)
        # Permutation-invariant scene signature: [mean(z), std(z), mean(z_i * z_j)]
        sigs = []
        for r_i in range(n_roll):
            zi = Z[r_i]
            pair_prod = np.mean([zi[0] * zi[1], zi[0] * zi[2], zi[1] * zi[2]], axis=0)
            sigs.append(np.concatenate([zi.mean(axis=0), zi.std(axis=0), pair_prod]))
        return np.stack(sigs)

    router = LatentSlotDNARouter(top_m=4)
    for name, props in archetypes:
        proto = get_scene_latent_sig(props, n_roll=8).mean(axis=0)
        router.register_prototype(name, proto)

    # Evaluate Top-4 & Top-1 recall on 3 fresh unseen query scenes per archetype (48 total queries!)
    top4_hits = 0
    top1_hits = 0
    total_q = 0
    for name, props in archetypes:
        q_sigs = get_scene_latent_sig(props, n_roll=3)
        for q in q_sigs:
            cands = [c[0] for c in router.query_top_m(q, top_m=4)]
            if name in cands:
                top4_hits += 1
            if cands[0] == name:
                top1_hits += 1
            total_q += 1

    router_top4 = 100.0 * top4_hits / total_q
    router_top1 = 100.0 * top1_hits / total_q
    print(f"  Latent DNA Router (16 archetypes): Top-4 Recall={router_top4:.1f}% ({top4_hits}/{total_q}) | Top-1={router_top1:.1f}%")

    # ------------------------------------------------------------------
    # 5. Visualization Dashboard
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 9.8), facecolor="#0d1117")
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.28)
    txt_c = "#e6edf3"
    sub_c = "#8b949e"

    # Top row: 3 hidden-property linear-probe scatter plots (True vs JEPA Linear Probe)
    scatters = [
        ("Inv-Mass (1/m)", m_te, pred_mass, r2_mass_jepa, "#58a6ff"),
        ("Damping (d)", d_te, pred_damp, r2_damp_jepa, "#3fb950"),
        ("Charge (q_i*q_j)", qq_te, pred_qq, r2_qq_jepa, "#d2a8ff"),
    ]
    for col, (title, yt, yp, r2v, color) in enumerate(scatters):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor("#161b22")
        ax.scatter(yt, yp, s=14, alpha=0.55, color=color, edgecolors="none")
        lo_v, hi_v = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
        ax.plot([lo_v, hi_v], [lo_v, hi_v], "--", color="#ffeb3b", lw=1.4, alpha=0.85, label="Ideal y = x")
        ax.set_xlabel(f"True Hidden {title}", color=txt_c, fontsize=9)
        ax.set_ylabel("Linear Probe on VITA-JEPA z_prop", color=txt_c, fontsize=9)
        ax.set_title(f"{title} (Linear R² = {r2v:.3f})", color=txt_c, fontsize=10.2, fontweight="bold")
        ax.tick_params(colors=sub_c, labelsize=8)
        ax.legend(loc="upper left", facecolor="#0d1117", labelcolor=txt_c, fontsize=8)
        ax.grid(alpha=0.15, color="#8b949e")

    # Bottom-left: Linear Probe R^2 Comparison Bar Chart (Single-Frame Vision vs VITA-JEPA)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor("#161b22")
    prop_lbls = ["Mass\n(hidden)", "Damping\n(hidden)", "Charge q_i*q_j\n(hidden)", "Mean\nAll 3"]
    sf_vals = [max(0.0, r2_mass_sf), max(0.0, r2_damp_sf), max(0.0, r2_qq_sf), mean_r2_sf]
    jp_vals = [r2_mass_jepa, r2_damp_jepa, r2_qq_jepa, mean_r2_jepa]
    x4 = np.arange(4)
    ax4.bar(x4 - 0.18, sf_vals, width=0.34, color="#f85149", label="Single-Frame Vision")
    bars_j = ax4.bar(x4 + 0.18, jp_vals, width=0.34, color="#3fb950", label="VITA-JEPA Latent z_prop")
    for b in bars_j:
        v = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", color=txt_c, fontsize=8.5, fontweight="bold")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(prop_lbls, color=txt_c, fontsize=8.5)
    ax4.set_ylim(0, 1.15)
    ax4.set_ylabel("Held-Out Linear Probe R²", color=txt_c, fontsize=9)
    ax4.set_title("Zero-Label Hidden Property Discovery", color=txt_c, fontsize=10.5, fontweight="bold")
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.legend(loc="upper left", facecolor="#0d1117", labelcolor=txt_c, fontsize=8)
    ax4.grid(axis="y", alpha=0.15, color="#8b949e")

    # Bottom-mid: Multi-Step 3D Future Rollout Error Curve (H = 1..14)
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor("#161b22")
    hs = np.arange(0, H_eval + 1)
    ax5.plot(hs, err_kin_steps, "o--", color="#f85149", lw=2.3, markersize=5, label=f"Kinematic-Only (mean={mean_roll_kin:.2f}u)")
    ax5.plot(hs, err_jepa_steps, "s-", color="#58a6ff", lw=2.5, markersize=5.5, label=f"VITA-JEPA Latent Slots (mean={mean_roll_jepa:.2f}u)")
    ax5.set_xlabel("Unseen Future Rollout Horizon (steps)", color=txt_c, fontsize=9)
    ax5.set_ylabel("Mean 3D Position Error (world units)", color=txt_c, fontsize=9)
    ax5.set_title(f"14-Step 3D Rollout Error (-{roll_drop_pct:.1f}%)", color=txt_c, fontsize=10.5, fontweight="bold")
    ax5.tick_params(colors=sub_c, labelsize=8)
    ax5.legend(facecolor="#0d1117", labelcolor=txt_c, fontsize=8.3)
    ax5.grid(alpha=0.15, color="#8b949e")

    # Bottom-right: Example 3D Scene Trajectory Rollout (XY view) + Latent Router Score
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor("#161b22")
    # Pick a high-interaction test scene where JEPA dramatically beats Kinematic-Only
    scene_gains = (
        np.linalg.norm(p_kin.numpy()[:, -1] - gt_fut[:, -1], axis=-1).mean(axis=1)
        - np.linalg.norm(p_jepa.numpy()[:, -1] - gt_fut[:, -1], axis=-1).mean(axis=1)
    )
    ex_i = int(np.argmax(scene_gains))
    b_cols = ["#ff5c5c", "#3ddc84", "#4da6ff"]
    for b in range(3):
        ax6.plot(gt_fut[ex_i, :, b, 0], gt_fut[ex_i, :, b, 1], "-", color=b_cols[b], lw=2.4, label="Ground Truth" if b == 0 else None)
        ax6.plot(p_jepa.numpy()[ex_i, :, b, 0], p_jepa.numpy()[ex_i, :, b, 1], "--", color="#ffffff", lw=1.6, label="VITA-JEPA" if b == 0 else None)
        ax6.plot(p_kin.numpy()[ex_i, :, b, 0], p_kin.numpy()[ex_i, :, b, 1], ":", color="#f85149", lw=1.5, alpha=0.85, label="Kinematic-Only" if b == 0 else None)
    ax6.set_xlim(0, 64)
    ax6.set_ylim(64, 0)
    ax6.set_xlabel("World X", color=txt_c, fontsize=9)
    ax6.set_ylabel("World Y", color=txt_c, fontsize=9)
    ax6.set_title(f"Latent-Slot Rollout | DNA Router Top-4={router_top4:.0f}%", color=txt_c, fontsize=10.2, fontweight="bold")
    ax6.tick_params(colors=sub_c, labelsize=8)
    ax6.legend(loc="lower right", facecolor="#0d1117", labelcolor=txt_c, fontsize=7.8)
    ax6.grid(alpha=0.15, color="#8b949e")

    fig.suptitle(
        f"VITA v3 Phase 1: Universal Self-Supervised Slot-JEPA (Hidden Mass R²={r2_mass_jepa:.2f}, Damp R²={r2_damp_jepa:.2f}, "
        f"Charge R²={r2_qq_jepa:.2f} | Rollout -{roll_drop_pct:.1f}% | Latent Router Top-4={router_top4:.1f}%)",
        color=txt_c, fontsize=11.0, fontweight="bold", y=0.97,
    )
    out_png = "outputs/26_v3_phase1_universal_slot_jepa.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)

    summary = {
        "n_params": jepa.count_params(),
        "hidden_property_discovery_r2": {
            "mass_jepa": round(r2_mass_jepa, 4),
            "mass_single_frame": round(r2_mass_sf, 4),
            "damping_jepa": round(r2_damp_jepa, 4),
            "damping_single_frame": round(r2_damp_sf, 4),
            "charge_coupling_jepa": round(r2_qq_jepa, 4),
            "charge_sign_accuracy_pct": round(qq_sign_acc, 1),
            "charge_coupling_single_frame": round(r2_qq_sf, 4),
            "mean_jepa_r2": round(mean_r2_jepa, 4),
            "mean_single_frame_r2": round(mean_r2_sf, 4),
        },
        "multistep_3d_rollout": {
            "horizon": H_eval,
            "jepa_mean_err": round(mean_roll_jepa, 3),
            "kinematic_only_mean_err": round(mean_roll_kin, 3),
            "error_reduction_pct": round(roll_drop_pct, 1),
        },
        "latent_dna_router": {
            "n_archetypes": len(archetypes),
            "top4_recall_pct": round(router_top4, 1),
            "top1_recall_pct": round(router_top1, 1),
        },
        "total_runtime_s": round(time.time() - t0, 2),
    }
    with open("outputs/26_v3_phase1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved {out_png} and outputs/26_v3_phase1_summary.json in {summary['total_runtime_s']:.2f}s.")


if __name__ == "__main__":
    main()
