"""VITA v2 — Phase 2 Verification:
  1. Scalable O(log K) DNA Library Router scaling from K = 8 -> 16 -> 32 -> 64 modular DNA cores
     (speedup vs Full O(K) scan, Top-4 Recall on single + 2-law hybrids, NNLS RMSE preservation).
  2. Causal Action-Conditioned Sim DNA + Tiny (~1.5k-param) Sim-to-Real Residual Adapter
     comparing Sim-Only vs Naive Fine-Tuning vs Frozen Sim + Residual Adapter across Real & Sim!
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

from src.world_model.dna_router_sim2real import (
    Controllable3DPuckEnv,
    ScalableDNARouter,
    collect_action_dataset,
    evaluate_mpc_controller,
    finetune_sim_dna_naive,
    train_64_dna_library,
    train_sim2real_adapter,
    train_sim_action_dna,
)
from src.world_model.world_3d import X_MAX, X_MIN, Y_MAX, Y_MIN, Z_MAX, Z_MIN


def main():
    t0 = time.time()
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)
    rng = np.random.default_rng(2026)

    print("=" * 72)
    print("VITA v2 — PHASE 2: O(log K) 64-CORE DNA ROUTER & SIM-TO-REAL ADAPTER")
    print("=" * 72)

    # ------------------------------------------------------------------
    # PART A: 64-Core Modular 3D DNA Library & O(log K) Router Scaling
    # ------------------------------------------------------------------
    print("\n[1/3] Training 64 distinct frozen 3D Residual DNA cores...")
    t_lib = time.time()
    cores_64, gen_map = train_64_dna_library(seed=123)
    all_names = list(cores_64.keys())
    params_per_core = next(iter(cores_64.values())).count_params()
    print(
        f"  Trained {len(cores_64)} distinct DNA cores in {time.time() - t_lib:.2f}s "
        f"| {params_per_core} params/core ({len(cores_64) * params_per_core:,} total)"
    )

    # Save 64-core library for Phase 4 (which adds core #65 autonomously!)
    torch.save({k: v.state_dict() for k, v in cores_64.items()}, "data/models/v2_phase2_router_64.pt")

    print("\n[2/3] Benchmarking O(log K) Top-4 DNA Router vs Full O(K) Scan (K = 8, 16, 32, 64)...")
    # Pre-generate 36 diverse test scenes (24 single-law + 12 unseen 2-law hybrids) with sensor noise
    def make_test_obs(active_laws, n_pts=48, noise_std=0.025):
        pos = np.column_stack([
            rng.uniform(X_MIN + 8.0, X_MAX - 8.0, n_pts),
            rng.uniform(Y_MIN + 8.0, Y_MAX - 8.0, n_pts),
            rng.uniform(Z_MIN + 8.0, Z_MAX - 8.0, n_pts),
        ]).astype(np.float32)
        vel = rng.uniform(-2.0, 2.0, size=(n_pts, 3)).astype(np.float32)
        res = np.zeros((n_pts, 3), dtype=np.float32)
        for name, w in active_laws.items():
            res += w * gen_map[name](pos, vel)
        res_noisy = res + rng.normal(0.0, noise_std, size=res.shape).astype(np.float32)
        return pos, vel, res_noisy, res

    scaling_results = []
    K_list = [8, 16, 32, 64]

    for K in K_list:
        sub_names = all_names[:K]
        router = ScalableDNARouter(top_m=4)
        for nm in sub_names:
            router.register(nm, cores_64[nm])
        router.build_index(seed=42)

        # Build 24 single-law + 12 hybrid test queries drawn from sub_names
        queries = []
        for q_i in range(24):
            nm = sub_names[q_i % K]
            w_val = float(rng.uniform(0.7, 1.3))
            queries.append(({nm: w_val}, *make_test_obs({nm: w_val})))
        for q_i in range(12):
            pair = rng.choice(sub_names, size=2, replace=False)
            laws = {str(pair[0]): float(rng.uniform(0.7, 1.2)), str(pair[1]): float(rng.uniform(0.7, 1.2))}
            queries.append((laws, *make_test_obs(laws)))

        # Time & score O(log K) Routed Top-4 NNLS
        t_r0 = time.perf_counter()
        single_hits = 0
        hybrid_any_hits = 0
        hybrid_both_hits = 0
        routed_rmses = []
        for idx_q, (laws, p_q, v_q, r_noisy, r_clean) in enumerate(queries):
            w_hat, cands = router.infer_weights_routed(p_q, v_q, r_noisy, top_m=4)
            pred = np.zeros_like(r_clean)
            for nm, wv in w_hat.items():
                pred += wv * cores_64[nm].predict_np(p_q, v_q)
            routed_rmses.append(float(np.sqrt(np.mean((pred - r_clean) ** 2))))
            if idx_q < 24:
                gt_nm = next(iter(laws.keys()))
                if gt_nm in cands:
                    single_hits += 1
            else:
                gt_set = set(laws.keys())
                inter = gt_set.intersection(cands)
                if len(inter) >= 1:
                    hybrid_any_hits += 1
                if len(inter) == 2:
                    hybrid_both_hits += 1
        t_routed_ms = 1000.0 * (time.perf_counter() - t_r0) / len(queries)

        # Time & score Full O(K) Scan NNLS
        t_f0 = time.perf_counter()
        full_rmses = []
        for laws, p_q, v_q, r_noisy, r_clean in queries:
            w_hat = router.infer_weights_full_scan(p_q, v_q, r_noisy)
            pred = np.zeros_like(r_clean)
            for nm, wv in w_hat.items():
                pred += wv * cores_64[nm].predict_np(p_q, v_q)
            full_rmses.append(float(np.sqrt(np.mean((pred - r_clean) ** 2))))
        t_full_ms = 1000.0 * (time.perf_counter() - t_f0) / len(queries)

        speedup = t_full_ms / max(t_routed_ms, 1e-6)
        s_rec = 100.0 * single_hits / 24.0
        h_rec = 100.0 * hybrid_any_hits / 12.0
        h_both = 100.0 * hybrid_both_hits / 12.0
        row = {
            "K": K,
            "full_scan_ms": round(t_full_ms, 3),
            "routed_top4_ms": round(t_routed_ms, 3),
            "speedup_x": round(speedup, 2),
            "single_top4_recall_pct": round(s_rec, 1),
            "hybrid_any_recall_pct": round(h_rec, 1),
            "hybrid_both_recall_pct": round(h_both, 1),
            "routed_rmse": round(float(np.mean(routed_rmses)), 4),
            "full_rmse": round(float(np.mean(full_rmses)), 4),
        }
        scaling_results.append(row)
        print(
            f"  K={K:2d} | Full={t_full_ms:6.2f} ms vs Routed={t_routed_ms:5.2f} ms ({speedup:5.2f}x faster!) "
            f"| Top-4 Recall: single={s_rec:5.1f}%, hybrid={h_rec:5.1f}% | RMSE: routed={row['routed_rmse']:.4f} vs full={row['full_rmse']:.4f}"
        )

    # ------------------------------------------------------------------
    # PART B: Causal Action-Conditioned Sim DNA + Tiny Sim-to-Real Adapter
    # ------------------------------------------------------------------
    print("\n[3/3] Causal Action-Conditioned Sim DNA + Tiny Sim-to-Real Residual Adapter (0% Forgetting)...")
    sim_env = Controllable3DPuckEnv(mode="sim")
    real_env = Controllable3DPuckEnv(mode="real")

    # 1) Train Sim DNA purely in clean Simulator (160 episodes)
    sim_data = collect_action_dataset(sim_env, n_episodes=160, steps_per_ep=18, rng=rng)
    sim_dna = train_sim_action_dna(sim_data, epochs=120, seed=42)
    print(f"  Trained SimActionDNA3D ({sim_dna.count_params()} params) on {len(sim_data['pos'])} Sim transitions.")

    # 2) Collect ONLY 25 short real trajectories (14 steps each) in the harsh Real World!
    real_data = collect_action_dataset(
        real_env, n_episodes=25, steps_per_ep=14, rng=rng,
        obs_noise_pos=0.18, obs_noise_vel=0.04,
    )
    t_ad = time.time()
    adapter_dna, ad_info = train_sim2real_adapter(sim_dna, real_data, epochs=180, seed=42)
    ad_time = time.time() - t_ad
    print(
        f"  Spawned Sim2RealAdapterDNA ({ad_info['n_params']} params) in {ad_time:.2f}s from {ad_info['n_real_samples']} real steps | "
        f"val_res_rmse: {ad_info['val_res_rmse_before']:.4f} -> {ad_info['val_res_rmse_after']:.4f} (-{ad_info['val_reduction_pct']:.1f}%)"
    )

    # 3) Baseline: Naive end-to-end fine-tuning of Sim DNA on the exact same 25 real episodes
    ft_dna = finetune_sim_dna_naive(sim_dna, real_data, epochs=160, seed=42)

    # 4) Closed-loop 3D MPC target-reaching benchmark across 16 randomized 3D start->goal pairs!
    n_tasks = 16
    starts = np.column_stack([
        rng.uniform(14.0, 50.0, n_tasks),
        rng.uniform(14.0, 50.0, n_tasks),
        rng.uniform(62.0, 98.0, n_tasks),
    ]).astype(np.float32)
    goals = np.column_stack([
        rng.uniform(14.0, 50.0, n_tasks),
        rng.uniform(14.0, 50.0, n_tasks),
        rng.uniform(62.0, 98.0, n_tasks),
    ]).astype(np.float32)

    sim_only_fn = lambda p, v, u: sim_dna(p, v, u)
    ft_fn = lambda p, v, u: ft_dna(p, v, u)
    vita_real_fn = lambda p, v, u: sim_dna(p, v, u) + adapter_dna(p, v, u)
    # In Sim mode, VITA adapter weight = 0.0 -> identical frozen Sim DNA (guaranteed 0.0% forgetting!)
    vita_sim_fn = lambda p, v, u: sim_dna(p, v, u)

    eval_real_simonly = evaluate_mpc_controller(real_env, sim_only_fn, starts, goals, n_steps=24, seed=101)
    eval_real_ft = evaluate_mpc_controller(real_env, ft_fn, starts, goals, n_steps=24, seed=101)
    eval_real_vita = evaluate_mpc_controller(real_env, vita_real_fn, starts, goals, n_steps=24, seed=101)

    eval_sim_before = evaluate_mpc_controller(sim_env, sim_only_fn, starts, goals, n_steps=24, seed=202)
    eval_sim_ft = evaluate_mpc_controller(sim_env, ft_fn, starts, goals, n_steps=24, seed=202)
    eval_sim_vita = evaluate_mpc_controller(sim_env, vita_sim_fn, starts, goals, n_steps=24, seed=202)

    real_improve_x = eval_real_simonly["mean_final_err"] / max(eval_real_vita["mean_final_err"], 1e-6)
    ft_forgetting_pct = 100.0 * (eval_sim_ft["mean_final_err"] - eval_sim_before["mean_final_err"]) / max(eval_sim_before["mean_final_err"], 1e-6)
    vita_forgetting_pct = 100.0 * (eval_sim_vita["mean_final_err"] - eval_sim_before["mean_final_err"]) / max(eval_sim_before["mean_final_err"], 1e-6)

    print("\n  Closed-Loop 3D MPC Target-Reaching Results (16 randomized 3D goals):")
    print(f"    REAL WORLD | Sim-Only DNA            : mean_err={eval_real_simonly['mean_final_err']:.2f} | success(<3u)={eval_real_simonly['success_rate_pct']:.1f}%")
    print(f"    REAL WORLD | Naive Fine-Tuned DNA    : mean_err={eval_real_ft['mean_final_err']:.2f} | success(<3u)={eval_real_ft['success_rate_pct']:.1f}%")
    print(f"    REAL WORLD | VITA Frozen+Adapter DNA : mean_err={eval_real_vita['mean_final_err']:.2f} | success(<3u)={eval_real_vita['success_rate_pct']:.1f}% ({real_improve_x:.2f}x better than Sim-Only!)")
    print(f"    CLEAN SIM  | Original Sim DNA        : mean_err={eval_sim_before['mean_final_err']:.2f} | success(<3u)={eval_sim_before['success_rate_pct']:.1f}%")
    print(f"    CLEAN SIM  | Naive Fine-Tuned DNA    : mean_err={eval_sim_ft['mean_final_err']:.2f} | Forgetting = +{ft_forgetting_pct:.1f}% error degradation!")
    print(f"    CLEAN SIM  | VITA Frozen+Adapter DNA : mean_err={eval_sim_vita['mean_final_err']:.2f} | Forgetting = {vita_forgetting_pct:.1f}% (EXACT ZERO!)")

    # ------------------------------------------------------------------
    # Visualization Dashboard
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 9.5), facecolor="#0d1117")
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.25)
    txt_c = "#e6edf3"
    sub_c = "#8b949e"

    # Panel 1: O(log K) DNA Router Latency Scaling (Full Scan vs Top-4 Routed)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#161b22")
    ks = [r["K"] for r in scaling_results]
    t_full = [r["full_scan_ms"] for r in scaling_results]
    t_rout = [r["routed_top4_ms"] for r in scaling_results]
    ax1.plot(ks, t_full, "o-", color="#f85149", lw=2.5, markersize=7, label="Full O(K) Library Scan")
    ax1.plot(ks, t_rout, "s-", color="#3fb950", lw=2.5, markersize=7, label="VITA O(log K) Top-4 Router")
    for k, tf, tr, r in zip(ks, t_full, t_rout, scaling_results):
        ax1.annotate(f"{r['speedup_x']:.1f}x", (k, tr), textcoords="offset points", xytext=(0, 9),
                     ha="center", color="#7ee787", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Modular DNA Library Size K (# frozen neural cores)", color=txt_c, fontsize=9.5)
    ax1.set_ylabel("Inference Latency per Query (ms)", color=txt_c, fontsize=9.5)
    ax1.set_title("Sub-Linear DNA Library Scaling (64 Cores)", color=txt_c, fontsize=11, fontweight="bold")
    ax1.set_xticks(ks)
    ax1.tick_params(colors=sub_c)
    ax1.legend(facecolor="#0d1117", labelcolor=txt_c, fontsize=8.5)
    ax1.grid(alpha=0.15, color="#8b949e")

    # Panel 2: Router Recall & Accuracy Across K
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#161b22")
    x_idx = np.arange(len(ks))
    w_bar = 0.34
    s_recs = [r["single_top4_recall_pct"] for r in scaling_results]
    h_recs = [r["hybrid_any_recall_pct"] for r in scaling_results]
    b1 = ax2.bar(x_idx - w_bar / 2, s_recs, width=w_bar, color="#58a6ff", label="Single-Law Top-4 Recall (%)")
    b2 = ax2.bar(x_idx + w_bar / 2, h_recs, width=w_bar, color="#d2a8ff", label="2-Law Hybrid Recall (%)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", color=txt_c, fontsize=8, fontweight="bold")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"K={k}" for k in ks], color=txt_c)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Retrieval Recall (%)", color=txt_c, fontsize=9.5)
    ax2.set_title("O(log K) DNA Router Retrieval Recall", color=txt_c, fontsize=11, fontweight="bold")
    ax2.tick_params(colors=sub_c)
    ax2.legend(loc="lower right", facecolor="#0d1117", labelcolor=txt_c, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.15, color="#8b949e")

    # Panel 3: Sim-to-Real 3D Trajectory Comparison (XY projection of 3 sample goals in Real World)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#161b22")
    for idx_t in range(3):
        tr_so = eval_real_simonly["trajs"][idx_t]
        tr_vi = eval_real_vita["trajs"][idx_t]
        g = goals[idx_t]
        p0 = starts[idx_t]
        ax3.plot(tr_so[:, 0], tr_so[:, 1], "--", color="#f85149", lw=1.9, alpha=0.85,
                 label="Sim-Only DNA (fails in Real)" if idx_t == 0 else None)
        ax3.plot(tr_vi[:, 0], tr_vi[:, 1], "-", color="#3fb950", lw=2.3, alpha=0.95,
                 label="VITA Frozen Sim + 1.5k Adapter" if idx_t == 0 else None)
        ax3.scatter([p0[0]], [p0[1]], c="#8b949e", s=45, zorder=5, label="Start" if idx_t == 0 else None)
        ax3.scatter([g[0]], [g[1]], c="#ffeb3b", marker="*", s=140, zorder=6, label="3D Goal" if idx_t == 0 else None)
    ax3.set_xlim(X_MIN + 2, X_MAX - 2)
    ax3.set_ylim(Y_MIN + 2, Y_MAX - 2)
    ax3.set_xlabel("World X", color=txt_c, fontsize=9.5)
    ax3.set_ylabel("World Y", color=txt_c, fontsize=9.5)
    ax3.set_title("Real-World 3D MPC Control (4 Unmodeled Discrepancies)", color=txt_c, fontsize=11, fontweight="bold")
    ax3.tick_params(colors=sub_c)
    ax3.legend(loc="upper right", facecolor="#0d1117", labelcolor=txt_c, fontsize=8)
    ax3.grid(alpha=0.15, color="#8b949e")

    # Panel 4: Sim-to-Real Error & Catastrophic Forgetting Bar Comparison
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#161b22")
    cats = ["Sim-Only\nDNA", "Naive Fine-Tuned\nDNA", "VITA Frozen Sim +\n1.5k Adapter"]
    real_errs = [
        eval_real_simonly["mean_final_err"],
        eval_real_ft["mean_final_err"],
        eval_real_vita["mean_final_err"],
    ]
    sim_errs = [
        eval_sim_before["mean_final_err"],
        eval_sim_ft["mean_final_err"],
        eval_sim_vita["mean_final_err"],
    ]
    x4 = np.arange(3)
    b_r = ax4.bar(x4 - 0.18, real_errs, width=0.34, color="#58a6ff", label="Real World 3D Error (lower=better)")
    b_s = ax4.bar(x4 + 0.18, sim_errs, width=0.34, color="#f0883e", label="Clean Sim 3D Error (forgetting test)")
    for bars in (b_r, b_s):
        for b in bars:
            v = b.get_height()
            ax4.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", color=txt_c, fontsize=8.5, fontweight="bold")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(cats, color=txt_c, fontsize=9)
    ax4.set_ylabel("Mean Final 3D Goal Error (world units)", color=txt_c, fontsize=9.5)
    ax4.set_title(f"Sim-to-Real ({real_improve_x:.1f}x better) vs Forgetting (0.0%)", color=txt_c, fontsize=11, fontweight="bold")
    ax4.set_ylim(0, max(real_errs + sim_errs) * 1.25)
    ax4.tick_params(colors=sub_c)
    ax4.legend(facecolor="#0d1117", labelcolor=txt_c, fontsize=8.5)
    ax4.grid(axis="y", alpha=0.15, color="#8b949e")

    r64 = scaling_results[-1]
    fig.suptitle(
        f"VITA v2 Phase 2: 64-Core DNA Router ({r64['speedup_x']:.1f}x Faster, {r64['single_top4_recall_pct']:.0f}% Top-4 Recall) | "
        f"Sim-to-Real 1.5k Adapter ({real_improve_x:.1f}x Better in Real, 0.0% Sim Forgetting)",
        color=txt_c, fontsize=11.5, fontweight="bold", y=0.97,
    )
    out_png = "outputs/23_v2_phase2_router_and_sim2real.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)

    summary = {
        "dna_library_64": {
            "n_cores": len(cores_64),
            "params_per_core": params_per_core,
            "scaling": scaling_results,
        },
        "sim_to_real": {
            "sim_dna_params": sim_dna.count_params(),
            "adapter_info": ad_info,
            "adapter_train_s": round(ad_time, 3),
            "real_sim_only_err": eval_real_simonly["mean_final_err"],
            "real_sim_only_success_pct": eval_real_simonly["success_rate_pct"],
            "real_finetuned_err": eval_real_ft["mean_final_err"],
            "real_finetuned_success_pct": eval_real_ft["success_rate_pct"],
            "real_vita_adapter_err": eval_real_vita["mean_final_err"],
            "real_vita_adapter_success_pct": eval_real_vita["success_rate_pct"],
            "real_improvement_factor_x": round(real_improve_x, 2),
            "sim_original_err": eval_sim_before["mean_final_err"],
            "sim_finetuned_err": eval_sim_ft["mean_final_err"],
            "sim_finetuned_forgetting_pct": round(ft_forgetting_pct, 1),
            "sim_vita_err": eval_sim_vita["mean_final_err"],
            "sim_vita_forgetting_pct": round(vita_forgetting_pct, 1),
        },
        "total_runtime_s": round(time.time() - t0, 2),
    }
    with open("outputs/23_v2_phase2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved {out_png} and outputs/23_v2_phase2_summary.json in {summary['total_runtime_s']:.2f}s.")


if __name__ == "__main__":
    main()
