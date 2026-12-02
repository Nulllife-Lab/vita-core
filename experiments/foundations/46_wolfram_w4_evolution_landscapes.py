"""Wolfram Problem W4 Benchmark: Biological Evolution on Irreducible Landscapes.

Controlled head-to-head comparison of:
  - Raw Unconstrained 3x3 Neural CA Evolution (coupled rule space)
  - VITA Factored Contractive-Engine + Compact DNA Evolution (<350 bytes genome!)

Evaluates three rigorous scientific gates:
  1. W4-A (Mutational Viability & Adjacent-Possible Smoothness):
     Sweeps mutation radius sigma in {0.02, 0.05, 0.10, 0.20, 0.40} (60 mutants each)
     measuring viable-mutant % and fitness retention.
  2. W4-B (Task 1 — Hollow Bilateral Multi-Organ Morphogenesis):
     3-seed evolutionary runs (80 gens x 10 pop = 800 evals each) comparing Raw CA
     vs. VITA Contractive DNA on identical bilateral hollow organ fitness.
  3. W4-C (Task 2 — Self-Healing 2D Soft-Body Walker + Live Limb Amputation):
     3-seed evolutionary runs on 2D anisotropic-friction locomotion physics,
     followed by amputating 45% (rear limb) of the best evolved walkers and
     measuring autonomous cellular regrowth & locomotion speed recovery!

Outputs:
  - outputs/foundations/46_wolfram_w4_evolution_landscapes.png
  - outputs/foundations/46_wolfram_w4_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.foundations.wolfram_evolution import (
    RawCAOrganism,
    VitaMorphoOrganism,
    amputate_and_heal_walker,
    evolve_organism,
    make_bilateral_organ_target,
    measure_mutational_viability_landscape,
)


def render_organism_rgb(mask: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    """Render organism phenotype: slate bone/body, cyan flexor/organ-A, gold extensor/organ-B."""
    H, W = mask.shape
    rgb = np.full((H, W, 3), 0.08, dtype=np.float32)
    alive = mask > 0.5
    t0 = np.clip(tissue[..., 0], 0.0, 1.0)
    t1 = np.clip(tissue[..., 1], 0.0, 1.0)
    # Structural spine = cool blue-grey; tissue 0 = bright cyan; tissue 1 = warm gold/orange
    r = 0.28 + 0.70 * t1 - 0.10 * t0
    g = 0.34 + 0.52 * t0 + 0.38 * t1
    b = 0.46 + 0.52 * t0 - 0.28 * t1
    col = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    rgb[alive] = col[alive]
    return rgb


def main() -> None:
    out_dir = ROOT / "outputs" / "foundations"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("WOLFRAM PROBLEM W4: BIOLOGICAL EVOLUTION ON IRREDUCIBLE LANDSCAPES")
    print("=" * 78)

    raw_org = RawCAOrganism(grid_size=20)
    vita_org = VitaMorphoOrganism(grid_size=20, n_genes=28)
    print(f"Genome size: Raw CA = {raw_org.genome_dim} params ({raw_org.genome_dim*4} B) | VITA DNA = {vita_org.genome_dim} params ({vita_org.genome_dim*4} B)")

    # -----------------------------------------------------------------------
    # Gate 1: Task 1 — Hollow Bilateral Multi-Organ Morphogenesis (3 seeds)
    # -----------------------------------------------------------------------
    print("\n[Gate 1] Evolving Hollow Bilateral Multi-Organ Organism (3 seeds, 80 gens x 10 pop)...")
    seeds = [11, 22, 33]
    raw_organ_runs = [evolve_organism(raw_org, "bilateral_organ", n_generations=80, pop_size=10, seed=s) for s in seeds]
    vita_organ_runs = [evolve_organism(vita_org, "bilateral_organ", n_generations=80, pop_size=10, seed=s) for s in seeds]

    raw_org_mean = float(np.mean([r.best_fitness for r in raw_organ_runs]))
    vita_org_mean = float(np.mean([r.best_fitness for r in vita_organ_runs]))
    raw_org_viab = float(np.mean([r.viable_mutant_rate for r in raw_organ_runs])) * 100.0
    vita_org_viab = float(np.mean([r.viable_mutant_rate for r in vita_organ_runs])) * 100.0
    print(f"  Raw CA   | best_fit={raw_org_mean:.3f} (max={max(r.best_fitness for r in raw_organ_runs):.3f}) | viable_mutants={raw_org_viab:.1f}%")
    print(f"  VITA DNA | best_fit={vita_org_mean:.3f} (max={max(r.best_fitness for r in vita_organ_runs):.3f}) | viable_mutants={vita_org_viab:.1f}%")

    # -----------------------------------------------------------------------
    # Gate 2: Task 2 — 2D Soft-Body Walker Evolution + Live 45% Limb Amputation
    # -----------------------------------------------------------------------
    print("\n[Gate 2] Evolving 2D Soft-Body Walker (3 seeds, 80 gens x 10 pop) + 45% Limb Amputation...")
    raw_walk_runs = [evolve_organism(raw_org, "softbody_walker", n_generations=80, pop_size=10, seed=100 + s) for s in seeds]
    vita_walk_runs = [evolve_organism(vita_org, "softbody_walker", n_generations=80, pop_size=10, seed=100 + s) for s in seeds]

    best_raw_w = max(raw_walk_runs, key=lambda r: r.best_fitness)
    best_vita_w = max(vita_walk_runs, key=lambda r: r.best_fitness)

    raw_heal = amputate_and_heal_walker(raw_org, best_raw_w.best_genome, best_raw_w.best_state, heal_steps=36)
    vita_heal = amputate_and_heal_walker(vita_org, best_vita_w.best_genome, best_vita_w.best_state, heal_steps=36)

    print(
        f"  Raw CA Walker   | mean_fit={np.mean([r.best_fitness for r in raw_walk_runs]):.3f} | "
        f"speed={raw_heal['healthy_speed']:.3f} -> amp={raw_heal['amputated_speed']:.3f} -> healed={raw_heal['healed_speed']:.3f} "
        f"({raw_heal['speed_recovery_pct']:.1f}% rec, IoU={raw_heal['body_iou_recovery_pct']:.1f}%)"
    )
    print(
        f"  VITA DNA Walker | mean_fit={np.mean([r.best_fitness for r in vita_walk_runs]):.3f} | "
        f"speed={vita_heal['healthy_speed']:.3f} -> amp={vita_heal['amputated_speed']:.3f} -> healed={vita_heal['healed_speed']:.3f} "
        f"({vita_heal['speed_recovery_pct']:.1f}% rec, IoU={vita_heal['body_iou_recovery_pct']:.1f}%)"
    )

    # -----------------------------------------------------------------------
    # Gate 3: Mutational Viability & Fitness-Landscape Smoothness Sweep
    # -----------------------------------------------------------------------
    print("\n[Gate 3] Measuring Mutational Viability Across Perturbation Radii sigma...")
    best_raw_o = max(raw_organ_runs, key=lambda r: r.best_fitness)
    best_vita_o = max(vita_organ_runs, key=lambda r: r.best_fitness)
    raw_land = measure_mutational_viability_landscape(raw_org, best_raw_o.best_genome, "bilateral_organ", n_mutants=60)
    vita_land = measure_mutational_viability_landscape(vita_org, best_vita_o.best_genome, "bilateral_organ", n_mutants=60)
    for rl, vl in zip(raw_land, vita_land):
        print(
            f"  sigma={rl['sigma']:.2f} | Viable%: Raw={rl['viable_pct']:5.1f}% vs VITA={vl['viable_pct']:5.1f}% "
            f"| FitRetain: Raw={rl['mean_fitness_retention']*100:5.1f}% vs VITA={vl['mean_fitness_retention']*100:5.1f}%"
        )

    summary = {
        "problem": "Wolfram W4: Biological Evolution on Computationally Irreducible Landscapes",
        "genome_bytes": {"raw_ca": raw_org.genome_dim * 4, "vita_dna": vita_org.genome_dim * 4},
        "task1_bilateral_organ": {
            "raw_ca_mean_fitness": round(raw_org_mean, 4),
            "vita_dna_mean_fitness": round(vita_org_mean, 4),
            "raw_ca_viable_mutant_pct": round(raw_org_viab, 1),
            "vita_dna_viable_mutant_pct": round(vita_org_viab, 1),
        },
        "task2_softbody_walker": {
            "raw_ca_mean_fitness": round(float(np.mean([r.best_fitness for r in raw_walk_runs])), 4),
            "vita_dna_mean_fitness": round(float(np.mean([r.best_fitness for r in vita_walk_runs])), 4),
            "raw_ca_amputation": {k: v for k, v in raw_heal.items() if not hasattr(v, "shape")},
            "vita_dna_amputation": {k: v for k, v in vita_heal.items() if not hasattr(v, "shape")},
        },
        "mutational_landscape": {"raw_ca": raw_land, "vita_dna": vita_land},
    }
    summary_path = out_dir / "46_wolfram_w4_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 6-Panel Dark-Theme Scientific Dashboard
    # -----------------------------------------------------------------------
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    fig = plt.figure(figsize=(18.5, 11.2), facecolor=bg_c)
    fig.suptitle(
        "VITA × Wolfram W4: Biological Evolution on Computationally Irreducible Landscapes\n"
        "Guaranteed-Viable Contractive Morphogenesis (<350 B Genome) vs. Unconstrained Raw CA Evolution",
        color=txt_c,
        fontsize=14.8,
        fontweight="bold",
        y=0.975,
    )
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, top=0.885, bottom=0.07, wspace=0.22, hspace=0.31)

    # --- Panel 1 (Top-Left): Mutational Viability & Fitness Retention vs. Sigma ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_c)
    sigs = [d["sigma"] for d in raw_land]
    ax1.plot(sigs, [d["viable_pct"] for d in vita_land], marker="o", lw=2.4, color="#3fb950", label="VITA DNA: Viable Mutants (%)")
    ax1.plot(sigs, [d["viable_pct"] for d in raw_land], marker="o", lw=2.4, color="#f85149", label="Raw CA: Viable Mutants (%)")
    ax1.plot(sigs, [d["mean_fitness_retention"] * 100 for d in vita_land], marker="s", ls="--", lw=1.8, color="#58a6ff", label="VITA DNA: Fitness Retention (%)")
    ax1.plot(sigs, [d["mean_fitness_retention"] * 100 for d in raw_land], marker="s", ls="--", lw=1.8, color="#f0883e", label="Raw CA: Fitness Retention (%)")
    ax1.set_title("Adjacent-Possible Smoothness Under Mutation", color=txt_c, fontsize=11, fontweight="bold", pad=8)
    ax1.set_xlabel("Gaussian Mutation Radius σ", color=sub_c, fontsize=9)
    ax1.set_ylabel("Viability / Fitness Retention (%)", color=sub_c, fontsize=9)
    ax1.set_ylim(-4, 112)
    ax1.tick_params(colors=sub_c, labelsize=8)
    ax1.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax1.legend(loc="lower left", fontsize=7.6, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax1.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 2 (Top-Mid): Task 1 Bilateral Hollow Organ Evolutionary Curves ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_c)
    gens = np.arange(len(vita_organ_runs[0].fitness_curve))
    v_curves = np.array([r.fitness_curve for r in vita_organ_runs])
    r_curves = np.array([r.fitness_curve for r in raw_organ_runs])
    ax2.fill_between(gens, v_curves.min(axis=0), v_curves.max(axis=0), color="#3fb950", alpha=0.20)
    ax2.plot(gens, v_curves.mean(axis=0), color="#3fb950", lw=2.4, label=f"VITA Contractive DNA ({vita_org_mean:.3f}, {vita_org_viab:.0f}% viable)")
    ax2.fill_between(gens, r_curves.min(axis=0), r_curves.max(axis=0), color="#f85149", alpha=0.20)
    ax2.plot(gens, r_curves.mean(axis=0), color="#f85149", lw=2.4, label=f"Raw Unconstrained CA ({raw_org_mean:.3f}, {raw_org_viab:.0f}% viable)")
    ax2.set_title("Task 1: Hollow Bilateral Organ Evolution (3 Seeds)", color=txt_c, fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Generation ((1+10)-ES)", color=sub_c, fontsize=9)
    ax2.set_ylabel("Morphogenetic Organ Fitness", color=sub_c, fontsize=9)
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(colors=sub_c, labelsize=8)
    ax2.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax2.legend(loc="lower right", fontsize=7.8, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax2.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 3 (Top-Right): Task 1 Evolved Phenotypes (Target vs Raw CA vs VITA DNA) ---
    gs_p3 = gs[0, 2].subgridspec(1, 3, wspace=0.08)
    t_mask, t_tiss = make_bilateral_organ_target(20)
    p3_items = [
        (render_organism_rgb(t_mask, t_tiss), "Target Bilateral\nHollow Organ", grid_c),
        (render_organism_rgb(best_raw_o.best_mask, best_raw_o.best_tissue), f"Best Raw CA\nFit: {best_raw_o.best_fitness:.2f}", "#f85149"),
        (render_organism_rgb(best_vita_o.best_mask, best_vita_o.best_tissue), f"Best VITA DNA\nFit: {best_vita_o.best_fitness:.2f}", "#3fb950"),
    ]
    for i3, (im3, t3, bc3) in enumerate(p3_items):
        ax3 = fig.add_subplot(gs_p3[0, i3])
        ax3.set_facecolor(panel_c)
        ax3.imshow(im3, interpolation="nearest")
        ax3.set_title(t3, color=txt_c, fontsize=9, fontweight="bold", pad=5)
        ax3.set_xticks([])
        ax3.set_yticks([])
        for sp in ax3.spines.values():
            sp.set_edgecolor(bc3)
            sp.set_linewidth(1.3)

    # --- Panel 4 (Bottom-Left): Task 2 Soft-Body Walker Evolutionary Curves ---
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(panel_c)
    vw_curves = np.array([r.fitness_curve for r in vita_walk_runs])
    rw_curves = np.array([r.fitness_curve for r in raw_walk_runs])
    ax4.fill_between(gens, vw_curves.min(axis=0), vw_curves.max(axis=0), color="#3fb950", alpha=0.20)
    ax4.plot(gens, vw_curves.mean(axis=0), color="#3fb950", lw=2.4, label=f"VITA DNA Walker (mean={vw_curves[:, -1].mean():.2f})")
    ax4.fill_between(gens, rw_curves.min(axis=0), rw_curves.max(axis=0), color="#f85149", alpha=0.20)
    ax4.plot(gens, rw_curves.mean(axis=0), color="#f85149", lw=2.4, label=f"Raw CA Walker (mean={rw_curves[:, -1].mean():.2f})")
    ax4.set_title("Task 2: 2D Soft-Body Walker Evolution (3 Seeds)", color=txt_c, fontsize=11, fontweight="bold", pad=8)
    ax4.set_xlabel("Generation ((1+10)-ES)", color=sub_c, fontsize=9)
    ax4.set_ylabel("Locomotion Physics Fitness", color=sub_c, fontsize=9)
    ax4.tick_params(colors=sub_c, labelsize=8)
    ax4.grid(color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="lower right", fontsize=8.0, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    # --- Panel 5 (Bottom-Mid): Live 45% Limb Amputation & Autonomous Regrowth Visual ---
    gs_p5 = gs[1, 1].subgridspec(2, 3, wspace=0.08, hspace=0.28)
    amp_rows = [
        ("VITA DNA", vita_heal, "#3fb950"),
        ("Raw CA", raw_heal, "#f85149"),
    ]
    for r_i, (lbl, hdict, bcol) in enumerate(amp_rows):
        stages = [
            (render_organism_rgb(hdict["healthy_mask"], hdict["healthy_tissue"]), f"{lbl}: Healthy\nv={hdict['healthy_speed']:.2f}", grid_c),
            (render_organism_rgb(hdict["amputated_mask"], hdict["amputated_tissue"]), f"45% Amputated\nv={hdict['amputated_speed']:.2f}", "#f85149"),
            (render_organism_rgb(hdict["healed_mask"], hdict["healed_tissue"]), f"Post-Heal ({hdict['speed_recovery_pct']:.0f}%)\nv={hdict['healed_speed']:.2f}", bcol),
        ]
        for c_i, (img_s, tit_s, ec_s) in enumerate(stages):
            ax5 = fig.add_subplot(gs_p5[r_i, c_i])
            ax5.set_facecolor(panel_c)
            ax5.imshow(img_s, interpolation="nearest")
            ax5.set_title(tit_s, color=txt_c, fontsize=8.2, fontweight="bold", pad=3)
            ax5.set_xticks([])
            ax5.set_yticks([])
            for sp in ax5.spines.values():
                sp.set_edgecolor(ec_s)
                sp.set_linewidth(1.3 if c_i >= 1 else 0.8)

    # --- Panel 6 (Bottom-Right): Head-to-Head Summary Bar Chart ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(panel_c)
    cats = ["Mutant Viab.\n(σ=0.20)", "Organ Fit.\n(×100)", "Walker Speed\nRecovery (%)", "Body IoU\nRecovery (%)"]
    v_scores = [vita_land[3]["viable_pct"], vita_org_mean * 100.0, vita_heal["speed_recovery_pct"], vita_heal["body_iou_recovery_pct"]]
    r_scores = [raw_land[3]["viable_pct"], raw_org_mean * 100.0, raw_heal["speed_recovery_pct"], raw_heal["body_iou_recovery_pct"]]
    xp = np.arange(len(cats))
    wb = 0.34
    ax6.bar(xp - wb / 2, r_scores, width=wb, color="#f85149", label="Raw Unconstrained CA")
    ax6.bar(xp + wb / 2, v_scores, width=wb, color="#3fb950", label="VITA Contractive DNA")
    for i_b, (rv, vv) in enumerate(zip(r_scores, v_scores)):
        ax6.text(i_b - wb / 2, rv + 2.0, f"{rv:.0f}", ha="center", va="bottom", color="#ff7b72", fontsize=8.0, fontweight="bold")
        ax6.text(i_b + wb / 2, vv + 2.0, f"{vv:.0f}", ha="center", va="bottom", color="#56d364", fontsize=8.0, fontweight="bold")
    ax6.set_title("W4 Scorecard: Evolutionary Corridor & Self-Repair", color=txt_c, fontsize=10.8, fontweight="bold", pad=8)
    ax6.set_xticks(xp)
    ax6.set_xticklabels(cats, color=sub_c, fontsize=8.2)
    ax6.set_ylabel("Score (%)", color=sub_c, fontsize=9)
    ax6.set_ylim(0, 118)
    ax6.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax6.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax6.legend(loc="upper right", fontsize=8.0, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c)
    for sp in ax6.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "46_wolfram_w4_evolution_landscapes.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved W4 dashboard -> {fig_path}")
    print(f"Saved W4 summary   -> {summary_path}")


if __name__ == "__main__":
    main()
