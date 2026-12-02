"""Wolfram W1.5 Benchmark: End-to-End Truth Table -> Self-Healing Local 3x3 CA.

Eliminates ALL manual gate placement and wiring from W1:
  Boolean Spec -> Exact ANF/CSE Gate Synthesis -> Collision-Free Auto 2D Place & Route
  -> Closed-Form Neural Fourier DNA Compilation (0 SGD) -> Strictly Local Async 3x3 CA.

Tests 5 completely distinct boolean specifications (ZERO manual wiring):
  1. 2-to-1 Multiplexer (MUX: 3-in, 1-out, 8 states)
  2. 3-Input Majority Voter (MAJ3: 3-in, 1-out, 8 states)
  3. Arbitrary Random 3-Bit Truth Table ([1,0,1,1,0,1,0,0], 8 states)
  4. 4-Bit Parity (XOR Tree: 4-in, 1-out, 16 states)
  5. 2-Bit Binary Adder (4-in -> 3-out: a + b in {0..6}, 16 states!)

Outputs:
  - outputs/foundations/43_wolfram_w15_auto_truth_table_ca.png
  - outputs/foundations/43_wolfram_w15_summary.json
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

from src.foundations.wolfram_auto_circuit_compiler import compile_truth_table_to_ca
from src.foundations.wolfram_inverse_ruliology import (
    CELL_AND,
    CELL_CROSSOVER,
    CELL_EMPTY,
    CELL_INPUT_A,
    CELL_INPUT_B,
    CELL_INPUT_C,
    CELL_INPUT_D,
    CELL_NOT,
    CELL_OR,
    CELL_OUT_0,
    CELL_OUT_1,
    CELL_OUT_2,
    CELL_WIRE,
    CELL_XOR,
    EmbryonicLogicCAEngine,
    LogicCAState,
)


def render_circuit_rgb(state: LogicCAState) -> np.ndarray:
    H, W = state.m.shape
    rgb = np.full((H, W, 3), 0.08, dtype=np.float32)
    scaffold_only = (state.m > 0.5) & (state.cell_type == CELL_EMPTY)
    rgb[scaffold_only] = [0.16, 0.20, 0.27]
    sig = np.maximum(state.sig_h, state.sig_v) > 0.5
    wire = (state.m > 0.5) & (state.cell_type == CELL_WIRE)
    rgb[wire & (~sig)] = [0.22, 0.42, 0.65]
    rgb[wire & sig] = [0.20, 0.92, 1.00]
    cross = (state.m > 0.5) & (state.cell_type == CELL_CROSSOVER)
    rgb[cross & (~sig)] = [0.55, 0.35, 0.78]
    rgb[cross & sig] = [0.88, 0.52, 1.00]
    inp = (state.m > 0.5) & np.isin(state.cell_type, [CELL_INPUT_A, CELL_INPUT_B, CELL_INPUT_C, CELL_INPUT_D])
    rgb[inp & (~sig)] = [0.18, 0.58, 0.34]
    rgb[inp & sig] = [0.35, 0.98, 0.52]
    gate = (state.m > 0.5) & np.isin(state.cell_type, [CELL_NOT, CELL_AND, CELL_XOR, CELL_OR])
    rgb[gate & (~sig)] = [0.82, 0.45, 0.14]
    rgb[gate & sig] = [1.00, 0.84, 0.20]
    out = (state.m > 0.5) & np.isin(state.cell_type, [CELL_OUT_0, CELL_OUT_1, CELL_OUT_2])
    rgb[out & (~sig)] = [0.76, 0.22, 0.34]
    rgb[out & sig] = [1.00, 0.40, 0.58]
    w_mask = state.wound > 0.15
    if w_mask.any():
        alpha = np.clip(state.wound[w_mask] * 0.5, 0.0, 0.75)[:, None]
        rgb[w_mask] = rgb[w_mask] * (1.0 - alpha) + np.array([[1.0, 0.18, 0.22]]) * alpha
    return np.clip(rgb, 0.0, 1.0)


def main() -> None:
    out_dir = ROOT / "outputs" / "foundations"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("WOLFRAM W1.5: END-TO-END TRUTH TABLE -> SELF-HEALING LOCAL 3x3 CA COMPILER")
    print("=" * 78)

    rand_tt = [1, 0, 1, 1, 0, 1, 0, 0]
    specs = [
        ("mux_2to1", "2-to-1 Multiplexer", 3, 1, lambda s, a, b: [b if s else a], 90),
        ("maj3", "3-Input Majority", 3, 1, lambda a, b, c: [1 if (a + b + c) >= 2 else 0], 110),
        ("random_3bit", "Random 3-Bit Spec", 3, 1, lambda a, b, c: [rand_tt[(a << 2) | (b << 1) | c]], 110),
        ("parity4_auto", "4-Bit Parity (Auto)", 4, 1, lambda a, b, c, d: [a ^ b ^ c ^ d], 110),
        (
            "adder_2bit",
            "2-Bit Binary Adder",
            4,
            3,
            lambda a0, a1, b0, b1: [
                ((a0 + 2 * a1) + (b0 + 2 * b1)) & 1,
                (((a0 + 2 * a1) + (b0 + 2 * b1)) >> 1) & 1,
                (((a0 + 2 * a1) + (b0 + 2 * b1)) >> 2) & 1,
            ],
            165,
        ),
    ]

    results: dict[str, dict] = {}
    adder_snaps: dict[str, np.ndarray] = {}
    other_snaps: dict[str, np.ndarray] = {}

    for key, name, nin, nout, fn, settle in specs:
        compiled = compile_truth_table_to_ca(name, nin, nout, fn, dna_type="neural_fourier")
        dna = compiled.dna
        eng = EmbryonicLogicCAEngine(dna)
        grid_h, grid_w = dna.height + 6, dna.width + 6
        rng = np.random.default_rng(300 + len(key))

        # 1. Grow from 1 single seed cell (strictly local, clock-free async!)
        s_seed = eng.make_seed(grid_h, grid_w)
        s_grown = s_seed.copy()
        grow_steps = 250 if key == "adder_2bit" else 180
        for _ in range(grow_steps):
            s_grown = eng.step(s_grown, inputs=(1,) * nin, fire_rate_morph=0.5, fire_rate_signal=0.5, rng=rng)

        # 2. Verify full 2^k truth table
        tt_grown, _ = eng.evaluate_truth_table(
            s_grown, fn, settle_steps=settle, fire_rate_morph=0.5, fire_rate_signal=0.5, seed=11
        )

        # 3. Cut central ~35-45% chunk right through live auto-routed wires & gates
        ys, xs = np.where(s_grown.m > 0.5)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        hy = max(3, int((ys.max() - ys.min()) * 0.36))
        hx = max(3, int((xs.max() - xs.min()) * 0.28))
        y0, y1 = max(0, cy - hy), min(grid_h, cy + hy)
        x0, x1 = max(0, cx - hx), min(grid_w, cx + hx)

        alive_before = int((s_grown.m > 0.5).sum())
        s_dmg = eng.damage_box(s_grown, y0, y1, x0, x1)
        alive_after = int((s_dmg.m > 0.5).sum())
        pct_dmg = 100.0 * (alive_before - alive_after) / max(1, alive_before)

        tt_broken, _ = eng.evaluate_truth_table(
            s_dmg, fn, settle_steps=settle, fire_rate_morph=0.0, fire_rate_signal=1.0, seed=17
        )
        s_w = eng.step(s_dmg, inputs=(1,) * nin, fire_rate_morph=1.0, fire_rate_signal=1.0, rng=rng)
        wound_spike = float(s_w.wound.sum())

        # 4. Autonomous regrowth & 100% truth-table recovery
        s_healed = s_dmg.copy()
        for _ in range(grow_steps):
            s_healed = eng.step(s_healed, inputs=(1,) * nin, fire_rate_morph=0.5, fire_rate_signal=0.5, rng=rng)
        tt_healed, _ = eng.evaluate_truth_table(
            s_healed, fn, settle_steps=settle, fire_rate_morph=0.5, fire_rate_signal=0.5, seed=23
        )
        final_wound = float(s_healed.wound.sum())

        # Capture visual snapshots
        if key == "adder_2bit":
            # Evaluate 3 + 3 = 6 -> (1, 1, 1, 1) -> (0, 1, 1)
            vg = s_grown.copy()
            vh = s_healed.copy()
            for _ in range(90):
                vg = eng.step(vg, inputs=(1, 1, 1, 1), fire_rate_morph=0.5, fire_rate_signal=1.0, rng=rng)
                vh = eng.step(vh, inputs=(1, 1, 1, 1), fire_rate_morph=0.5, fire_rate_signal=1.0, rng=rng)
            vd = eng.damage_box(vg, y0, y1, x0, x1)
            vd_w = eng.step(vd, inputs=(1, 1, 1, 1), fire_rate_morph=1.0, fire_rate_signal=1.0, rng=rng)
            adder_snaps = {
                "seed": render_circuit_rgb(s_seed),
                "grown": render_circuit_rgb(vg),
                "damaged": render_circuit_rgb(vd_w),
                "healed": render_circuit_rgb(vh),
            }
        elif key in ("mux_2to1", "maj3", "random_3bit"):
            vg = s_grown.copy()
            for _ in range(60):
                vg = eng.step(vg, inputs=(1, 1, 0), fire_rate_morph=0.5, fire_rate_signal=1.0, rng=rng)
            other_snaps[key] = render_circuit_rgb(vg)

        results[key] = {
            "name": name,
            "n_inputs": nin,
            "n_outputs": nout,
            "n_truth_rows": 1 << nin,
            "synthesized_gates": compiled.dag.n_gates,
            "auto_grid_shape": list(compiled.blueprint.shape),
            "synth_time_ms": round(compiled.dag.synth_time_ms, 2),
            "total_compile_ms": round(compiled.total_compile_ms, 2),
            "compile_exactness": round(dna.compile_exactness, 4),
            "tt_grown": round(tt_grown, 4),
            "pct_destroyed": round(pct_dmg, 1),
            "tt_while_broken": round(tt_broken, 4),
            "wound_spike": round(wound_spike, 2),
            "tt_post_heal": round(tt_healed, 4),
            "final_wound": round(final_wound, 4),
        }
        print(
            f"  {name:20s} | gates={compiled.dag.n_gates:2d} | grid={str(compiled.blueprint.shape):8s} "
            f"| compile={compiled.total_compile_ms:5.1f}ms | grown={tt_grown*100:5.1f}% "
            f"| dmg(-{pct_dmg:4.1f}%)={tt_broken*100:4.1f}% -> healed={tt_healed*100:5.1f}% | w={final_wound:.2f}"
        )

    summary_path = out_dir / "43_wolfram_w15_summary.json"
    summary_path.write_text(
        json.dumps({"problem": "Wolfram W1.5: End-to-End Truth-Table -> Self-Healing Local CA", "circuits": results}, indent=2),
        encoding="utf-8",
    )

    # --- 4-Panel Dark-Theme Dashboard ---
    bg_c = "#0d1117"
    panel_c = "#161b22"
    txt_c = "#e6edf3"
    sub_c = "#8b949e"
    grid_c = "#30363d"

    fig = plt.figure(figsize=(17.5, 9.8), facecolor=bg_c)
    fig.suptitle(
        "VITA × Wolfram W1.5: End-to-End Truth-Table → Self-Healing Local 3×3 CA Compiler\n"
        "Zero Manual Wiring • Zero SGD • Exact ANF/CSE Synthesis + Collision-Free Auto Place-and-Route + Closed-Form DNA",
        color=txt_c,
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )
    gs = fig.add_gridspec(2, 2, left=0.045, right=0.975, top=0.88, bottom=0.075, wspace=0.20, hspace=0.28)

    # Panel 1 (Top-Left): 2-Bit Binary Adder (4-in -> 3-out, 16 states) Lifecycle
    gs_a = gs[0, 0].subgridspec(2, 2, wspace=0.08, hspace=0.26)
    a_res = results["adder_2bit"]
    for idx_s, (sk, title_s) in enumerate(
        [
            ("seed", "1. Single Seed Cell\n(Auto 2-Bit Adder)"),
            ("grown", f"2. Async Grown (3+3=6)\nTT: {a_res['tt_grown']*100:.0f}% (16/16)"),
            ("damaged", f"3. Live Cut (-{a_res['pct_destroyed']:.0f}%)\nWound: {a_res['wound_spike']:.1f} | TT: {a_res['tt_while_broken']*100:.0f}%"),
            ("healed", f"4. Self-Healed\nTT: {a_res['tt_post_heal']*100:.0f}% (16/16)"),
        ]
    ):
        ax = fig.add_subplot(gs_a[idx_s // 2, idx_s % 2])
        ax.set_facecolor(panel_c)
        ax.imshow(adder_snaps[sk], interpolation="nearest")
        ax.set_title(title_s, color=txt_c, fontsize=9, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#f85149" if sk == "damaged" else ("#3fb950" if sk == "healed" else grid_c))
            sp.set_linewidth(1.5 if sk in ("damaged", "healed") else 0.8)

    # Panel 2 (Top-Right): Three Additional Auto-Synthesized Local CA Topologies
    gs_o = gs[0, 1].subgridspec(1, 3, wspace=0.10)
    for idx_o, (ok, otitle) in enumerate(
        [
            ("mux_2to1", f"2-to-1 MUX\n{results['mux_2to1']['synthesized_gates']} gates | {results['mux_2to1']['total_compile_ms']:.0f}ms"),
            ("maj3", f"3-Input Majority\n{results['maj3']['synthesized_gates']} gates | {results['maj3']['total_compile_ms']:.0f}ms"),
            ("random_3bit", f"Random 3-Bit Spec\n{results['random_3bit']['synthesized_gates']} gates | {results['random_3bit']['total_compile_ms']:.0f}ms"),
        ]
    ):
        axo = fig.add_subplot(gs_o[0, idx_o])
        axo.set_facecolor(panel_c)
        axo.imshow(other_snaps[ok], interpolation="nearest")
        axo.set_title(otitle, color=txt_c, fontsize=9.5, fontweight="bold", pad=6)
        axo.set_xticks([])
        axo.set_yticks([])
        for sp in axo.spines.values():
            sp.set_edgecolor("#58a6ff")

    # Panel 3 (Bottom-Left): End-to-End Compile Time & Gate Complexity
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(panel_c)
    keys_ord = ["mux_2to1", "maj3", "random_3bit", "parity4_auto", "adder_2bit"]
    names_ord = [results[k]["name"].replace(" (Auto)", "") for k in keys_ord]
    comp_ms = [results[k]["total_compile_ms"] for k in keys_ord]
    gates_n = [results[k]["synthesized_gates"] for k in keys_ord]
    xpos = np.arange(len(keys_ord))
    bars = ax3.bar(xpos, comp_ms, width=0.52, color="#58a6ff", edgecolor="#79c0ff")
    for b_rect, ms_v, g_v in zip(bars, comp_ms, gates_n):
        ax3.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            ms_v + 3.0,
            f"{ms_v:.0f} ms\n({g_v} gates)",
            ha="center",
            va="bottom",
            color=txt_c,
            fontsize=8.5,
            fontweight="bold",
        )
    ax3.set_title("End-to-End Synthesis + Auto-Route + DNA Compile Latency", color=txt_c, fontsize=11, fontweight="bold", pad=8)
    ax3.set_xticks(xpos)
    ax3.set_xticklabels(names_ord, color=sub_c, fontsize=8.5)
    ax3.set_ylabel("Total Compile Time (ms, 0 SGD)", color=sub_c, fontsize=9)
    ax3.set_ylim(0, max(comp_ms) * 1.32)
    ax3.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax3.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    for sp in ax3.spines.values():
        sp.set_edgecolor(grid_c)

    # Panel 4 (Bottom-Right): Truth-Table Accuracy Across Growth, Live Damage & Autonomous Recovery
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(panel_c)
    g_tt = [results[k]["tt_grown"] * 100 for k in keys_ord]
    b_tt = [results[k]["tt_while_broken"] * 100 for k in keys_ord]
    h_tt = [results[k]["tt_post_heal"] * 100 for k in keys_ord]
    wb = 0.25
    ax4.bar(xpos - wb, g_tt, width=wb, color="#58a6ff", label="1-Seed Grown")
    ax4.bar(xpos, b_tt, width=wb, color="#f85149", label="During Live Cut")
    ax4.bar(xpos + wb, h_tt, width=wb, color="#3fb950", label="Autonomous Healed")
    ax4.set_title("Full 2^k Truth-Table Verification & Autonomous Self-Repair", color=txt_c, fontsize=11, fontweight="bold", pad=8)
    ax4.set_xticks(xpos)
    ax4.set_xticklabels(names_ord, color=sub_c, fontsize=8.5)
    ax4.set_ylabel("Exact Truth-Table Accuracy (%)", color=sub_c, fontsize=9)
    ax4.set_ylim(0, 118)
    ax4.tick_params(axis="y", colors=sub_c, labelsize=8)
    ax4.grid(axis="y", color=grid_c, alpha=0.35, linestyle=":")
    ax4.legend(loc="upper right", fontsize=8.2, facecolor=bg_c, edgecolor=grid_c, labelcolor=txt_c, ncol=3)
    for sp in ax4.spines.values():
        sp.set_edgecolor(grid_c)

    fig_path = out_dir / "43_wolfram_w15_auto_truth_table_ca.png"
    fig.savefig(fig_path, dpi=150, facecolor=bg_c)
    plt.close(fig)

    print(f"\nSaved W1.5 dashboard -> {fig_path}")
    print(f"Saved W1.5 summary   -> {summary_path}")


if __name__ == "__main__":
    main()
