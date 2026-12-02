"""Benchmark VITA v4 Tier-1 Learned Neural Language Organs (Wernicke 7.2M + Broca 16.4M) on 1M Nodes.

Evaluates:
  1. 10 Functional / Negation / Paraphrase Comprehension Queries (Wernicke Neural Reranking)
     including the exact live failure prompts ("what part of the body does the thinking" -> Brain,
     "what part of the body is does the thinking" -> Brain, etc.)
  2. Broca Neural Speech Motor + Efference-Copy Verification Brake (warm vs concise style + 0.0 truth_wound)
  3. End-to-End CPU Latency (warm-session Wernicke + Broca on 1,000,000 real concepts)

Generates:
  - outputs/35_vita_v4_neural_language_benchmark.png
  - outputs/35_vita_v4_neural_language_summary.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.language.vita_chat_engine import VitaChatEngine

DB_PATH = Path("data/vita_world_1m.vita_db")
OUT_PNG = Path("outputs/35_vita_v4_neural_language_benchmark.png")
OUT_JSON = Path("outputs/35_vita_v4_neural_language_summary.json")

FUNCTIONAL_TESTS = [
    ("what part of the body does the thinking", ["brain"]),
    ("what part of the body is does the thinking", ["brain"]),
    ("what organ pumps blood through the human body", ["heart"]),
    ("what organ helps humans breathe air", ["lung"]),
    ("what organ digests food in the body", ["stomach", "digest"]),
    ("what green pigment makes plant leaves green", ["chlorophyll", "photosynthesis"]),
    ("what force pulls objects toward the earth", ["gravity"]),
    ("what layer of gases surrounds the earth", ["atmosphere"]),
    ("what star is at the center of our solar system", ["sun"]),
    ("what molecule carries genetic instructions in living things", ["dna", "deoxyribonucleic"]),
]


def run_benchmark() -> Dict[str, object]:
    eng = VitaChatEngine(db_path=DB_PATH, default_style="warm_mentor", auto_adapt_style=False, use_broca_speech=True)
    # Warm up lazy-loaded neural models once so per-turn latency reflects real interactive chat
    _ = eng.chat("what is gravity?")

    passed = 0
    broca_used = 0
    wound_zero = 0
    lats: List[float] = []
    rows: List[Dict[str, object]] = []

    for q, exp in FUNCTIONAL_TESTS:
        rep = eng.chat(q)
        low = rep.text.lower()
        ok = (rep.intent == "INFORM_SYNTHESIZE") and any(w in low for w in exp) and (rep.audit.truth_wound == 0.0)
        passed += int(ok)
        wound_zero += int(rep.audit.truth_wound == 0.0)
        used_b = bool((rep.attention or {}).get("speech_source") == "broca_v4")
        broca_used += int(used_b)
        lats.append(rep.latency_ms)
        rows.append({
            "query": q,
            "ok": ok,
            "broca_v4_used": used_b,
            "truth_wound": rep.audit.truth_wound,
            "latency_ms": round(rep.latency_ms, 2),
            "active_nodes": rep.active_nodes_touched,
            "reply": rep.text[:180],
        })

    # Broca Style Conditioning Check: same fact under warm_mentor vs concise_engineer
    eng.set_style("warm_mentor")
    r_warm = eng.chat("Tell me about Mars")
    eng.set_style("concise_engineer")
    r_conc = eng.chat("Tell me about Mars")
    style_diff_ok = (r_warm.text != r_conc.text) and ("mars" in r_warm.text.lower()) and ("mars" in r_conc.text.lower()) and (r_warm.audit.truth_wound == 0.0) and (r_conc.audit.truth_wound == 0.0)

    eng.close()

    summary = {
        "functional_wernicke_qa": {
            "passed": passed,
            "total": len(FUNCTIONAL_TESTS),
            "accuracy_pct": round(100.0 * passed / len(FUNCTIONAL_TESTS), 1),
            "truth_wound_zero_pct": round(100.0 * wound_zero / len(FUNCTIONAL_TESTS), 1),
            "broca_speech_pass_rate_pct": round(100.0 * broca_used / len(FUNCTIONAL_TESTS), 1),
            "mean_latency_ms": round(float(np.mean(lats)), 2),
        },
        "broca_style_conditioning": {
            "passed": style_diff_ok,
            "warm_reply": r_warm.text[:180],
            "concise_reply": r_conc.text[:180],
            "warm_ms": round(r_warm.latency_ms, 2),
            "concise_ms": round(r_conc.latency_ms, 2),
        },
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 2-panel dashboard
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        f"VITA v4 Tier-1 Neural Language (Wernicke 7.2M + Broca 16.4M on 1M Concepts) — {passed}/{len(FUNCTIONAL_TESTS)} ({summary['functional_wernicke_qa']['accuracy_pct']}%)",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(axis="y", color="#334155", alpha=0.45, linestyle="--")

    m_lbls = ["Functional &\nNegation QA", "Efference Brake\n(wound=0.0)", "Broca Neural\nSpeech Verified", "Broca Style\nAdaptation"]
    m_vals = [
        summary["functional_wernicke_qa"]["accuracy_pct"],
        summary["functional_wernicke_qa"]["truth_wound_zero_pct"],
        summary["functional_wernicke_qa"]["broca_speech_pass_rate_pct"],
        100.0 if style_diff_ok else 0.0,
    ]
    cols = ["#38bdf8", "#34d399", "#a78bfa", "#fbbf24"]
    b1 = ax1.bar(m_lbls, m_vals, color=cols, width=0.56)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)", color="#cbd5e1")
    ax1.set_title("1. VITA v4 Learned Neural Language Metrics", color="#f8fafc", fontweight="bold", pad=10)
    for bar, v in zip(b1, m_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="#f8fafc", fontweight="bold", fontsize=10)

    xs = np.arange(1, len(rows) + 1)
    bar_cols = ["#34d399" if r["ok"] else "#f87171" for r in rows]
    ax2.bar(xs, lats, color=bar_cols, width=0.62)
    ax2.axhline(summary["functional_wernicke_qa"]["mean_latency_ms"], color="#38bdf8", linestyle="--", linewidth=1.6, label=f"Mean: {summary['functional_wernicke_qa']['mean_latency_ms']:.1f} ms")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"Q{i}" for i in xs])
    ax2.set_xlabel("Functional / Negation Query # (1M Nodes, 100% CPU)", color="#cbd5e1")
    ax2.set_ylabel("Warm-Session Latency (ms)", color="#cbd5e1")
    ax2.set_title("2. Per-Query Wernicke + Broca CPU Latency", color="#f8fafc", fontweight="bold", pad=10)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n" + "=" * 76)
    print(f"VITA v4 NEURAL LANGUAGE BENCHMARK: {passed}/{len(FUNCTIONAL_TESTS)} ({summary['functional_wernicke_qa']['accuracy_pct']}%) | Mean {summary['functional_wernicke_qa']['mean_latency_ms']} ms")
    print(f"  Efference Brake (wound=0): {wound_zero}/{len(FUNCTIONAL_TESTS)} | Broca speech verified: {broca_used}/{len(FUNCTIONAL_TESTS)} | Style diff: {style_diff_ok}")
    print("=" * 76)
    for r in rows:
        st = "PASS" if r["ok"] else "MISS"
        btag = "BROCA" if r["broca_v4_used"] else "SAFE-FB"
        print(f"[{st}|{btag:7s}|{r['latency_ms']:5.1f}ms] {r['query']}")
        print(f"   -> {r['reply']}")
    print(f"\n[Style Warm]    {r_warm.text[:140]}")
    print(f"[Style Concise] {r_conc.text[:140]}")
    return summary


if __name__ == "__main__":
    run_benchmark()
