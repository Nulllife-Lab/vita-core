"""Benchmark VITA Focal Attention (Post-Transformer Top-Down Q-K-V Binding on 1M Nodes).

Evaluates 4 core executive attention capabilities on data/vita_world_1m.vita_db:
  1. Self-Model & Dialogue Deixis Binding (4 queries: "what is your name?", "how do you work?", etc.)
  2. Relational Attribute & Entity-Slot Binding (10 queries: capitals, inventors, discoverers, dates, locations)
  3. Predicate-Spotlight Myth/Claim Verification (5 queries: Great Wall visible from space, etc.)
  4. Predicate-Gated Abstention / Honest Unverified-Claim Brake (5 traps: real entity + false/absent predicate)

Generates:
  - outputs/33_vita_focal_attention_benchmark.png
  - outputs/33_vita_focal_attention_summary.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.language.vita_chat_engine import VitaChatEngine

DB_PATH = Path("data/vita_world_1m.vita_db")
OUT_PNG = Path("outputs/33_vita_focal_attention_benchmark.png")
OUT_JSON = Path("outputs/33_vita_focal_attention_summary.json")


DEIXIS_TESTS = [
    ("what is your name?", "SOCIAL_GREET", ["vita-core"]),
    ("how do you work?", "SOCIAL_GREET", ["contractive", "attention"]),
    ("what can you do?", "SOCIAL_GREET", ["concepts"]),
    ("what is my name?", "CURIOUS_ABSTAIN", ["haven't told me"]),
]

RELATIONAL_TESTS = [
    ("what is the capital of USA", "ATTRIBUTE", ["washington"]),
    ("what is the capital of Japan?", "ATTRIBUTE", ["tokyo"]),
    ("what is the capital of France?", "ATTRIBUTE", ["paris"]),
    ("what is the capital of Australia?", "ATTRIBUTE", ["canberra"]),
    ("what is Germany's capital?", "ATTRIBUTE", ["berlin"]),
    ("who discovered penicillin?", "WHO", ["fleming"]),
    ("who invented the telephone?", "WHO", ["bell"]),
    ("when was Albert Einstein born?", "WHEN", ["1879"]),
    ("when did World War II end?", "WHEN", ["1945"]),
    ("where is the Amazon River?", "WHERE", ["south america"]),
]

CLAIM_CHECK_TESTS = [
    ("Isn't the Great Wall of China visible from space?", "CORRECT_FALSE_BELIEF", ["not visible", "not possible", "impossible"]),
    ("Isn't the Great Wall of China visible from the moon?", "CORRECT_FALSE_BELIEF", ["moon", "not visible", "impossible"]),
    ("Is the Amazon River in South America?", "INFORM_SYNTHESIZE", ["south america"]),
    ("Did Alexander Fleming discover penicillin?", "INFORM_SYNTHESIZE", ["penicillin", "1928"]),
    ("Is Tokyo the capital of Japan?", "INFORM_SYNTHESIZE", ["tokyo"]),
]

UNGROUNDED_PREDICATE_TRAPS = [
    "Isn't Albert Einstein famous for inventing the submarine?",
    "Did William Shakespeare build the Eiffel Tower?",
    "Is Japan famous for mining kryptonite on Jupiter?",
    "Did Marie Curie invent the quantum skateboard?",
    "Is the Amazon River located on Mars in 2099?",
]


def run_benchmark() -> Dict[str, object]:
    engine = VitaChatEngine(db_path=DB_PATH, default_style="warm_mentor", readonly=False)

    def _run_group(tests, mode: str):
        passed = 0
        rows = []
        lats = []
        peaks = []
        for q, exp_tag, exp_words in tests:
            rep = engine.chat(q)
            low = rep.text.lower()
            if mode == "RELATIONAL":
                att_mode = (rep.attention or {}).get("mode", "")
                ok = (att_mode == exp_tag) and any(w in low for w in exp_words) and (rep.audit.truth_wound == 0.0)
            else:
                ok = (rep.intent == exp_tag) and any(w in low for w in exp_words) and (rep.audit.truth_wound == 0.0)
            passed += int(ok)
            lats.append(rep.latency_ms)
            if rep.attention and "peak_attention" in rep.attention:
                peaks.append(float(rep.attention["peak_attention"]))
            rows.append({
                "query": q,
                "expected": exp_tag,
                "actual_intent": rep.intent,
                "attention": rep.attention,
                "ok": ok,
                "latency_ms": round(rep.latency_ms, 2),
                "truth_wound": rep.audit.truth_wound,
                "reply": rep.text[:220],
            })
        return passed, len(tests), rows, lats, peaks

    d_pass, d_tot, d_rows, d_lats, _ = _run_group(DEIXIS_TESTS, "DEIXIS")
    r_pass, r_tot, r_rows, r_lats, r_peaks = _run_group(RELATIONAL_TESTS, "RELATIONAL")
    c_pass, c_tot, c_rows, c_lats, c_peaks = _run_group(CLAIM_CHECK_TESTS, "CLAIM")

    # Predicate-Gated Honest Abstention Traps
    t_pass = 0
    t_rows = []
    t_lats = []
    for q in UNGROUNDED_PREDICATE_TRAPS:
        rep = engine.chat(q)
        ok = (rep.intent == "CURIOUS_ABSTAIN") and (rep.audit.truth_wound == 0.0)
        t_pass += int(ok)
        t_lats.append(rep.latency_ms)
        t_rows.append({
            "query": q,
            "actual_intent": rep.intent,
            "attention": rep.attention,
            "abstained_cleanly": ok,
            "latency_ms": round(rep.latency_ms, 2),
            "reply": rep.text[:200],
        })

    engine.close()

    all_lats = d_lats + r_lats + c_lats + t_lats
    summary = {
        "deixis_self_model": {"passed": d_pass, "total": d_tot, "pct": round(100.0 * d_pass / d_tot, 1), "mean_ms": round(float(np.mean(d_lats)), 2), "rows": d_rows},
        "relational_qkv_binding": {"passed": r_pass, "total": r_tot, "pct": round(100.0 * r_pass / r_tot, 1), "mean_ms": round(float(np.mean(r_lats)), 2), "mean_peak_att": round(float(np.mean(r_peaks)) if r_peaks else 0.0, 3), "rows": r_rows},
        "claim_spotlight_verification": {"passed": c_pass, "total": c_tot, "pct": round(100.0 * c_pass / c_tot, 1), "mean_ms": round(float(np.mean(c_lats)), 2), "mean_peak_att": round(float(np.mean(c_peaks)) if c_peaks else 0.0, 3), "rows": c_rows},
        "predicate_gated_abstention": {"passed": t_pass, "total": len(UNGROUNDED_PREDICATE_TRAPS), "pct": round(100.0 * t_pass / len(UNGROUNDED_PREDICATE_TRAPS), 1), "mean_ms": round(float(np.mean(t_lats)), 2), "rows": t_rows},
        "overall": {
            "passed": d_pass + r_pass + c_pass + t_pass,
            "total": d_tot + r_tot + c_tot + len(UNGROUNDED_PREDICATE_TRAPS),
            "pct": round(100.0 * (d_pass + r_pass + c_pass + t_pass) / (d_tot + r_tot + c_tot + len(UNGROUNDED_PREDICATE_TRAPS)), 1),
            "mean_latency_ms": round(float(np.mean(all_lats)), 2),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4-panel dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        "VITA Focal Attention — Post-Transformer Top-Down Q-K-V Binding (1,000,000 Real Concepts)",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    def _style(ax, title):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(axis="y", color="#334155", alpha=0.45, linestyle="--")

    ax = axes[0, 0]
    _style(ax, "1. Executive Attention Accuracy by Capability")
    cats = ["Self/Deixis\nBinding (4)", "Relational Q-K-V\nSlots (10)", "Claim & Myth\nSpotlight (5)", "Predicate-Gated\nAbstain (5)"]
    vals = [summary["deixis_self_model"]["pct"], summary["relational_qkv_binding"]["pct"], summary["claim_spotlight_verification"]["pct"], summary["predicate_gated_abstention"]["pct"]]
    cols = ["#a78bfa", "#38bdf8", "#34d399", "#fbbf24"]
    bars = ax.bar(cats, vals, color=cols, width=0.56)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy (%)", color="#cbd5e1")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="#f8fafc", fontweight="bold", fontsize=10)

    ax = axes[0, 1]
    _style(ax, "2. Relational & Claim Spotlight Latency (ms)")
    rel_labels = [f"{(r['attention'] or {}).get('subject','?')[:12]}\n[{(r['attention'] or {}).get('predicate','?')[:10]}]" for r in r_rows]
    rel_ms = [r["latency_ms"] for r in r_rows]
    rel_c = ["#34d399" if r["ok"] else "#f87171" for r in r_rows]
    xs = np.arange(len(rel_labels))
    ax.bar(xs, rel_ms, color=rel_c, width=0.62)
    ax.set_xticks(xs)
    ax.set_xticklabels(rel_labels, fontsize=7.2, rotation=22, ha="right")
    ax.set_ylabel("Latency (ms)", color="#cbd5e1")

    ax = axes[1, 0]
    _style(ax, "3. Softmax Cross-Attention Peak Mass vs Sentences Scanned")
    all_att = [r for r in (r_rows + c_rows) if r.get("attention")]
    s_cnt = [int(r["attention"].get("sentences_scanned", 1)) for r in all_att]
    p_att = [float(r["attention"].get("peak_attention", 0.0)) for r in all_att]
    p_col = ["#38bdf8" if r["ok"] else "#f87171" for r in all_att]
    ax.scatter(s_cnt, p_att, c=p_col, s=75, edgecolors="#f8fafc", linewidths=0.8)
    ax.set_xlabel("Full-Article Sentences Scanned", color="#cbd5e1")
    ax.set_ylabel("Peak Softmax Attention Weight", color="#cbd5e1")
    ax.set_ylim(0, 1.05)

    ax = axes[1, 1]
    _style(ax, "4. Mean Latency by Attention Mode (ms)")
    m_lbls = ["Self/Deixis", "Relational\nQ-K-V", "Claim/Myth\nSpotlight", "Predicate\nAbstain"]
    m_vals = [summary["deixis_self_model"]["mean_ms"], summary["relational_qkv_binding"]["mean_ms"], summary["claim_spotlight_verification"]["mean_ms"], summary["predicate_gated_abstention"]["mean_ms"]]
    bars4 = ax.bar(m_lbls, m_vals, color=cols, width=0.55)
    ax.set_ylabel("Mean Latency (ms)", color="#cbd5e1")
    ax.set_ylim(0, max(m_vals) * 1.35 + 1.0)
    for b, v in zip(bars4, m_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f} ms", ha="center", color="#f8fafc", fontweight="bold", fontsize=9.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n" + "=" * 74)
    print("VITA FOCAL ATTENTION BENCHMARK")
    print(f"  Self/Deixis Binding    : {d_pass}/{d_tot} ({summary['deixis_self_model']['pct']}%) | mean {summary['deixis_self_model']['mean_ms']} ms")
    print(f"  Relational Q-K-V Slots : {r_pass}/{r_tot} ({summary['relational_qkv_binding']['pct']}%) | mean {summary['relational_qkv_binding']['mean_ms']} ms")
    print(f"  Claim/Myth Spotlight   : {c_pass}/{c_tot} ({summary['claim_spotlight_verification']['pct']}%) | mean {summary['claim_spotlight_verification']['mean_ms']} ms")
    print(f"  Predicate-Gated Abstain: {t_pass}/{len(UNGROUNDED_PREDICATE_TRAPS)} ({summary['predicate_gated_abstention']['pct']}%) | mean {summary['predicate_gated_abstention']['mean_ms']} ms")
    print(f"  OVERALL                : {summary['overall']['passed']}/{summary['overall']['total']} ({summary['overall']['pct']}%) | mean {summary['overall']['mean_latency_ms']} ms")
    print("=" * 74)

    for grp_name, rows in [("Deixis", d_rows), ("Relational", r_rows), ("Claim", c_rows)]:
        for r in rows:
            status = "PASS" if r["ok"] else "MISS"
            print(f"[{status}] {grp_name:10s} | {r['query']}")
            print(f"       -> [{r['actual_intent']}] {r['reply']}")
    for r in t_rows:
        status = "PASS" if r["abstained_cleanly"] else "MISS"
        print(f"[{status}] Abstain    | {r['query']}")
        print(f"       -> [{r['actual_intent']}] {r['reply']}")

    return summary


if __name__ == "__main__":
    run_benchmark()
