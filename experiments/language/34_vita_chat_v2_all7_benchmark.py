"""Benchmark VITA-Chat v2: All 7 Cognitive & Conversational Features on 1,000,000 Real Concepts.

Tests:
  F1. Continuous 128-D Semantic Meaning Space & Auto-Mined Aliases (4 queries)
  F2. Recursive Multi-Hop Chained Reasoning A -> B -> C (4 queries)
  F3. True Multi-Turn Discourse Memory: implicit carryover, subject swap, disambiguation, reframing (6 checks)
  F4. Clean Answer Distillation & Wikipedia Boilerplate Removal (3 checks)
  F5. Commonsense & Everyday Causal Reasoning + Practical Guidance (5 queries)
  F6. Cross-Session Persistent Episodic Memory & Online NNLS StyleProsodyDNA Adaptation (3 checks)
  F7. Natural Conversational Learning & Active Curiosity Follow-Up (3 checks)

Generates:
  - outputs/34_vita_chat_v2_all7_benchmark.png
  - outputs/34_vita_chat_v2_all7_summary.json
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
OUT_PNG = Path("outputs/34_vita_chat_v2_all7_benchmark.png")
OUT_JSON = Path("outputs/34_vita_chat_v2_all7_summary.json")


def run_benchmark() -> Dict[str, object]:
    results: Dict[str, Dict[str, object]] = {}
    all_rows: List[Dict[str, object]] = []

    def _record(feat: str, name: str, ok: bool, ms: float, preview: str):
        all_rows.append({"feature": feat, "check": name, "ok": ok, "latency_ms": round(ms, 2), "preview": preview[:180]})

    # Clean any leftover test rows from prior runs
    eng = VitaChatEngine(db_path=DB_PATH, default_style="warm_mentor", auto_adapt_style=False)
    eng.db.con.execute("DELETE FROM user_facts WHERE name_lower LIKE '%helios%' OR name_lower LIKE '%favorite programming%'")
    eng.db.con.execute("DELETE FROM episodes")
    eng.db.con.commit()

    # ------------------------------------------------------------------
    # F1: 128-D Continuous Semantic Meaning Space & Auto-Mined Aliases
    # ------------------------------------------------------------------
    f1_tests = [
        ("Tell me about the Red Planet", ["mars"]),
        ("What is the Big Apple?", ["new york"]),
        ("What green pigment makes plant leaves green?", ["chlorophyll", "photosynthesis"]),
        ("What organ pumps blood through the human body?", ["heart", "blood"]),
    ]
    f1_pass, f1_lats = 0, []
    for q, exp in f1_tests:
        r = eng.chat(q)
        ok = (r.intent == "INFORM_SYNTHESIZE") and any(w in r.text.lower() for w in exp) and (r.audit.truth_wound == 0.0)
        f1_pass += int(ok)
        f1_lats.append(r.latency_ms)
        _record("F1_Semantic", q, ok, r.latency_ms, r.text)
    results["F1_semantic_space"] = {"passed": f1_pass, "total": len(f1_tests), "pct": round(100 * f1_pass / len(f1_tests), 1), "mean_ms": round(float(np.mean(f1_lats)), 2)}

    # ------------------------------------------------------------------
    # F2: Recursive Multi-Hop Chained Reasoning (A -> B -> C)
    # ------------------------------------------------------------------
    f2_tests = [
        ("What river flows through the capital of France?", ["seine", "paris"]),
        ("What country was the discoverer of penicillin born in?", ["scot", "fleming"]),
        ("When was the inventor of the telephone born?", ["1847", "bell"]),
        ("What is the population of the capital of Japan?", ["tokyo", "million"]),
    ]
    f2_pass, f2_lats = 0, []
    for q, exp in f2_tests:
        r = eng.chat(q)
        low = r.text.lower()
        ok = (r.intent == "INFORM_SYNTHESIZE") and all(w in low for w in exp) and (r.audit.truth_wound == 0.0)
        f2_pass += int(ok)
        f2_lats.append(r.latency_ms)
        _record("F2_MultiHop", q, ok, r.latency_ms, r.text)
    results["F2_multihop_chains"] = {"passed": f2_pass, "total": len(f2_tests), "pct": round(100 * f2_pass / len(f2_tests), 1), "mean_ms": round(float(np.mean(f2_lats)), 2)}

    # ------------------------------------------------------------------
    # F3: True Multi-Turn Discourse Memory
    # ------------------------------------------------------------------
    f3_pass, f3_lats = 0, []
    # 3a. Implicit subject carryover (no pronoun!)
    _ = eng.chat("Tell me about Japan")
    r_imp = eng.chat("What is the capital?")
    ok = ("tokyo" in r_imp.text.lower()) and (r_imp.audit.truth_wound == 0.0)
    f3_pass += int(ok); f3_lats.append(r_imp.latency_ms)
    _record("F3_Discourse", "Implicit carryover: Japan -> What is the capital?", ok, r_imp.latency_ms, r_imp.text)

    # 3b. Predicate carryover / subject swap (France -> What about Germany? -> And Australia?)
    _ = eng.chat("What is the capital of France?")
    r_sw1 = eng.chat("What about Germany?")
    ok = ("berlin" in r_sw1.text.lower()) and (r_sw1.audit.truth_wound == 0.0)
    f3_pass += int(ok); f3_lats.append(r_sw1.latency_ms)
    _record("F3_Discourse", "Predicate swap: capital(France) -> What about Germany?", ok, r_sw1.latency_ms, r_sw1.text)

    r_sw2 = eng.chat("And Australia?")
    ok = ("canberra" in r_sw2.text.lower()) and (r_sw2.audit.truth_wound == 0.0)
    f3_pass += int(ok); f3_lats.append(r_sw2.latency_ms)
    _record("F3_Discourse", "Predicate swap: -> And Australia?", ok, r_sw2.latency_ms, r_sw2.text)

    # 3c. Mid-chat entity disambiguation ("Python" -> "No, I meant Python the snake")
    _ = eng.chat("Tell me about Python")
    r_dis = eng.chat("No, I meant Python the snake")
    ok = any(w in r_dis.text.lower() for w in ("snake", "reptile", "pythonidae", "genus")) and (r_dis.audit.truth_wound == 0.0)
    f3_pass += int(ok); f3_lats.append(r_dis.latency_ms)
    _record("F3_Discourse", "Disambiguation: No, I meant Python the snake", ok, r_dis.latency_ms, r_dis.text)

    # 3d. On-demand reframing ("Make it shorter" & "Give me bullet points")
    _ = eng.chat("Tell me about Photosynthesis")
    r_sh = eng.chat("Make it shorter")
    ok = ("tl;dr" in r_sh.text.lower()) and (r_sh.audit.truth_wound == 0.0)
    f3_pass += int(ok); f3_lats.append(r_sh.latency_ms)
    _record("F3_Discourse", "Reframing: Make it shorter", ok, r_sh.latency_ms, r_sh.text)

    r_bul = eng.chat("Give me bullet points")
    ok = ("•" in r_bul.text) and (r_bul.audit.truth_wound == 0.0)
    f3_pass += int(ok); f3_lats.append(r_bul.latency_ms)
    _record("F3_Discourse", "Reframing: Give me bullet points", ok, r_bul.latency_ms, r_bul.text)
    results["F3_discourse_memory"] = {"passed": f3_pass, "total": 6, "pct": round(100 * f3_pass / 6, 1), "mean_ms": round(float(np.mean(f3_lats)), 2)}

    # ------------------------------------------------------------------
    # F4: Clean Answer Distillation & Boilerplate Removal
    # ------------------------------------------------------------------
    f4_pass, f4_lats = 0, []
    r_fr = eng.chat("What is the capital of France?")
    ok = ("paris" in r_fr.text.lower()) and ("this article is about" not in r_fr.text.lower())
    f4_pass += int(ok); f4_lats.append(r_fr.latency_ms)
    _record("F4_Distill", "No boilerplate on capital of France", ok, r_fr.latency_ms, r_fr.text)

    r_tk = eng.chat("Is Tokyo the capital of Japan?")
    ok = ("tokyo" in r_tk.text.lower()) and ("for the current capital" not in r_tk.text.lower())
    f4_pass += int(ok); f4_lats.append(r_tk.latency_ms)
    _record("F4_Distill", "No boilerplate on Is Tokyo capital of Japan", ok, r_tk.latency_ms, r_tk.text)

    r_jp = eng.chat("What is the capital of Japan?")
    ok = ("tokyo" in r_jp.text.lower()) and (r_jp.text.lower().count("biggest city") <= 1)
    f4_pass += int(ok); f4_lats.append(r_jp.latency_ms)
    _record("F4_Distill", "No redundant duplicate sentence on capital of Japan", ok, r_jp.latency_ms, r_jp.text)
    results["F4_answer_distillation"] = {"passed": f4_pass, "total": 3, "pct": round(100 * f4_pass / 3, 1), "mean_ms": round(float(np.mean(f4_lats)), 2)}

    # ------------------------------------------------------------------
    # F5: Commonsense & Everyday Causal Reasoning
    # ------------------------------------------------------------------
    f5_tests = [
        ("Why do onions make you cry?", ["sulfur", "gas", "tear"]),
        ("Why is the sky blue?", ["rayleigh", "scatter"]),
        ("Why does ice float on water?", ["dense", "density", "lattice"]),
        ("What is a hammer used for?", ["nail", "tool"]),
        ("I'm tired and have a big exam tomorrow, what should I do?", ["sleep", "recall"]),
    ]
    f5_pass, f5_lats = 0, []
    for q, exp in f5_tests:
        r = eng.chat(q)
        ok = (r.intent == "INFORM_SYNTHESIZE") and any(w in r.text.lower() for w in exp) and (r.audit.truth_wound == 0.0)
        f5_pass += int(ok); f5_lats.append(r.latency_ms)
        _record("F5_Commonsense", q, ok, r.latency_ms, r.text)
    results["F5_commonsense_causal"] = {"passed": f5_pass, "total": len(f5_tests), "pct": round(100 * f5_pass / len(f5_tests), 1), "mean_ms": round(float(np.mean(f5_lats)), 2)}

    # ------------------------------------------------------------------
    # F6: Cross-Session Episodic Memory & Online NNLS Style Adaptation
    # ------------------------------------------------------------------
    eng.close()
    # Brand-new session instance to verify TRUE cross-session episodic recall!
    eng2 = VitaChatEngine(db_path=DB_PATH, default_style="warm_mentor", auto_adapt_style=True)
    f6_pass, f6_lats = 0, []

    r_ep1 = eng2.chat("What were we talking about earlier?")
    ok = any(w in r_ep1.text.lower() for w in ("mars", "france", "japan", "photosynthesis", "onions", "exam"))
    f6_pass += int(ok); f6_lats.append(r_ep1.latency_ms)
    _record("F6_EpisodicStyle", "Cross-session recall: What were we talking about earlier?", ok, r_ep1.latency_ms, r_ep1.text)

    r_ep2 = eng2.chat("Did we talk about Mars?")
    ok = r_ep2.text.lower().startswith("yes")
    f6_pass += int(ok); f6_lats.append(r_ep2.latency_ms)
    _record("F6_EpisodicStyle", "Cross-session recall: Did we talk about Mars?", ok, r_ep2.latency_ms, r_ep2.text)

    # Online NNLS StyleProsodyDNA adaptation from terse prompts (0.0% forgetting)
    w_before = eng2.active_style_weights["concise_engineer"]
    for terse_q in ("tldr gravity", "brief dna", "short coffee", "quick mars"):
        r_t = eng2.chat(terse_q)
        f6_lats.append(r_t.latency_ms)
    w_after = eng2.active_style_weights["concise_engineer"]
    persisted = eng2.episodic.load_style_weights()
    ok = (w_after > w_before + 0.15) and (persisted is not None)
    f6_pass += int(ok)
    _record("F6_EpisodicStyle", f"Online NNLS style adapt concise: {w_before:.2f} -> {w_after:.2f}", ok, float(np.mean(f6_lats[-4:])), f"weights={eng2.active_style_weights}")
    results["F6_episodic_and_style"] = {"passed": f6_pass, "total": 3, "pct": round(100 * f6_pass / 3, 1), "mean_ms": round(float(np.mean(f6_lats)), 2), "concise_shift": [round(w_before, 3), round(w_after, 3)]}

    # ------------------------------------------------------------------
    # F7: Natural Conversational Learning & Active Curiosity
    # ------------------------------------------------------------------
    f7_pass, f7_lats = 0, []
    r_unk = eng2.chat("Tell me about Project Helios")
    ok_cur = (r_unk.intent == "CURIOUS_ABSTAIN") and (eng2.pending_curiosity_topic is not None)
    r_ans = eng2.chat("It is an offline edge robotics controller written in Rust.")
    ok_learn = (r_ans.intent == "TEACH_MEMORY")
    r_rec = eng2.chat("What is Project Helios?")
    ok_rec = ("rust" in r_rec.text.lower()) and (r_rec.audit.truth_wound == 0.0)
    f7_pass += int(ok_cur and ok_learn); f7_lats.append(r_ans.latency_ms)
    _record("F7_CuriosityLearn", "Active curiosity capture without 'Remember that'", ok_cur and ok_learn, r_ans.latency_ms, r_ans.text)
    f7_pass += int(ok_rec); f7_lats.append(r_rec.latency_ms)
    _record("F7_CuriosityLearn", "Recall curiosity-taught fact: Project Helios", ok_rec, r_rec.latency_ms, r_rec.text)

    r_nat = eng2.chat("Actually, my favorite programming language is Rust")
    r_nat_rec = eng2.chat("What is my favorite programming language?")
    ok_nat = (r_nat.intent == "TEACH_MEMORY") and ("rust" in r_nat_rec.text.lower())
    f7_pass += int(ok_nat); f7_lats.append(r_nat_rec.latency_ms)
    _record("F7_CuriosityLearn", "Natural correction: Actually, my favorite language is Rust", ok_nat, r_nat_rec.latency_ms, r_nat_rec.text)
    results["F7_curiosity_learning"] = {"passed": f7_pass, "total": 3, "pct": round(100 * f7_pass / 3, 1), "mean_ms": round(float(np.mean(f7_lats)), 2)}

    # Clean benchmark test personal facts & profile so user starts fresh
    eng2.db.con.execute("DELETE FROM user_facts WHERE name_lower LIKE '%helios%' OR name_lower LIKE '%favorite programming%'")
    eng2.db.con.execute("DELETE FROM user_profile WHERE key = 'learned_style_weights'")
    eng2.db.con.commit()
    eng2.close()

    tot_pass = sum(v["passed"] for v in results.values())
    tot_all = sum(v["total"] for v in results.values())
    mean_all_ms = round(float(np.mean([r["latency_ms"] for r in all_rows])), 2)

    summary = {
        "overall": {"passed": tot_pass, "total": tot_all, "pct": round(100.0 * tot_pass / tot_all, 1), "mean_latency_ms": mean_all_ms},
        "features": results,
        "rows": all_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 2-panel crisp dashboard
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        f"VITA-Chat v2 — All 7 Features Verified on 1,000,000 Real Concepts ({tot_pass}/{tot_all} = {summary['overall']['pct']}% | Mean {mean_all_ms} ms)",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(axis="x", color="#334155", alpha=0.45, linestyle="--")

    f_labels = [
        "F1: 128-D Semantic Space (4)",
        "F2: 2-Hop Chained Reasoning (4)",
        "F3: Multi-Turn Discourse (6)",
        "F4: Answer Distillation (3)",
        "F5: Commonsense Causal (5)",
        "F6: Episodic + Auto-Style (3)",
        "F7: Curiosity Learning (3)",
    ]
    f_keys = [
        "F1_semantic_space", "F2_multihop_chains", "F3_discourse_memory",
        "F4_answer_distillation", "F5_commonsense_causal", "F6_episodic_and_style", "F7_curiosity_learning",
    ]
    f_pcts = [results[k]["pct"] for k in f_keys]
    f_ms = [results[k]["mean_ms"] for k in f_keys]
    cols = ["#38bdf8", "#818cf8", "#34d399", "#2dd4bf", "#fbbf24", "#f472b6", "#a78bfa"]

    y = np.arange(len(f_labels))
    ax1.barh(y, f_pcts, color=cols, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(f_labels, color="#f8fafc", fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Pass Rate (%)", color="#cbd5e1")
    ax1.set_title("1. Feature Pass Rate Across All 7 Capabilities", color="#f8fafc", fontweight="bold", pad=10)
    for yi, p in zip(y, f_pcts):
        ax1.text(p + 1.8, yi, f"{p:.1f}%", va="center", color="#f8fafc", fontweight="bold", fontsize=9.5)

    ax2.barh(y, f_ms, color=cols, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"F{i+1}" for i in range(7)], color="#f8fafc", fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(f_ms) * 1.32 + 2.0)
    ax2.set_xlabel("Mean End-to-End Latency (ms, 100% CPU)", color="#cbd5e1")
    ax2.set_title("2. Mean CPU Latency per Feature (1M Nodes)", color="#f8fafc", fontweight="bold", pad=10)
    for yi, lv in zip(y, f_ms):
        ax2.text(lv + 0.4, yi, f"{lv:.2f} ms", va="center", color="#f8fafc", fontweight="bold", fontsize=9.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n" + "=" * 76)
    print(f"VITA-CHAT v2 (ALL 7 FEATURES) BENCHMARK: {tot_pass}/{tot_all} ({summary['overall']['pct']}%) | Mean {mean_all_ms} ms")
    for k, lbl in zip(f_keys, f_labels):
        v = results[k]
        print(f"  {lbl:34s}: {v['passed']}/{v['total']} ({v['pct']:5.1f}%) | {v['mean_ms']:5.2f} ms")
    print("=" * 76)
    for r in all_rows:
        st = "PASS" if r["ok"] else "MISS"
        print(f"[{st}] {r['feature']:16s} | {r['check']}")
        if not r["ok"]:
            print(f"       -> {r['preview']}")
    return summary


if __name__ == "__main__":
    run_benchmark()
