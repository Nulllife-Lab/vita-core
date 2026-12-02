"""Audit VITA v5 Stage-2 Rust+wgpu Concept-Broca (Mamba-130M) training & Wernicke cycle-consistency.

Reads `outputs/language/45_vita_v5_rust_stage2_broca_summary.json`, encodes the live Vulkan-generated
`generated_true_z` vs `generated_wrong_z` sentences through frozen v4 Wernicke on CPU, verifies
causal concept steering + cycle-consistency + factual grounding, and renders a 4-panel dashboard.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tools.train_vita_v5_concept_broca import encode_texts_wernicke


def token_set(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def jaccard(a: str, b: str) -> float:
    sa, sb = token_set(a), token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def main() -> None:
    summary_p = Path("outputs/language/45_vita_v5_rust_stage2_broca_summary.json")
    z_p = Path("data/models/vita_v5/stage2_concept_broca_z.safetensors")
    data_p = Path("data/models/vita_v5/stage2_concept_broca.json")

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    z_all = load_file(str(z_p))["z_targets"].float()
    raw_examples = json.loads(data_p.read_text(encoding="utf-8"))

    samples = summary["samples"]
    k = len(samples)
    val_idxs = [int(s.get("val_idx", i)) for i, s in enumerate(samples)]
    wrong_idxs = [int(s.get("wrong_idx", (i + 1) % len(raw_examples))) for i, s in enumerate(samples)]
    z_targets = z_all[val_idxs]
    z_wrongs = z_all[wrong_idxs]

    gen_true_texts = [s["generated_true_z"] for s in samples]
    gen_wrong_texts = [s["generated_wrong_z"] for s in samples]
    tgt_texts = [s["target"] for s in samples]
    wtgt_texts = [s.get("wrong_target", "") for s in samples]

    z_gen_true = encode_texts_wernicke(gen_true_texts, device=torch.device("cpu"))
    z_gen_wrong = encode_texts_wernicke(gen_wrong_texts, device=torch.device("cpu"))
    z_tgt_check = encode_texts_wernicke(tgt_texts, device=torch.device("cpu"))

    # Match vs mismatch cosine across both z_A and z_B on the EXACT SAME unseen 3-fact prompt!
    cos_true = (z_gen_true * z_targets).sum(dim=-1).numpy()
    cos_wrong = (z_gen_wrong * z_targets).sum(dim=-1).numpy()
    cos_b_on_b = (z_gen_wrong * z_wrongs).sum(dim=-1).numpy()
    cos_self = (z_tgt_check * z_targets).sum(dim=-1).numpy()

    jac_true = np.array([jaccard(g, t) for g, t in zip(gen_true_texts, tgt_texts)], dtype=np.float32)
    jac_wrong = np.array([jaccard(g, t) for g, t in zip(gen_wrong_texts, tgt_texts)], dtype=np.float32)
    jac_b_on_b = np.array([jaccard(g, t) for g, t in zip(gen_wrong_texts, wtgt_texts)], dtype=np.float32)

    # Check factual grounding against the 3-fact context prompt (efference-copy check)
    context_grounding = []
    for i, s in enumerate(samples):
        ctx_toks = token_set(raw_examples[val_idxs[i]]["prompt"])
        gen_toks = token_set(s["generated_true_z"])
        if gen_toks:
            context_grounding.append(len(gen_toks & ctx_toks) / float(len(gen_toks)))
        else:
            context_grounding.append(0.0)

    audit = {
        "n_samples": k,
        "wernicke_self_check_cos": float(cos_self.mean()),
        "mean_true_z_cycle_cos": float(cos_true.mean()),
        "mean_wrong_z_cycle_cos": float(cos_wrong.mean()),
        "mean_b_on_b_cycle_cos": float(cos_b_on_b.mean()),
        "cycle_cos_gain": float((cos_true - cos_wrong).mean()),
        "true_beats_wrong_count": int((cos_true > cos_wrong).sum()),
        "mean_true_z_jaccard": float(jac_true.mean()),
        "mean_wrong_z_jaccard": float(jac_wrong.mean()),
        "mean_b_on_b_jaccard": float(jac_b_on_b.mean()),
        "mean_context_grounding_ratio": float(np.mean(context_grounding)),
        "per_sample": [
            {
                "title": samples[i]["title"],
                "role": samples[i]["role"],
                "cos_true_z": float(cos_true[i]),
                "cos_wrong_z": float(cos_wrong[i]),
                "cos_b_on_b": float(cos_b_on_b[i]),
                "jaccard_true_z": float(jac_true[i]),
                "jaccard_wrong_z": float(jac_wrong[i]),
                "jaccard_b_on_b": float(jac_b_on_b[i]),
                "context_grounding": float(context_grounding[i]),
            }
            for i in range(k)
        ],
    }

    summary["wernicke_audit"] = audit
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render crisp 4-panel dashboard
    hist = summary["history"]
    eps = [h["epoch"] for h in hist]
    tr_loss = [h["train_loss"] for h in hist]
    val_t_ppl = [h["val_ppl_true_z"] for h in hist]
    val_w_ppl = [h["val_ppl_wrong_z"] for h in hist]
    gaps = [h["steering_nll_gap"] for h in hist]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=140)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.grid(alpha=0.22, linestyle="--")

    # Panel 1: Held-Out Unseen Perplexity (True-z vs Wrong-z)
    ax = axes[0, 0]
    ax.plot(eps, val_t_ppl, "o-", color="#3fb950", lw=2.4, ms=7, label="True Concept z* (target)")
    ax.plot(eps, val_w_ppl, "s--", color="#f85149", lw=2.0, ms=6, label="Shuffled Wrong Concept z")
    ax.set_title("1. Unseen 3-Fact Selection Perplexity (Lower = Better)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch (Vulkan RX 9060 XT)")
    ax.set_ylabel("Held-Out Perplexity")
    ax.set_xticks(eps)
    ax.legend(frameon=False)
    for x, y in zip(eps, val_t_ppl):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center", color="#3fb950", fontsize=8.5)
    for x, y in zip(eps, val_w_ppl):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", color="#f85149", fontsize=8.5)

    # Panel 2: Causal Concept-Steering NLL Gap (Wrong-z minus True-z)
    ax = axes[0, 1]
    colors = ["#58a6ff" if g >= 0 else "#f85149" for g in gaps]
    bars = ax.bar(eps, gaps, color=colors, width=0.55, edgecolor="#c9d1d9", linewidth=0.7)
    ax.axhline(0.0, color="#8b949e", lw=1.0)
    ax.set_title("2. Causal Concept-Steering NLL Gap (Wrong-z - True-z)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("NLL Gap (nats, >0 proves concept steering)")
    ax.set_xticks(eps)
    for b, g in zip(bars, gaps):
        ax.text(b.get_x() + b.get_width() / 2, g + max(gaps) * 0.03, f"+{g:.3f}", ha="center", va="bottom", fontsize=9, color="#e6edf3")

    # Panel 3: Live Wernicke Cycle-Consistency on 12 Unseen Articles
    ax = axes[1, 0]
    x_idx = np.arange(k)
    w = 0.38
    ax.bar(x_idx - w / 2, cos_true, width=w, color="#3fb950", label=f"True-z Gen (mean={cos_true.mean():.3f})")
    ax.bar(x_idx + w / 2, cos_wrong, width=w, color="#f85149", alpha=0.85, label=f"Wrong-z Gen (mean={cos_wrong.mean():.3f})")
    ax.set_title("3. Live Wernicke Cycle-Consistency: cos(Wernicke(Gen), z*)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Unseen Wikipedia Validation Articles")
    ax.set_ylabel("Wernicke Concept Cosine")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([s["title"][:10] for s in samples], rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=False, loc="upper right")

    # Panel 4: Summary Metrics & Architecture Card
    ax = axes[1, 1]
    ax.axis("off")
    card = (
        f"VITA v5 Stage-2 Concept-Broca (Pure Rust + wgpu)\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"GPU Backend      : {summary['adapter']} ({summary['backend']})\n"
        f"Backbone         : Frozen Mamba-130M (0.0% Forgetting)\n"
        f"Trainable Params : {summary['projector_params']:,} Projector + {summary['lora_params']:,} LoRA\n"
        f"Dataset          : {summary['n_train']} train / {summary['n_val']} unseen val (3-fact Wiki)\n"
        f"Total Wall Time  : {summary['total_sec']:.1f}s ({summary['epochs']} epochs)\n"
        f"\n"
        f"Held-Out Steering Results:\n"
        f"  • True-z PPL   : {summary['before_true_z_ppl']:.2f}  →  {summary['after_true_z_ppl']:.2f}\n"
        f"  • Wrong-z PPL  : {summary['after_wrong_z_ppl']:.2f}  (gap = {summary['steering_nll_gap']:+.4f} nats)\n"
        f"\n"
        f"Live Generation Wernicke Cycle Audit (12 unseen):\n"
        f"  • True-z Cycle Cos  : {audit['mean_true_z_cycle_cos']:.4f}\n"
        f"  • Wrong-z Cycle Cos : {audit['mean_wrong_z_cycle_cos']:.4f}  (Δ = {audit['cycle_cos_gain']:+.4f})\n"
        f"  • True > Wrong Wins : {audit['true_beats_wrong_count']}/{k}\n"
        f"  • Target Jaccard    : {audit['mean_true_z_jaccard']:.3f} (True-z) vs {audit['mean_wrong_z_jaccard']:.3f} (Wrong-z)\n"
        f"  • Context Grounding : {audit['mean_context_grounding_ratio']*100:.1f}% tokens grounded in facts"
    )
    ax.text(
        0.04, 0.94, card,
        va="top", ha="left",
        fontfamily="monospace", fontsize=9.3, color="#e6edf3",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#0d1117", edgecolor="#30363d", lw=1.2),
    )

    fig.suptitle(
        "VITA v5 Stage-2: Pure Rust + wgpu Concept-Steered Mamba-130M Broca",
        fontsize=13.5, fontweight="bold", color="#f0f6fc", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = Path("outputs/language/45_vita_v5_rust_stage2_broca.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("==============================================================================")
    print("VITA v5 STAGE-2 WERNICKE CYCLE-CONSISTENCY AUDIT")
    print(f"  True-z  Wernicke Cycle Cos : {audit['mean_true_z_cycle_cos']:.4f} | Jaccard={audit['mean_true_z_jaccard']:.3f}")
    print(f"  Wrong-z Wernicke Cycle Cos : {audit['mean_wrong_z_cycle_cos']:.4f} | Jaccard={audit['mean_wrong_z_jaccard']:.3f}")
    print(f"  Cycle Gain (True - Wrong)  : {audit['cycle_cos_gain']:+.4f} | Wins={audit['true_beats_wrong_count']}/{k}")
    print(f"  Context Grounding Ratio    : {audit['mean_context_grounding_ratio']*100:.1f}%")
    print(f"  Dashboard saved -> {out_png}")
    print("==============================================================================")


if __name__ == "__main__":
    main()
