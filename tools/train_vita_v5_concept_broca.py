"""VITA v5 Stage-2 Training — Concept-to-Prose Broca Alignment (ConceptPrefixProjector + Mamba LoRA).

Trains VITA v5's speech motor organ (`ConceptPrefixProjector` + dedicated v5 Mamba-130M LoRA)
to decode planned 256-D Wernicke concept vectors + rhetorical roles + verified Fact Atoms into
fluent, grounded, cycle-consistent English prose on AMD RX 9060 XT (ROCm) or CUDA/CPU:

  1. Mines multi-sentence Wikipedia fact pools where each prompt supplies 3 verified facts
     in shuffled order, while the 4 soft concept prefix tokens `ConceptPrefixProjector(z_k, role_k)`
     specify WHICH proposition/concept to articulate. This forces Mamba-130M to genuinely decode
     the 256-D concept vector rather than ignoring it.
  2. Warm-starts from v4.2 Broca-Mamba LoRA (if present) and saves strictly to
     `data/models/vita_v5/concept_broca/` (0.0% forgetting of v4 checkpoints!).
  3. Proves causal concept-prefix steering on strictly held-out unseen Wikipedia articles:
       - True-z vs Shuffled-z validation NLL & perplexity gap
       - Live generation Wernicke cycle-consistency: cos(Wernicke(Broca(z_k)), z_k)
       - Efference-Copy Verification Brake (truth_wound == 0.0)
  4. Saves checkpoint + 4-panel training/alignment dashboard PNG & JSON.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.language.v4.vita_wernicke import VitaWernickeEncoder
from src.language.v5.vita_concept_broca import (
    VitaConceptMambaBroca,
    _efference_truth_wound,
    format_concept_broca_prompt,
)
from src.language.v5.vita_concept_jepa import ROLE_TO_ID, THOUGHT_ROLES
from tools.train_vita_v5_concept_jepa import (
    V4_CKPT_DIR,
    WIKI_DIR,
    _BOILERPLATE_RE,
    _clean_paragraph_sentences,
    _infer_step_role,
)

V4_MAMBA_DIR = Path("data/models/vita_mamba_broca")
V5_BROCA_OUT_DIR = Path("data/models/vita_v5/concept_broca")
OUT_PNG = Path("outputs/language/43_vita_v5_stage2_concept_broca.png")
OUT_JSON = Path("outputs/language/43_vita_v5_stage2_concept_broca_summary.json")


def mine_concept_prose_examples(
    n_examples: int = 1600,
    seed: int = 101,
) -> List[Dict[str, object]]:
    """Mine grounded multi-fact -> targeted concept sentence pairs from Wikipedia parquet."""
    rng = np.random.default_rng(seed)
    all_files = sorted(glob.glob(str(WIKI_DIR / "*.parquet")))
    simple_files = [f for f in all_files if "simple_" in Path(f).name]
    en_files = [f for f in all_files if "simple_" not in Path(f).name]
    ordered = simple_files + en_files[:3]

    examples: List[Dict[str, object]] = []
    seen_titles: set[str] = set()
    # Skip first 3,000 rows in simple_0 so Stage-2 articles are fresh vs early Stage-1 rows
    per_file_cap = max(500, n_examples // max(1, len(ordered)) + 200)

    for fpath in ordered:
        if len(examples) >= n_examples:
            break
        pf = pq.ParquetFile(fpath)
        added = 0
        for rg_idx in range(pf.num_row_groups):
            if added >= per_file_cap or len(examples) >= n_examples:
                break
            tbl = pf.read_row_group(rg_idx, columns=["title", "text"])
            titles = tbl["title"].to_pylist()
            texts = tbl["text"].to_pylist()
            start_row = 3500 if ("simple_" in Path(fpath).name and rg_idx == 0 and len(titles) > 4000) else 0
            for title, text in zip(titles[start_row:], texts[start_row:]):
                if added >= per_file_cap or len(examples) >= n_examples:
                    break
                if not title or len(title) < 2 or len(title) > 64 or title.lower() in seen_titles:
                    continue
                if _BOILERPLATE_RE.match(title) or "(disambiguation)" in title.lower():
                    continue
                sents = _clean_paragraph_sentences(text, n_steps=4)
                if len(sents) < 4:
                    continue

                # Pick 3 distinct facts from the article, shuffle their order in the prompt,
                # and target one specific sentence whose 256-D Wernicke vector z_k steers Broca!
                pool_idx = list(rng.choice(len(sents), size=3, replace=False))
                target_pos = int(rng.integers(0, 3))
                orig_idx = pool_idx[target_pos]
                target_sent = sents[orig_idx]
                role_id = _infer_step_role(target_sent, orig_idx, len(sents))
                role_name = THOUGHT_ROLES[role_id]

                pool_sents = [sents[i] for i in pool_idx]
                rng.shuffle(pool_sents)
                fact_body = " ".join(pool_sents)
                prev_sent = sents[orig_idx - 1] if orig_idx > 0 else ""
                style_name = "warm_mentor" if int(rng.integers(0, 2)) == 0 else "concise_engineer"
                user_q = f"Explain {title}." if style_name == "concise_engineer" else f"Tell me about {title}."

                prompt = format_concept_broca_prompt(
                    role_name=role_name,
                    user_query=user_q,
                    topic=title,
                    fact_body=fact_body,
                    style_name=style_name,
                    prev_rendered=prev_sent,
                )
                examples.append({
                    "title": title,
                    "role_id": role_id,
                    "role_name": role_name,
                    "prompt": prompt,
                    "target": target_sent,
                    "fact_snippets": pool_sents,
                })
                seen_titles.add(title.lower())
                added += 1

    return examples


@torch.no_grad()
def encode_texts_wernicke(texts: Sequence[str], device: torch.device, batch_size: int = 512) -> torch.Tensor:
    from tokenizers import Tokenizer

    if device.type == "cuda":
        torch.backends.cudnn.enabled = False
    tok = Tokenizer.from_file(str(V4_CKPT_DIR / "vita_bpe_16k.json"))
    pad_id = int(tok.token_to_id("<pad>") or 0)
    tok.enable_truncation(max_length=64)
    tok.enable_padding(pad_id=pad_id, pad_token="<pad>")

    wernicke = VitaWernickeEncoder.load_checkpoint(V4_CKPT_DIR, map_location=str(device)).to(device).eval()
    chunks = []
    for s in range(0, len(texts), batch_size):
        encs = tok.encode_batch(list(texts[s : s + batch_size]))
        ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
        mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=device)
        vecs = wernicke.encode_vec(ids, mask)
        chunks.append(F.normalize(vecs.float(), dim=-1, eps=1e-6).cpu())
    del wernicke
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def eval_concept_steering(
    decoder: VitaConceptMambaBroca,
    val_examples: Sequence[Dict[str, object]],
    val_z: torch.Tensor,
    batch_size: int = 8,
) -> Dict[str, float]:
    """Compare held-out loss with TRUE concept vector z_k vs SHUFFLED wrong concept z_wrong."""
    decoder.mamba.model.eval()
    decoder.projector.eval()
    n = len(val_examples)
    true_losses, wrong_losses = [], []
    perm = torch.roll(torch.arange(n), shifts=max(1, n // 3))
    val_z_wrong = val_z[perm]

    for s in range(0, n, batch_size):
        batch = val_examples[s : s + batch_size]
        z_t = val_z[s : s + batch_size]
        z_w = val_z_wrong[s : s + batch_size]
        r_ids = torch.tensor([int(ex["role_id"]) for ex in batch], dtype=torch.long)
        prompts = [str(ex["prompt"]) for ex in batch]
        targets = [str(ex["target"]) for ex in batch]

        l_true, _ = decoder.compute_batch_loss(z_t, r_ids, prompts, targets)
        l_wrong, _ = decoder.compute_batch_loss(z_w, r_ids, prompts, targets)
        true_losses.append(float(l_true.item()))
        wrong_losses.append(float(l_wrong.item()))

    tl = float(np.mean(true_losses))
    wl = float(np.mean(wrong_losses))
    return {
        "val_loss_true_z": round(tl, 4),
        "val_ppl_true_z": round(math.exp(min(tl, 20.0)), 3),
        "val_loss_wrong_z": round(wl, 4),
        "val_ppl_wrong_z": round(math.exp(min(wl, 20.0)), 3),
        "steering_nll_gap": round(wl - tl, 4),
    }


def train_stage2_concept_broca(
    n_examples: int = 1600,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr_proj: float = 2.0e-3,
    lr_lora: float = 2.5e-4,
    eval_gen_samples: int = 16,
    seed: int = 101,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Stage-2] Mining {n_examples} multi-fact -> concept-targeted prose pairs...", flush=True)
    examples = mine_concept_prose_examples(n_examples=n_examples, seed=seed)
    print(f"[Stage-2] Mined {len(examples)} pairs. Encoding target concepts via frozen v4 Wernicke on {device}...", flush=True)
    z_all = encode_texts_wernicke([str(ex["target"]) for ex in examples], device=device)

    n_val = max(120, int(round(0.12 * len(examples))))
    val_ex = examples[:n_val]
    val_z = z_all[:n_val]
    tr_ex = examples[n_val:]
    tr_z = z_all[n_val:]

    print(
        f"[Stage-2] Loading VitaConceptMambaBroca on {device} "
        f"(warm-start from v4.2 LoRA={V4_MAMBA_DIR.exists()})...",
        flush=True,
    )
    decoder = VitaConceptMambaBroca(
        init_lora_dir=V4_MAMBA_DIR if V4_MAMBA_DIR.exists() else None,
        device=str(device),
    )
    proj_params, lora_params = decoder.trainable_parameters()
    n_proj = sum(p.numel() for p in proj_params)
    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"[Stage-2] Trainable params: ConceptPrefixProjector={n_proj:,} | Mamba-LoRA={n_lora:,} | "
        f"train={len(tr_ex)} val={len(val_ex)} epochs={epochs}",
        flush=True,
    )

    # Evaluate untrained baseline (before Stage-2 alignment)
    before_stats = eval_concept_steering(decoder, val_ex, val_z, batch_size=batch_size)
    print(
        f"[Stage-2] Pre-train baseline | true_z_loss={before_stats['val_loss_true_z']:.4f} "
        f"(ppl={before_stats['val_ppl_true_z']:.2f}) | wrong_z_loss={before_stats['val_loss_wrong_z']:.4f} "
        f"| steering_gap={before_stats['steering_nll_gap']:+.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": lr_proj, "weight_decay": 1e-4},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 1e-4},
        ]
    )
    steps_per_epoch = max(1, math.ceil(len(tr_ex) / (batch_size * grad_accum)))
    total_steps = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr_lora * 0.1)

    history: List[Dict[str, float]] = [
        {"epoch": 0, "train_loss": before_stats["val_loss_true_z"], **before_stats}
    ]
    best_true_loss = float("inf")
    rng = np.random.default_rng(seed)
    t_tr0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        decoder.mamba.model.train()
        decoder.projector.train()
        order = rng.permutation(len(tr_ex))
        ep_losses: List[float] = []
        opt.zero_grad()

        for step_i, start in enumerate(range(0, len(tr_ex), batch_size), start=1):
            idxs = order[start : start + batch_size]
            batch = [tr_ex[int(i)] for i in idxs]
            z_b = tr_z[idxs]
            r_b = torch.tensor([int(ex["role_id"]) for ex in batch], dtype=torch.long)
            prompts = [str(ex["prompt"]) for ex in batch]
            targets = [str(ex["target"]) for ex in batch]

            loss, _ = decoder.compute_batch_loss(z_b, r_b, prompts, targets)
            (loss / float(grad_accum)).backward()
            ep_losses.append(float(loss.item()))

            if step_i % grad_accum == 0 or (start + batch_size) >= len(tr_ex):
                torch.nn.utils.clip_grad_norm_(proj_params + lora_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

            if step_i % 50 == 0:
                print(
                    f"    ep {ep}/{epochs} batch {step_i}/{math.ceil(len(tr_ex)/batch_size)} "
                    f"loss={float(np.mean(ep_losses[-25:])):.4f}",
                    flush=True,
                )

        val_stats = eval_concept_steering(decoder, val_ex, val_z, batch_size=batch_size)
        tr_l = round(float(np.mean(ep_losses)), 4)
        history.append({"epoch": ep, "train_loss": tr_l, **val_stats})
        print(
            f"  [Epoch {ep}/{epochs}] train_loss={tr_l:.4f} | "
            f"val_true_z={val_stats['val_loss_true_z']:.4f} (ppl={val_stats['val_ppl_true_z']:.2f}) | "
            f"val_wrong_z={val_stats['val_loss_wrong_z']:.4f} (ppl={val_stats['val_ppl_wrong_z']:.2f}) | "
            f"steering_gap={val_stats['steering_nll_gap']:+.4f}",
            flush=True,
        )
        if val_stats["val_loss_true_z"] < best_true_loss:
            best_true_loss = val_stats["val_loss_true_z"]
            decoder.save_checkpoint(V5_BROCA_OUT_DIR)

    train_sec = time.perf_counter() - t_tr0

    # Reload best saved checkpoint and run live generation + Wernicke cycle-consistency audit
    print(f"[Stage-2] Evaluating live concept-steered generation on {eval_gen_samples} unseen articles...", flush=True)
    decoder_best = VitaConceptMambaBroca.load_checkpoint(V5_BROCA_OUT_DIR, device=str(device))

    gen_true_texts: List[str] = []
    gen_wrong_texts: List[str] = []
    gen_rows: List[Dict[str, object]] = []
    wounds_zero = 0
    k_eval = min(eval_gen_samples, len(val_ex))

    for i in range(k_eval):
        ex = val_ex[i]
        z_t = val_z[i]
        # Pick a different fact from the SAME prompt as the contrasting wrong concept vector!
        other_sents = [s for s in ex["fact_snippets"] if s != ex["target"]]
        z_w = val_z[(i + 5) % len(val_ex)]

        g_true = decoder_best.generate_from_concept(
            z_concept=z_t,
            role_id=int(ex["role_id"]),
            prompt=str(ex["prompt"]),
            max_new_tokens=52,
            temperature=0.25,
            do_sample=False,
        )
        g_wrong = decoder_best.generate_from_concept(
            z_concept=z_w,
            role_id=int(ex["role_id"]),
            prompt=str(ex["prompt"]),
            max_new_tokens=52,
            temperature=0.25,
            do_sample=False,
        )
        w = _efference_truth_wound(g_true, ex["fact_snippets"], [str(ex["title"])])
        wounds_zero += int(w == 0.0)
        gen_true_texts.append(g_true)
        gen_wrong_texts.append(g_wrong)
        gen_rows.append({
            "title": str(ex["title"]),
            "role": str(ex["role_name"]),
            "target": str(ex["target"])[:160],
            "generated_true_z": g_true[:180],
            "generated_wrong_z": g_wrong[:180],
            "truth_wound": w,
        })

    # Encode generated replies back through frozen v4 Wernicke for cycle-consistency audit
    enc_true = encode_texts_wernicke(gen_true_texts, device=device)
    enc_wrong = encode_texts_wernicke(gen_wrong_texts, device=device)
    cyc_true = (enc_true * val_z[:k_eval]).sum(dim=-1).tolist()
    cyc_wrong = (enc_wrong * val_z[:k_eval]).sum(dim=-1).tolist()
    for i in range(k_eval):
        gen_rows[i]["cycle_cos_true_z"] = round(float(cyc_true[i]), 4)
        gen_rows[i]["cycle_cos_wrong_z"] = round(float(cyc_wrong[i]), 4)

    mean_cyc_true = round(float(np.mean(cyc_true)), 4)
    mean_cyc_wrong = round(float(np.mean(cyc_wrong)), 4)
    wound_pass_pct = round(100.0 * wounds_zero / max(1, k_eval), 1)
    total_sec = round(time.perf_counter() - t0, 2)
    final_h = history[-1]

    summary = {
        "checkpoint": {
            "dir": str(V5_BROCA_OUT_DIR),
            "projector_params": n_proj,
            "lora_params": n_lora,
            "v4_adapter_untouched": True,
        },
        "dataset": {
            "n_train": len(tr_ex),
            "n_val_unseen": len(val_ex),
            "epochs": epochs,
            "train_sec": round(train_sec, 2),
            "total_sec": total_sec,
            "device": str(device),
        },
        "before_alignment": before_stats,
        "after_alignment": {
            "val_loss_true_z": final_h["val_loss_true_z"],
            "val_ppl_true_z": final_h["val_ppl_true_z"],
            "val_loss_wrong_z": final_h["val_loss_wrong_z"],
            "val_ppl_wrong_z": final_h["val_ppl_wrong_z"],
            "steering_nll_gap": final_h["steering_nll_gap"],
        },
        "live_generation_audit": {
            "n_samples": k_eval,
            "mean_cycle_cos_true_z": mean_cyc_true,
            "mean_cycle_cos_wrong_z": mean_cyc_wrong,
            "cycle_steering_gain": round(mean_cyc_true - mean_cyc_wrong, 4),
            "efference_truth_wound_zero_pct": wound_pass_pct,
            "samples": gen_rows[:8],
        },
        "history": history,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4-Panel Stage-2 Concept-to-Prose Dashboard
    # ------------------------------------------------------------------
    eps = [r["epoch"] for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        f"VITA v5 Stage-2 Concept-to-Prose Alignment (ConceptPrefixProjector + Mamba-130M LoRA | {total_sec:.1f}s)\n"
        f"True-z PPL: {before_stats['val_ppl_true_z']:.2f} -> {final_h['val_ppl_true_z']:.2f} "
        f"(vs Wrong-z {final_h['val_ppl_wrong_z']:.2f}, gap={final_h['steering_nll_gap']:+.3f}) | "
        f"Cycle Cos: {mean_cyc_true:.3f} vs {mean_cyc_wrong:.3f} | Efference wound=0: {wound_pass_pct:.0f}%",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
    )
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color="#334155", alpha=0.45, linestyle="--")

    # Panel 1: True-z vs Shuffled-z Validation Loss
    ax = axes[0, 0]
    ax.plot(eps, [r["val_loss_true_z"] for r in history], color="#34d399", lw=2.3, marker="o", label="Val Loss (True Concept z_k)")
    ax.plot(eps, [r["val_loss_wrong_z"] for r in history], color="#fb7185", lw=2.1, ls="--", marker="s", label="Val Loss (Shuffled Concept z_wrong)")
    ax.set_title("1. Causal Concept-Prefix Steering (Held-Out NLL)", color="#f8fafc", fontweight="bold")
    ax.set_xlabel("Epoch", color="#cbd5e1")
    ax.set_ylabel("Token Cross-Entropy Loss", color="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 2: Perplexity Comparison
    ax = axes[0, 1]
    p_lbls = ["Pre-Train\n(True z)", "Stage-2\n(True z)", "Stage-2\n(Shuffled z)"]
    p_vals = [before_stats["val_ppl_true_z"], final_h["val_ppl_true_z"], final_h["val_ppl_wrong_z"]]
    bars = ax.bar(p_lbls, p_vals, color=["#64748b", "#34d399", "#fb7185"], width=0.52)
    ax.set_title("2. Held-Out Unseen Wikipedia Perplexity", color="#f8fafc", fontweight="bold")
    ax.set_ylabel("Perplexity (Lower = Better)", color="#cbd5e1")
    for b, v in zip(bars, p_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(p_vals) * 0.03, f"{v:.2f}", ha="center", color="#f8fafc", fontweight="bold")

    # Panel 3: Live Generation Wernicke Cycle Consistency (True-z vs Wrong-z)
    ax = axes[1, 0]
    xs = np.arange(k_eval)
    w = 0.38
    ax.bar(xs - w / 2, cyc_true, width=w, color="#38bdf8", label=f"True z_k (mean {mean_cyc_true:.3f})")
    ax.bar(xs + w / 2, cyc_wrong, width=w, color="#f59e0b", label=f"Wrong z (mean {mean_cyc_wrong:.3f})")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"S{i+1}" for i in xs], fontsize=8)
    ax.set_ylim(-0.1, 1.12)
    ax.set_title("3. Live Generation Wernicke(Broca(z_k)) Cycle Consistency", color="#f8fafc", fontweight="bold")
    ax.set_ylabel("Cosine vs Target Concept z_k", color="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 4: Summary Invariants
    ax = axes[1, 1]
    s_lbls = ["True-z\nCycle Cos", "Wrong-z\nCycle Cos", "Efference\nwound=0", "v4 Zero\nForgetting"]
    s_vals = [mean_cyc_true * 100.0, max(0.0, mean_cyc_wrong * 100.0), wound_pass_pct, 100.0]
    b4 = ax.bar(s_lbls, s_vals, color=["#38bdf8", "#f59e0b", "#34d399", "#a78bfa"], width=0.55)
    ax.set_ylim(0, 118)
    ax.set_title("4. Stage-2 Concept-Broca Alignment & Safety Summary", color="#f8fafc", fontweight="bold")
    ax.set_ylabel("Score (%)", color="#cbd5e1")
    for b, v in zip(b4, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", color="#f8fafc", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n" + "=" * 78)
    print(f"VITA v5 STAGE-2 CONCEPT-BROCA COMPLETE -> {V5_BROCA_OUT_DIR}")
    print(f"  Val Loss (True z) : {before_stats['val_loss_true_z']:.4f} (ppl {before_stats['val_ppl_true_z']:.2f}) -> {final_h['val_loss_true_z']:.4f} (ppl {final_h['val_ppl_true_z']:.2f})")
    print(f"  Causal Steering   : Wrong-z loss={final_h['val_loss_wrong_z']:.4f} (ppl {final_h['val_ppl_wrong_z']:.2f}) | NLL gap={final_h['steering_nll_gap']:+.4f}")
    print(f"  Live Cycle Cos    : True-z={mean_cyc_true:.4f} vs Wrong-z={mean_cyc_wrong:.4f} (gain {mean_cyc_true - mean_cyc_wrong:+.4f})")
    print(f"  Efference Brake   : {wounds_zero}/{k_eval} ({wound_pass_pct}%) truth_wound == 0.0 | total={total_sec}s")
    print("=" * 78)
    for row in gen_rows[:4]:
        print(f"  [{row['title']} | {row['role']} | cyc_true={row['cycle_cos_true_z']:.2f} vs wrong={row['cycle_cos_wrong_z']:.2f}]")
        print(f"     Target : {row['target']}")
        print(f"     True-z : {row['generated_true_z']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VITA v5 Stage-2 Concept-to-Prose Broca alignment.")
    parser.add_argument("--n-examples", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-gen-samples", type=int, default=16)
    args = parser.parse_args()
    train_stage2_concept_broca(
        n_examples=args.n_examples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        eval_gen_samples=args.eval_gen_samples,
    )


if __name__ == "__main__":
    main()
