"""Local AMD ROCm GPU Trainer: VITA Broca-Mamba (130M SSM + LoRA) + Closed-Loop GRPO Self-Play.

Runs 100% locally on your AMD Radeon RX 9060 XT (ROCm 7.2.1 PyTorch) — zero Colab needed!

Two-Stage Biological Training Pipeline:
  Stage A — Real Human Dialogue LoRA Warmup (~3-6 min on RX 9060 XT):
      Streams real human conversations & grounded QA (Dolly-15k + CoQA + OASST1 + local 1M .vita_db)
      to teach frozen Mamba-130M VITA's [STYLE | INTENT | AFFECT | Prev | User | Facts] -> VITA:
      control interface without any rigid single-template collapse.
  Stage B — Closed-Loop VITA Biological Self-Play (GRPO over your 1,000,000-node .vita_db):
      Broca-Mamba generates G=4 candidate replies per real concept query ->
      VITA's own trained Wernicke (7.2M) + Closed-Loop Efference-Copy Brake grade every reply live on:
        1. Efference-Copy Truthfulness (truth_wound == 0.0 -> +1.0, invented number -> -1.5)
        2. Wernicke Listener Support   (P_SUPPORTS(query, reply) -> +1.2, CONTRADICTS -> -0.6)
        3. Fluidity & Style Alignment  (anti-repetition, anti-boilerplate, style brevity match)
      Updates ONLY the ~2.9M LoRA weights via group-relative policy gradient (GRPO) with KL tether!

Outputs:
  - data/models/vita_mamba_broca/mamba_lora.safetensors + mamba_broca_config.json
  - outputs/36_vita_mamba_selfplay.png + outputs/36_vita_mamba_selfplay_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

_HF_CACHE = Path("data/hf_cache").resolve()
if _HF_CACHE.exists():
    os.environ["HF_HOME"] = str(_HF_CACHE)
    os.environ["HF_HUB_CACHE"] = str(_HF_CACHE / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(_HF_CACHE / "datasets")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.language.biological_text_engine import AffectState
from src.language.vita_chat_engine import chat_efference_audit
from src.language.vita_db import tokenize_clean
from src.language.v4.vita_mamba_broca import (
    MambaBrocaConfig,
    VitaMambaBroca,
    format_vita_mamba_prompt,
    get_lora_state_dict,
)
from src.language.v4.vita_v4_runtime import VitaV4NeuralRuntime

DB_PATH = Path("data/vita_world_1m.vita_db")
OUT_DIR = Path("data/models/vita_mamba_broca")
OUT_PNG = Path("outputs/36_vita_mamba_selfplay.png")
OUT_JSON = Path("outputs/36_vita_mamba_selfplay_summary.json")

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_STUTTER_RE = re.compile(r"\b([a-zA-Z]{3,})\s+\1\b", re.I)


def build_stage_a_dialogue_data(
    db_path: Path,
    max_dolly: int = 8000,
    max_coqa: int = 12000,
    max_oasst: int = 6000,
    max_local_wiki: int = 6000,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Build real, varied human conversational pairs (prompt, natural_reply)."""
    from datasets import load_dataset

    rng = random.Random(seed)
    pairs: List[Tuple[str, str]] = []

    def _aff(style: str, intent: str = "INFORM_SYNTHESIZE") -> AffectState:
        if intent == "CORRECT_FALSE_BELIEF":
            return AffectState(0.55, 0.95, -0.20, 0.35, True)
        if style == "concise_engineer":
            return AffectState(0.24, 0.92, 0.45, 0.24, False)
        return AffectState(0.16, 0.94, 0.65, 0.16, False)

    def _is_clean_prose(s: str) -> bool:
        low = s.lower()
        return not any(bad in low for bad in ("http://", "https://", "www.", "```", "](", "<http", "@gmail"))

    # 1. Dolly-15k (prioritize grounded closed-QA / summarization with real context!)
    try:
        ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
        n_d = 0
        for ex in ds_dolly:
            if n_d >= max_dolly:
                break
            inst = " ".join((ex["instruction"] or "").split())[:150]
            ctx = " ".join((ex["context"] or "").split())[:380]
            resp = " ".join((ex["response"] or "").split())[:260]
            if len(inst) < 5 or len(resp) < 16 or not _is_clean_prose(resp):
                continue
            # Strongly favor context-grounded Dolly pairs (85%+) so Broca stays faithful to Facts!
            if not ctx and (n_d % 6 != 0):
                continue
            style = "concise_engineer" if len(resp.split()) <= 18 else "warm_mentor"
            prompt = format_vita_mamba_prompt(inst, "Context", ctx or "General conversation", _aff(style), "INFORM_SYNTHESIZE", style)
            pairs.append((prompt, resp))
            n_d += 1
        print(f"  [Stage A] + Dolly-15k (grounded-focused): {n_d:,} human dialogue pairs")
    except Exception as e:
        print(f"  [Stage A] ! Dolly-15k skipped: {e}")

    # 2. CoQA (real multi-turn conversational QA grounded on passages)
    try:
        ds_coqa = load_dataset("stanfordnlp/coqa", split="train")
        n_c = 0
        for ex in ds_coqa:
            story = " ".join((ex["story"] or "").split())[:380]
            prev = ""
            for q, a in zip(ex["questions"], ex["answers"]["input_text"]):
                qs, as_ = q.strip(), a.strip()
                if len(qs) < 5 or len(as_) < 18 or len(as_.split()) < 4 or as_.lower() == "unknown" or not _is_clean_prose(as_):
                    continue
                style = "concise_engineer" if len(as_.split()) <= 14 else "warm_mentor"
                prompt = format_vita_mamba_prompt(qs, "Passage", story, _aff(style), "INFORM_SYNTHESIZE", style, prev_turn=prev)
                pairs.append((prompt, as_))
                prev = f"User: {qs[:55]} | VITA: {as_[:55]}"
                n_c += 1
                if n_c >= max_coqa:
                    break
            if n_c >= max_coqa:
                break
        print(f"  [Stage A] + CoQA: {n_c:,} multi-turn grounded QA pairs")
    except Exception as e:
        print(f"  [Stage A] ! CoQA skipped: {e}")

    # 3. OpenAssistant OASST1 (clean conversational multi-turn warmth, no URLs/code)
    try:
        ds_oa = load_dataset("OpenAssistant/oasst1", split="train")
        by_id = {ex["message_id"]: ex for ex in ds_oa if ex.get("lang") == "en" and ex.get("text")}
        n_o = 0
        max_oa_clean = min(max_oasst, 2500)
        for msg in by_id.values():
            if n_o >= max_oa_clean:
                break
            if msg.get("role") != "assistant":
                continue
            pid = msg.get("parent_id")
            if pid not in by_id or by_id[pid].get("role") != "prompter":
                continue
            u_txt = " ".join(by_id[pid]["text"].split())[:150]
            a_txt = " ".join(msg["text"].split())[:240]
            if len(u_txt) < 4 or len(a_txt) < 18 or not _is_clean_prose(a_txt):
                continue
            gpid = by_id[pid].get("parent_id")
            prev = " ".join(by_id[gpid]["text"].split())[:100] if gpid in by_id else ""
            style = "concise_engineer" if len(a_txt.split()) <= 20 else "warm_mentor"
            prompt = format_vita_mamba_prompt(u_txt, "Dialogue", "Conversational exchange", _aff(style), "INFORM_SYNTHESIZE", style, prev_turn=prev)
            pairs.append((prompt, a_txt))
            n_o += 1
        print(f"  [Stage A] + OASST1 (clean prose): {n_o:,} multi-turn human chat pairs")
    except Exception as e:
        print(f"  [Stage A] ! OASST1 skipped: {e}")

    # 4. Local 1M .vita_db diverse grounded anchors (varied natural phrasing, zero static template!)
    if db_path.exists():
        con = sqlite3.connect(str(db_path))
        rows = con.execute(
            "SELECT title, summary FROM nodes WHERE priority >= 1.2 AND degree >= 10 ORDER BY RANDOM() LIMIT ?",
            (max_local_wiki,),
        ).fetchall()
        con.close()
        q_templates = [
            "What is {t}?", "Tell me about {t}", "Can you explain {t}?",
            "How would you describe {t}?", "Give me the gist of {t}.",
        ]
        warm_leads = ["", "In short, ", "Basically, ", "Put simply, ", "Interestingly, ", "At its core, "]
        for i, (title, summary) in enumerate(rows):
            s_clean = " ".join(str(summary).split())[:300]
            if len(s_clean) < 45:
                continue
            q = q_templates[i % len(q_templates)].format(t=title)
            s0 = s_clean.split(". ")[0].rstrip(".") + "."
            if i % 3 == 0:
                prompt = format_vita_mamba_prompt(q, title, s_clean, _aff("concise_engineer"), "INFORM_SYNTHESIZE", "concise_engineer")
                pairs.append((prompt, s0))
            else:
                lead = warm_leads[i % len(warm_leads)]
                prompt = format_vita_mamba_prompt(q, title, s_clean, _aff("warm_mentor"), "INFORM_SYNTHESIZE", "warm_mentor")
                pairs.append((prompt, f"{lead}{s_clean}"))
        print(f"  [Stage A] + Local 1M .vita_db anchors: {len(rows):,}")

        # 5. Natural CORRECT_FALSE_BELIEF pairs from .vita_db negation/correction facts
        con = sqlite3.connect(str(db_path))
        myth_rows = con.execute(
            "SELECT title, summary FROM nodes WHERE priority >= 1.2 AND "
            "(summary LIKE '% not %' OR summary LIKE '% myth%' OR summary LIKE '% misconception%' OR summary LIKE '% contrary %') "
            "ORDER BY RANDOM() LIMIT 600"
        ).fetchall()
        con.close()
        corr_leads = [
            "Actually, that's a common misconception — ",
            "Not quite: ",
            "It's often thought that way, though in reality ",
            "Actually, ",
            "To clarify, ",
        ]
        n_corr = 0
        for i, (title, summary) in enumerate(myth_rows):
            s_clean = " ".join(str(summary).split())[:260]
            if len(s_clean) < 40:
                continue
            q = f"Isn't there a misconception about {title}?" if i % 2 == 0 else f"Is it true about {title}?"
            style = "concise_engineer" if i % 3 == 0 else "warm_mentor"
            lead = corr_leads[i % len(corr_leads)]
            prompt = format_vita_mamba_prompt(q, str(title), s_clean, _aff(style, "CORRECT_FALSE_BELIEF"), "CORRECT_FALSE_BELIEF", style)
            pairs.append((prompt, f"{lead}{s_clean}"))
            n_corr += 1
        print(f"  [Stage A] + Local CORRECT_FALSE_BELIEF pairs: {n_corr:,}")

    rng.shuffle(pairs)
    print(f"  [Stage A] TOTAL pairs: {len(pairs):,}")
    return pairs


def sample_selfplay_prompts(db_path: Path, n_prompts: int = 320, seed: int = 123) -> List[Dict[str, object]]:
    """Sample real high-centrality concepts from your 1,000,000-node .vita_db for live GRPO self-play."""
    rng = random.Random(seed)
    con = sqlite3.connect(str(db_path))
    rows = con.execute(
        "SELECT title, summary, detail FROM nodes WHERE priority >= 1.2 AND degree >= 15 ORDER BY RANDOM() LIMIT ?",
        (n_prompts,),
    ).fetchall()
    con.close()

    q_forms = [
        "Explain {t} in clear, natural language.",
        "What is {t}?",
        "Tell me about {t}!",
        "Can you summarize {t} briefly?",
        "How does {t} work or what makes it important?",
    ]
    out: List[Dict[str, object]] = []
    for i, (title, summary, detail) in enumerate(rows):
        fact_body = " ".join(str(detail or summary).split())[:360]
        if len(fact_body) < 50:
            continue
        style = "concise_engineer" if (i % 3 == 0) else "warm_mentor"
        q = q_forms[i % len(q_forms)].format(t=title)
        aff = AffectState(0.22 if style == "concise_engineer" else 0.16, 0.95, 0.45 if style == "concise_engineer" else 0.68, 0.20, False)
        prompt = format_vita_mamba_prompt(q, str(title), fact_body, aff, "INFORM_SYNTHESIZE", style)
        out.append({
            "prompt": prompt,
            "query": q,
            "topic": str(title),
            "fact_body": fact_body,
            "style": style,
            "intent": "INFORM_SYNTHESIZE",
        })
    rng.shuffle(out)
    return out


def compute_vita_selfplay_reward(
    reply: str,
    item: Dict[str, object],
    wernicke_score,
) -> Tuple[float, Dict[str, float]]:
    """VITA's Closed-Loop Self-Play Grader: Truthfulness + Wernicke Comprehension + Fluidity + Style."""
    if not reply or len(reply) < 12:
        return -2.0, {"truth": -1.5, "wernicke": 0.0, "fluid": -0.5}

    fact_body = str(item["fact_body"])
    topic = str(item["topic"])
    style = str(item["style"])
    verified_blob = f"{topic} {fact_body}"

    # 1. Closed-Loop Efference-Copy Truth Reward (strict 0% hallucinated numbers!)
    audit = chat_efference_audit(reply, verified_blob, str(item["intent"]))
    r_truth = 1.0 if audit.passed else (-1.4 * max(1.0, audit.truth_wound))

    # 2. Grounded Fact Overlap (must actually convey verified facts, not generic fluff)
    f_toks = set(tokenize_clean(fact_body))
    r_toks = set(tokenize_clean(reply))
    overlap = len(f_toks & r_toks) / max(1, min(len(f_toks), 18))
    r_ground = 0.85 * min(1.0, overlap * 1.4) if overlap >= 0.18 else -0.60

    # 3. Wernicke Neural Listener Comprehension Reward (did it actually answer the user's question?)
    if wernicke_score is not None:
        r_wernicke = 1.15 * wernicke_score.p_supports - 0.55 * wernicke_score.p_contradicts + 0.35 * wernicke_score.cosine
    else:
        r_wernicke = 0.0

    # 4. Conversational Fluidity, Style Alignment & Anti-Rigidity Reward
    r_fluid = 0.25
    low = reply.lower()
    if low.startswith("here is what i know about"):
        r_fluid -= 0.90  # Strongly penalize rigid template parrot!
    if any(bad in low for bad in ("http://", "https://", "www.", "](", "[intent", "[style")):
        r_fluid -= 1.25  # Strongly penalize web-crawl URL / prompt-leakage artifacts!
    if _STUTTER_RE.search(reply):
        r_fluid -= 0.80  # Penalize word stutter
    if reply[-1] not in ".!?":
        r_fluid -= 0.35  # Penalize cut-off sentence
    n_words = len(reply.split())
    if style == "concise_engineer":
        r_fluid += 0.35 if (10 <= n_words <= 36) else (-0.25 if n_words > 55 else 0.0)
    else:
        r_fluid += 0.35 if (18 <= n_words <= 72) else (-0.20 if n_words < 10 else 0.0)

    total = float(r_truth + r_ground + r_wernicke + r_fluid)
    return total, {"truth": r_truth, "ground": r_ground, "wernicke": r_wernicke, "fluid": r_fluid}


def sequence_logprob_sum(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prompt_len: int,
    pad_id: int,
) -> torch.Tensor:
    """Compute mean per-token log-probability of generated response tokens (differentiable)."""
    logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :].float()  # [1, L-1, V]
    targets = input_ids[:, 1:]                                     # [1, L-1]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [1, L-1]
    # Mask everything before prompt_len - 1 and any pad tokens
    mask = torch.zeros_like(tok_lp)
    start_idx = max(0, prompt_len - 1)
    mask[:, start_idx:] = (targets[:, start_idx:] != pad_id).float()
    denom = mask.sum().clamp_min(1.0)
    return (tok_lp * mask).sum() / denom


def run_training(
    stage_a_steps: int = 240,
    stage_b_steps: int = 60,
    group_size: int = 4,
    batch_size: int = 6,
    grad_accum: int = 1,
    lr_a: float = 5e-4,
    lr_b: float = 1e-4,
) -> Dict[str, object]:
    t_all = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    print("=" * 76)
    print(f"VITA v4.2 BROCA-MAMBA LOCAL TRAINING | Device: {dev} ({gpu_name})")
    print("=" * 76)

    broca = VitaMambaBroca(MambaBrocaConfig(), device=dev)
    broca.model.enable_input_require_grads()
    broca.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tot_p, tr_p = broca.count_params()
    print(f"Loaded {broca.cfg.base_model} | total={tot_p:,} | trainable LoRA={tr_p:,} ({100*tr_p/tot_p:.2f}%) | dtype={broca.dtype}")

    # Load trained Wernicke (7.2M) on CPU for live Stage-B listener reward grading
    v4_rt = VitaV4NeuralRuntime(Path("data/models/vita_v4"))
    wernicke_ready = v4_rt.ensure_loaded()
    print(f"Wernicke (7.2M) live self-play grader ready: {wernicke_ready}")

    # ------------------------------------------------------------------
    # STAGE A: Real Human Dialogue LoRA Warmup
    # ------------------------------------------------------------------
    print(f"\n[STAGE A] Building real human dialogue dataset (Dolly-15k + CoQA + OASST1 + Local 1M DB)...")
    pairs = build_stage_a_dialogue_data(DB_PATH)
    tok = broca.tokenizer
    tok.padding_side = "right"

    lora_params = [p for p in broca.model.parameters() if p.requires_grad]
    opt_a = torch.optim.AdamW(lora_params, lr=lr_a, weight_decay=0.01)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, stage_a_steps))

    stage_a_losses: List[float] = []
    t_a0 = time.perf_counter()
    broca.model.train()
    opt_a.zero_grad(set_to_none=True)

    p_idx = 0
    for step in range(1, stage_a_steps + 1):
        step_loss = 0.0
        for _ in range(grad_accum):
            if p_idx + batch_size > len(pairs):
                random.shuffle(pairs)
                p_idx = 0
            batch = pairs[p_idx : p_idx + batch_size]
            p_idx += batch_size

            # Tokenize prompt + response and mask prompt tokens with -100
            full_ids_list: List[List[int]] = []
            label_list: List[List[int]] = []
            for pr, resp in batch:
                p_ids = tok.encode(pr, add_special_tokens=False)[:210]
                r_ids = tok.encode(" " + resp, add_special_tokens=False)[:96] + [tok.eos_token_id]
                full = p_ids + r_ids
                lbls = [-100] * len(p_ids) + r_ids
                full_ids_list.append(full)
                label_list.append(lbls)

            max_l = max(len(x) for x in full_ids_list)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=dev)
            lbl = torch.full((len(batch), max_l), -100, dtype=torch.long, device=dev)
            for bi, (fi, li) in enumerate(zip(full_ids_list, label_list)):
                inp[bi, : len(fi)] = torch.tensor(fi, dtype=torch.long, device=dev)
                lbl[bi, : len(li)] = torch.tensor(li, dtype=torch.long, device=dev)

            out = broca.model(input_ids=inp, labels=lbl, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt_a.step()
        opt_a.zero_grad(set_to_none=True)
        sched_a.step()
        stage_a_losses.append(step_loss)

        if step % 25 == 0 or step == 1 or step == stage_a_steps:
            el = time.perf_counter() - t_a0
            print(f"  [Stage A] step {step:4d}/{stage_a_steps} | loss={step_loss:.3f} | {el:.1f}s")

    broca.save_adapter(OUT_DIR)
    print(f"[Stage A] Done in {time.perf_counter() - t_a0:.1f}s -> saved Stage-A LoRA checkpoint to {OUT_DIR}")

    # Snapshot Stage-A reference LoRA weights for KL tether during Stage-B GRPO Self-Play
    ref_lora = {k: v.clone().to(dev) for k, v in get_lora_state_dict(broca.model).items()}

    # ------------------------------------------------------------------
    # STAGE B: Closed-Loop VITA Biological Self-Play (GRPO over 1M .vita_db)
    # ------------------------------------------------------------------
    print(f"\n[STAGE B] Launching Closed-Loop VITA Self-Play (GRPO, {stage_b_steps} prompts x G={group_size} rollouts)...")
    sp_items = sample_selfplay_prompts(DB_PATH, n_prompts=max(stage_b_steps + 20, 120))
    opt_b = torch.optim.AdamW(lora_params, lr=lr_b, weight_decay=0.005)

    stage_b_rewards: List[float] = []
    stage_b_truth_rate: List[float] = []
    t_b0 = time.perf_counter()

    for step in range(1, stage_b_steps + 1):
        item = sp_items[(step - 1) % len(sp_items)]
        prompt = str(item["prompt"])
        tok.padding_side = "left"

        # 1. Roll out G candidate natural replies from current Broca-Mamba policy
        broca.model.eval()
        candidates = broca.generate_replies(
            [prompt] * group_size,
            max_new_tokens=64,
            temperature=0.78,
            top_p=0.92,
            repetition_penalty=1.15,
            do_sample=True,
        )

        # 2. Grade all G candidates live with VITA's Wernicke (7.2M) + Efference-Copy Brake
        w_scores = v4_rt.score_candidates_wernicke(str(item["query"]), candidates) if wernicke_ready else [None] * group_size
        rewards = []
        truth_hits = 0
        for cand, ws in zip(candidates, w_scores):
            r_tot, r_parts = compute_vita_selfplay_reward(cand, item, ws)
            rewards.append(r_tot)
            truth_hits += int(r_parts["truth"] > 0.0)

        r_arr = np.array(rewards, dtype=np.float32)
        mean_r = float(r_arr.mean())
        std_r = float(r_arr.std())
        stage_b_rewards.append(mean_r)
        stage_b_truth_rate.append(truth_hits / group_size)

        # Skip update if all G candidates got identical reward (zero advantage variance)
        if std_r > 1e-4:
            advs = (r_arr - mean_r) / (std_r + 1e-5)
            broca.model.train()
            opt_b.zero_grad(set_to_none=True)
            p_ids = tok.encode(prompt, add_special_tokens=False)[:210]
            pg_loss = torch.tensor(0.0, device=dev)
            valid = 0
            for cand, adv in zip(candidates, advs):
                if not cand:
                    continue
                c_ids = tok.encode(" " + cand, add_special_tokens=False)[:72] + [tok.eos_token_id]
                full_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
                lp = sequence_logprob_sum(broca.model, full_t, len(p_ids), tok.pad_token_id)
                pg_loss = pg_loss - float(adv) * lp
                valid += 1
            if valid > 0:
                pg_loss = pg_loss / valid
                # Gentle L2 KL-tether to Stage-A LoRA weights prevents policy collapse!
                kl_pen = torch.tensor(0.0, device=dev)
                for n, p in broca.model.named_parameters():
                    if p.requires_grad and n in ref_lora:
                        kl_pen = kl_pen + torch.mean((p - ref_lora[n]) ** 2)
                total_loss = pg_loss + 0.05 * kl_pen
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 0.8)
                opt_b.step()

        if step % 10 == 0 or step == 1 or step == stage_b_steps:
            w_win = float(np.mean(stage_b_rewards[-10:]))
            t_win = 100.0 * float(np.mean(stage_b_truth_rate[-10:]))
            el = time.perf_counter() - t_b0
            print(f"  [Stage B GRPO] step {step:3d}/{stage_b_steps} | mean_R={w_win:+.3f} | truth_pass={t_win:5.1f}% | {el:.1f}s")

    broca.save_adapter(OUT_DIR)
    t_total = time.perf_counter() - t_all
    print(f"\n[DONE] Saved GRPO-aligned Broca-Mamba LoRA -> {OUT_DIR} (Total time: {t_total/60:.1f} min)")

    # Live multi-turn fluidity demo right after training!
    broca.model.eval()
    demo_prompts = [
        format_vita_mamba_prompt(
            "What part of the body does the thinking?",
            "Brain",
            "The brain is the part of the body which lets animals and humans think, and perform bodily functions.",
            AffectState(0.18, 0.98, 0.65, 0.18, False),
            "INFORM_SYNTHESIZE",
            "warm_mentor",
        ),
        format_vita_mamba_prompt(
            "What is the capital of USA?",
            "United States",
            "The capital city is Washington, D.C. and the largest city by population is New York City.",
            AffectState(0.22, 0.99, 0.50, 0.22, False),
            "INFORM_SYNTHESIZE",
            "concise_engineer",
        ),
        format_vita_mamba_prompt(
            "Isn't the Great Wall of China visible from space?",
            "Great Wall of China",
            "The Great Wall has shown up in radar images taken from space, but scientists are sure it is not possible for astronauts to see the wall with a naked eye.",
            AffectState(0.55, 0.97, -0.20, 0.35, True),
            "CORRECT_FALSE_BELIEF",
            "warm_mentor",
        ),
    ]
    demo_outs = broca.generate_replies(demo_prompts, max_new_tokens=64, temperature=0.65, top_p=0.90)
    print("\n=== LIVE POST-GRPO BROCA-MAMBA SPEECH SAMPLES ===")
    for dp, do in zip(demo_prompts, demo_outs):
        u_line = [ln for ln in dp.splitlines() if ln.startswith("User:")][0]
        print(f"  {u_line}\n    -> {do}")

    # Save summary + 2-panel training dashboard
    summary = {
        "device": gpu_name,
        "base_model": broca.cfg.base_model,
        "total_params": tot_p,
        "trainable_lora_params": tr_p,
        "stage_a_steps": stage_a_steps,
        "stage_a_start_loss": round(stage_a_losses[0], 3) if stage_a_losses else 0.0,
        "stage_a_end_loss": round(float(np.mean(stage_a_losses[-20:])), 3) if stage_a_losses else 0.0,
        "stage_b_steps": stage_b_steps,
        "stage_b_start_reward": round(float(np.mean(stage_b_rewards[:10])), 3) if stage_b_rewards else 0.0,
        "stage_b_end_reward": round(float(np.mean(stage_b_rewards[-10:])), 3) if stage_b_rewards else 0.0,
        "stage_b_end_truth_pct": round(100.0 * float(np.mean(stage_b_truth_rate[-10:])), 1) if stage_b_truth_rate else 0.0,
        "total_minutes": round(t_total / 60.0, 2),
        "demo_outputs": demo_outs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        f"VITA v4.2 Broca-Mamba (130M SSM + {tr_p/1e6:.2f}M LoRA) — Local {gpu_name} GRPO Self-Play",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.97,
    )
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color="#334155", alpha=0.45, linestyle="--")

    ax1.plot(stage_a_losses, color="#38bdf8", alpha=0.35, linewidth=1.0, label="Step NLL")
    if len(stage_a_losses) >= 15:
        sm_a = np.convolve(stage_a_losses, np.ones(15) / 15, mode="valid")
        ax1.plot(np.arange(14, len(stage_a_losses)), sm_a, color="#38bdf8", linewidth=2.2, label="Smoothed NLL")
    ax1.set_title("1. Stage A: Dialogue LoRA Warmup", color="#f8fafc", fontweight="bold", fontsize=11)
    ax1.set_xlabel("Optimizer Step", color="#cbd5e1")
    ax1.set_ylabel("Response NLL Loss", color="#cbd5e1")
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    ax2.plot(stage_b_rewards, color="#34d399", alpha=0.35, linewidth=1.0, label="Episode Reward")
    if len(stage_b_rewards) >= 8:
        sm_b = np.convolve(stage_b_rewards, np.ones(8) / 8, mode="valid")
        ax2.plot(np.arange(7, len(stage_b_rewards)), sm_b, color="#34d399", linewidth=2.2, label="Mean Self-Play Reward")
    ax2.set_title("2. Stage B: VITA GRPO Self-Play", color="#f8fafc", fontweight="bold", fontsize=11)
    ax2.set_xlabel("Self-Play Episode (G=4 rollouts/step)", color="#cbd5e1")
    ax2.set_ylabel("Composite Biological Reward", color="#cbd5e1")
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Train VITA Broca-Mamba locally with ROCm GPU + GRPO Self-Play")
    ap.add_argument("--stage-a-steps", type=int, default=450)
    ap.add_argument("--stage-b-steps", type=int, default=80)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    args = ap.parse_args()
    run_training(
        stage_a_steps=args.stage_a_steps,
        stage_b_steps=args.stage_b_steps,
        group_size=args.group_size,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
    )


if __name__ == "__main__":
    main()
