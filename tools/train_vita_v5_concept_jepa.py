"""VITA v5 Stage-1 Pretraining — Self-Supervised Concept-JEPA over Real Wikipedia Discourse.

Trains a Contractive `ConceptJEPABase` purely in VITA v4 Wernicke's 256-D latent
concept manifold (ZERO token-space cross-entropy!) on multi-sentence explanatory
discourse chains mined from `data/wiki_parquet/` on AMD ROCm GPU (or CUDA/CPU):

  1. Mines high-SNR 5-sentence explanatory trajectories from Simple Wikipedia +
     English Wikipedia parquet shards (filtering stubs, lists, boilerplate).
  2. Encodes all queries & discourse steps in large GPU batches via frozen v4
     Wernicke (7.2M) into 256-D unit-norm concept vectors (cached to disk).
  3. Trains `ConceptJEPABase` (Standard tier, hidden_dim=512, ~2.1M params) with:
       - Multi-step latent JEPA prediction (1-step teacher-forced + open-loop rollout)
       - VICReg / SIGReg anti-collapse regularization (variance + covariance isotropy)
       - Rhetorical role transition prediction (PREMISE / EVIDENCE / CAUSAL / CONTRAST / CAVEAT / CONCLUSION)
       - Strict spectral contraction audit (empirical rho < 1.0)
  4. Evaluates on strictly held-out unseen Wikipedia articles against Persistence
     (z_{k+1} = z_k) and Goal-Copy (z_{k+1} = z_goal) baselines.
  5. Saves best checkpoint to `data/models/vita_v5/concept_jepa_base.pt` &
     `data/models/vita_v5/concept_jepa_config.json`, plus training dashboard PNG/JSON.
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
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.language.v4.vita_wernicke import VitaWernickeEncoder
from src.language.v5.vita_concept_jepa import (
    ROLE_TO_ID,
    THOUGHT_ROLES,
    ConceptJEPABase,
    ConceptJEPAConfig,
    jepa_vicreg_loss,
)

V4_CKPT_DIR = Path("data/models/vita_v4")
V5_OUT_DIR = Path("data/models/vita_v5")
WIKI_DIR = Path("data/wiki_parquet")
OUT_PNG = Path("outputs/language/42_vita_v5_stage1_pretrain.png")
OUT_JSON = Path("outputs/language/42_vita_v5_stage1_pretrain_summary.json")

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_BOILERPLATE_RE = re.compile(
    r"^(?:see also|references|external links|further reading|notes|bibliography|category:|list of )",
    re.I,
)
_CAUSAL_CUES = (
    "because ", "therefore", "causes ", "caused by", "leads to", "results in",
    "due to ", "as a result", "consequently", "so that ", "thus ", "hence ",
)
_CONTRAST_CUES = (
    "however", "although ", "unlike ", "whereas ", "by contrast", "in contrast",
    "on the other hand", "instead ", "while ", "but ", "nevertheless",
)
_CAVEAT_CUES = (
    "except ", "note that", "sometimes ", "may not", "cannot ", "rarely ",
    "limited ", "usually ", "although not",
)


def _infer_step_role(sentence: str, idx: int, total: int) -> int:
    if idx == 0:
        return ROLE_TO_ID["PREMISE"]
    if idx == total - 1:
        return ROLE_TO_ID["CONCLUSION"]
    low = sentence.lower()
    if any(c in low for c in _CONTRAST_CUES):
        return ROLE_TO_ID["CONTRAST"]
    if any(c in low for c in _CAUSAL_CUES):
        return ROLE_TO_ID["CAUSAL_STEP"]
    if any(c in low for c in _CAVEAT_CUES):
        return ROLE_TO_ID["CAVEAT"]
    return ROLE_TO_ID["EVIDENCE"]


def _clean_paragraph_sentences(text: str, n_steps: int = 5) -> List[str]:
    """Extract a coherent multi-sentence discourse window from an explanatory article."""
    if not text or len(text) < 220:
        return []
    # Take opening + first few body paragraphs before References/See also
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 60]
    sents: List[str] = []
    for para in paras:
        if _BOILERPLATE_RE.match(para):
            break
        # Skip raw tables / formulas / citation dumps
        if para.count("|") >= 3 or para.count("{") >= 2:
            continue
        raw_s = _SENT_SPLIT_RE.split(re.sub(r"\s+", " ", para))
        for s in raw_s:
            s = s.strip()
            if 36 <= len(s) <= 240 and s[-1] in ".!?" and not _BOILERPLATE_RE.match(s):
                # High-SNR alphabetic ratio check
                alpha = sum(ch.isalpha() for ch in s)
                if alpha / max(1, len(s)) >= 0.72:
                    sents.append(s)
            if len(sents) >= n_steps:
                return sents[:n_steps]
    return sents if len(sents) >= n_steps else []


def mine_wikipedia_discourse_chains(
    n_sequences: int = 24000,
    n_steps: int = 5,
    seed: int = 42,
) -> Tuple[List[str], List[List[str]], List[List[int]]]:
    """Stream clean multi-sentence discourse chains from Simple + Full Wikipedia parquet shards."""
    rng = np.random.default_rng(seed)
    all_files = sorted(glob.glob(str(WIKI_DIR / "*.parquet")))
    # Prioritize simple_0.parquet (high-clarity explanatory prose), then spread across 0..7.parquet
    simple_files = [f for f in all_files if "simple_" in Path(f).name]
    en_files = [f for f in all_files if "simple_" not in Path(f).name]
    ordered_files = simple_files + en_files

    queries: List[str] = []
    step_lists: List[List[str]] = []
    role_lists: List[List[int]] = []

    per_file_cap = max(2500, int(math.ceil(n_sequences / max(1, len(ordered_files)) * 1.4)))
    simple_cap = min(n_sequences // 2, 12000)

    for fpath in ordered_files:
        if len(queries) >= n_sequences:
            break
        is_simple = "simple_" in Path(fpath).name
        cap = simple_cap if is_simple else min(per_file_cap, n_sequences - len(queries))
        pf = pq.ParquetFile(fpath)
        added_here = 0

        for rg_idx in range(pf.num_row_groups):
            if added_here >= cap or len(queries) >= n_sequences:
                break
            tbl = pf.read_row_group(rg_idx, columns=["title", "text"])
            titles = tbl["title"].to_pylist()
            texts = tbl["text"].to_pylist()
            for title, text in zip(titles, texts):
                if added_here >= cap or len(queries) >= n_sequences:
                    break
                if not title or len(title) < 2 or len(title) > 72:
                    continue
                if _BOILERPLATE_RE.match(title) or "(disambiguation)" in title.lower():
                    continue
                sents = _clean_paragraph_sentences(text, n_steps=n_steps)
                if not sents:
                    continue

                # Diverse natural goal prompts so JEPA learns topic->discourse & question->discourse
                mode = int(rng.integers(0, 4))
                if mode == 0:
                    q = f"Explain {title}."
                elif mode == 1:
                    q = f"What is {title} and how does it work?"
                elif mode == 2:
                    q = f"Describe {title} and its key properties."
                else:
                    q = f"Summarize {title}: {sents[0][:90]}"

                roles = [_infer_step_role(s, i, n_steps) for i, s in enumerate(sents)]
                queries.append(q)
                step_lists.append(sents)
                role_lists.append(roles)
                added_here += 1

    return queries, step_lists, role_lists


@torch.no_grad()
def encode_corpus_wernicke_gpu(
    queries: Sequence[str],
    step_lists: Sequence[Sequence[str]],
    role_lists: Sequence[Sequence[int]],
    device: torch.device,
    batch_size: int = 1024,
    max_len: int = 64,
) -> Dict[str, torch.Tensor]:
    """Encode all queries & discourse steps into 256-D Wernicke vectors on GPU."""
    from tokenizers import Tokenizer

    # Avoid Windows ROCm MIOpen fused-RNN kernel errors on nn.GRU
    if device.type == "cuda":
        torch.backends.cudnn.enabled = False

    tok = Tokenizer.from_file(str(V4_CKPT_DIR / "vita_bpe_16k.json"))
    pad_id = int(tok.token_to_id("<pad>") or 0)
    tok.enable_truncation(max_length=max_len)
    tok.enable_padding(pad_id=pad_id, pad_token="<pad>")

    wernicke = VitaWernickeEncoder.load_checkpoint(V4_CKPT_DIR, map_location=str(device))
    wernicke.to(device).eval()

    def _encode_all(texts: Sequence[str], label: str) -> torch.Tensor:
        out_chunks: List[torch.Tensor] = []
        total = len(texts)
        for start in range(0, total, batch_size):
            batch = list(texts[start : start + batch_size])
            encs = tok.encode_batch(batch)
            ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
            mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=device)
            vecs = wernicke.encode_vec(ids, mask)
            out_chunks.append(F.normalize(vecs.float(), dim=-1, eps=1e-6).half().cpu())
            if (start // batch_size) % 25 == 0 or (start + batch_size) >= total:
                print(f"    encoded {label}: {min(start + batch_size, total):,}/{total:,}", flush=True)
        return torch.cat(out_chunks, dim=0)

    n = len(queries)
    k = len(step_lists[0])
    z_goals = _encode_all(queries, "queries")  # (N, 256) fp16
    flat_steps = [s for seq in step_lists for s in seq]
    z_steps_flat = _encode_all(flat_steps, "steps")  # (N*K, 256) fp16
    z_steps = z_steps_flat.view(n, k, -1)
    roles = torch.tensor(role_lists, dtype=torch.long)  # (N, K)

    del wernicke
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"z_goals": z_goals, "z_steps": z_steps, "roles": roles}


def _evaluate_split(
    model: ConceptJEPABase,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    tf_cos_list, roll_cos_list, loss_list = [], [], []
    persist_cos_list, goal_cos_list, role_acc_list = [], [], []
    all_preds: List[torch.Tensor] = []

    with torch.no_grad():
        for zg, zs, roles in loader:
            zg = zg.to(device, dtype=torch.float32)
            zs = zs.to(device, dtype=torch.float32)
            roles = roles.to(device, dtype=torch.long)
            B, K, D = zs.shape

            # 1. Teacher-forced 1-step JEPA evaluation
            h = model.init_hidden(zg)
            tf_preds, tf_targs = [], []
            r_correct = 0
            r_total = 0
            for k in range(K - 1):
                out = model.step_concept(zs[:, k], zg, roles[:, k], h)
                h = out["h_next"]
                tf_preds.append(out["z_next"])
                tf_targs.append(zs[:, k + 1])
                r_correct += int((out["role_logits"].argmax(dim=-1) == roles[:, k + 1]).sum().item())
                r_total += B
                persist_cos_list.append(float((zs[:, k] * zs[:, k + 1]).sum(dim=-1).mean().item()))
                goal_cos_list.append(float((zg * zs[:, k + 1]).sum(dim=-1).mean().item()))

            p_tf = torch.cat(tf_preds, dim=0)
            t_tf = torch.cat(tf_targs, dim=0)
            l_val, m_val = jepa_vicreg_loss(p_tf, t_tf)
            loss_list.append(float(l_val.item()))
            tf_cos_list.append(float(m_val["cos"]))
            role_acc_list.append(r_correct / max(1, r_total))
            if len(all_preds) < 16:
                all_preds.append(p_tf.cpu())

            # 2. Pure Open-Loop Multi-Step Rollout evaluation (no teacher forcing!)
            h_r = model.init_hidden(zg)
            z_cur = zs[:, 0]
            step_coss = []
            for k in range(K - 1):
                out_r = model.step_concept(z_cur, zg, roles[:, k], h_r)
                h_r = out_r["h_next"]
                z_cur = out_r["z_next"]
                step_coss.append(float((z_cur * zs[:, k + 1]).sum(dim=-1).mean().item()))
            roll_cos_list.append(float(np.mean(step_coss)))

    # Representation health: effective rank / mean per-dim std (proves zero collapse!)
    pred_cat = torch.cat(all_preds, dim=0)
    per_dim_std = float(pred_cat.std(dim=0).mean().item())
    cov = (pred_cat - pred_cat.mean(0, keepdim=True)).T @ (pred_cat - pred_cat.mean(0, keepdim=True))
    eigvals = torch.linalg.eigvalsh(cov / max(1, pred_cat.shape[0])).clamp_min(1e-10)
    p_eig = eigvals / eigvals.sum()
    eff_rank = float(torch.exp(-(p_eig * torch.log(p_eig)).sum()).item())

    return {
        "val_loss": float(np.mean(loss_list)),
        "val_1step_cos": float(np.mean(tf_cos_list)),
        "val_rollout_cos": float(np.mean(roll_cos_list)),
        "val_role_acc_pct": 100.0 * float(np.mean(role_acc_list)),
        "baseline_persist_cos": float(np.mean(persist_cos_list)),
        "baseline_goal_cos": float(np.mean(goal_cos_list)),
        "pred_dim_std": per_dim_std,
        "effective_rank": eff_rank,
    }


def train_stage1_concept_jepa(
    n_sequences: int = 24000,
    n_steps: int = 5,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    tier: str = "standard",
    seed: int = 42,
    rebuild_cache: bool = False,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V5_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = V5_OUT_DIR / f"wiki_concept_cache_{n_sequences}x{n_steps}.pt"

    if cache_path.exists() and not rebuild_cache:
        t_c0 = time.perf_counter()
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        encode_sec = time.perf_counter() - t_c0
        print(f"[Stage-1] Loaded cached {data['z_goals'].shape[0]} Wikipedia concept chains in {encode_sec:.2f}s")
    else:
        print(f"[Stage-1] Mining {n_sequences} high-SNR {n_steps}-step discourse chains from {WIKI_DIR}...")
        t_m0 = time.perf_counter()
        queries, step_lists, role_lists = mine_wikipedia_discourse_chains(
            n_sequences=n_sequences, n_steps=n_steps, seed=seed
        )
        mine_sec = time.perf_counter() - t_m0
        print(f"[Stage-1] Mined {len(queries)} chains in {mine_sec:.2f}s. Encoding with v4 Wernicke on {device}...")
        t_e0 = time.perf_counter()
        data = encode_corpus_wernicke_gpu(queries, step_lists, role_lists, device=device)
        encode_sec = time.perf_counter() - t_e0
        torch.save(data, cache_path)
        print(f"[Stage-1] Encoded & cached {len(queries)}x{n_steps} concepts in {encode_sec:.2f}s -> {cache_path}")

    z_goals = data["z_goals"]
    z_steps = data["z_steps"]
    roles = data["roles"]
    n_total = z_goals.shape[0]

    # Strict 90/10 unseen-article train/validation split
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)
    n_val = max(512, int(round(0.10 * n_total)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    tr_ds = TensorDataset(z_goals[tr_idx], z_steps[tr_idx], roles[tr_idx])
    val_ds = TensorDataset(z_goals[val_idx], z_steps[val_idx], roles[val_idx])
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    cfg = ConceptJEPAConfig.standard() if tier == "standard" else ConceptJEPAConfig.compact()
    model = ConceptJEPABase(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.08)

    print(
        f"[Stage-1] Training ConceptJEPABase ({tier}, {model.n_params:,} params) on {device} | "
        f"train={len(tr_ds):,} val={len(val_ds):,} | epochs={epochs}"
    )

    history: List[Dict[str, float]] = []
    best_val_roll = -1.0
    best_state = None
    t_train0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_losses, ep_cos = [], []
        # Curriculum: linearly ramp open-loop rollout weight from 0.20 -> 0.55 across epochs
        rollout_w = 0.20 + 0.35 * (ep - 1) / max(1, epochs - 1)

        for zg_b, zs_b, r_b in tr_loader:
            zg = zg_b.to(device, dtype=torch.float32)
            zs = zs_b.to(device, dtype=torch.float32)
            rb = r_b.to(device, dtype=torch.long)
            B, K, D = zs.shape

            opt.zero_grad()

            # Branch A: 1-step teacher-forced latent JEPA + role prediction
            h_tf = model.init_hidden(zg)
            tf_preds, tf_targs, role_losses = [], [], []
            for k in range(K - 1):
                out = model.step_concept(zs[:, k], zg, rb[:, k], h_tf)
                h_tf = out["h_next"]
                tf_preds.append(out["z_next"])
                tf_targs.append(zs[:, k + 1])
                role_losses.append(F.cross_entropy(out["role_logits"], rb[:, k + 1]))

            l_tf, m_tf = jepa_vicreg_loss(torch.cat(tf_preds, dim=0), torch.cat(tf_targs, dim=0))

            # Branch B: Open-loop multi-step latent rollout (prevents compounding drift!)
            h_ol = model.init_hidden(zg)
            z_cur = zs[:, 0]
            ol_preds, ol_targs = [], []
            for k in range(K - 1):
                out_ol = model.step_concept(z_cur, zg, rb[:, k], h_ol)
                h_ol = out_ol["h_next"]
                z_cur = out_ol["z_next"]
                ol_preds.append(z_cur)
                ol_targs.append(zs[:, k + 1])

            l_ol, _ = jepa_vicreg_loss(
                torch.cat(ol_preds, dim=0),
                torch.cat(ol_targs, dim=0),
                var_weight=0.12,
                cov_weight=0.02,
            )

            l_role = torch.stack(role_losses).mean()
            loss = (1.0 - rollout_w) * l_tf + rollout_w * l_ol + 0.12 * l_role
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_losses.append(float(loss.item()))
            ep_cos.append(float(m_tf["cos"]))

        sched.step()
        val_stats = _evaluate_split(model, val_loader, device)
        rho = model.empirical_contraction_ratio(n_samples=64, seed=ep)
        row = {
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)), 5),
            "train_cos": round(float(np.mean(ep_cos)), 4),
            "val_loss": round(val_stats["val_loss"], 5),
            "val_1step_cos": round(val_stats["val_1step_cos"], 4),
            "val_rollout_cos": round(val_stats["val_rollout_cos"], 4),
            "val_role_acc_pct": round(val_stats["val_role_acc_pct"], 2),
            "baseline_persist_cos": round(val_stats["baseline_persist_cos"], 4),
            "baseline_goal_cos": round(val_stats["baseline_goal_cos"], 4),
            "pred_dim_std": round(val_stats["pred_dim_std"], 5),
            "effective_rank": round(val_stats["effective_rank"], 1),
            "empirical_rho": round(rho, 4),
        }
        history.append(row)

        if val_stats["val_rollout_cos"] > best_val_roll and rho < 1.0:
            best_val_roll = val_stats["val_rollout_cos"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(
                f"  ep {ep:2d}/{epochs} | tr_loss={row['train_loss']:.4f} | "
                f"val_1step={row['val_1step_cos']:.4f} | val_roll={row['val_rollout_cos']:.4f} "
                f"(persist={row['baseline_persist_cos']:.4f}, goal={row['baseline_goal_cos']:.4f}) | "
                f"role={row['val_role_acc_pct']:.1f}% | eff_rank={row['effective_rank']:.1f}/256 | rho={row['empirical_rho']:.4f}"
            )

    train_sec = time.perf_counter() - t_train0

    # Restore best contractive checkpoint and save to data/models/vita_v5/
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    final_val = _evaluate_split(model, val_loader, device)
    final_rho = model.empirical_contraction_ratio(n_samples=128, seed=777)
    model.save_checkpoint(V5_OUT_DIR)
    total_sec = time.perf_counter() - t0

    summary = {
        "checkpoint": {
            "path": str(V5_OUT_DIR / "concept_jepa_base.pt"),
            "tier": tier,
            "n_params": model.n_params,
            "concept_dim": cfg.concept_dim,
            "hidden_dim": cfg.hidden_dim,
            "rho_max": cfg.rho_max,
        },
        "dataset": {
            "n_sequences": int(n_total),
            "n_steps": int(n_steps),
            "n_train": int(len(tr_ds)),
            "n_val_unseen_articles": int(len(val_ds)),
            "total_concept_transitions": int(n_total * (n_steps - 1)),
            "device": str(device),
            "encode_or_load_sec": round(encode_sec, 2),
            "train_sec": round(train_sec, 2),
            "total_sec": round(total_sec, 2),
        },
        "final_heldout_metrics": {
            "val_1step_cos": round(final_val["val_1step_cos"], 4),
            "val_rollout_cos": round(final_val["val_rollout_cos"], 4),
            "baseline_persist_cos": round(final_val["baseline_persist_cos"], 4),
            "baseline_goal_cos": round(final_val["baseline_goal_cos"], 4),
            "gain_over_persist_1step": round(final_val["val_1step_cos"] - final_val["baseline_persist_cos"], 4),
            "gain_over_goal_rollout": round(final_val["val_rollout_cos"] - final_val["baseline_goal_cos"], 4),
            "val_role_acc_pct": round(final_val["val_role_acc_pct"], 2),
            "pred_dim_std": round(final_val["pred_dim_std"], 5),
            "effective_rank_out_of_256": round(final_val["effective_rank"], 1),
            "empirical_rho": round(final_rho, 4),
            "strictly_contractive": bool(final_rho < 1.0),
        },
        "history": history,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4-Panel Stage-1 Pretraining Dashboard
    # ------------------------------------------------------------------
    eps = [r["epoch"] for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        f"VITA v5 Stage-1 Concept-JEPA Pretraining ({n_total:,} Real Wikipedia Chains | {model.n_params/1e6:.2f}M Params | {total_sec:.1f}s)\n"
        f"Held-Out 1-Step Cos: {final_val['val_1step_cos']:.4f} | 4-Step Rollout Cos: {final_val['val_rollout_cos']:.4f} "
        f"(vs Persist {final_val['baseline_persist_cos']:.4f} / Goal {final_val['baseline_goal_cos']:.4f}) | rho={final_rho:.3f}",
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

    # Panel 1: JEPA + VICReg Loss Curves
    ax = axes[0, 0]
    ax.plot(eps, [r["train_loss"] for r in history], color="#38bdf8", lw=2.2, label="Train JEPA+VICReg Loss")
    ax.plot(eps, [r["val_loss"] for r in history], color="#34d399", lw=2.2, label="Unseen-Article Val Loss")
    ax.set_title("1. Self-Supervised Concept-JEPA Loss (Zero Token CE)", color="#f8fafc", fontweight="bold")
    ax.set_xlabel("Epoch", color="#cbd5e1")
    ax.set_ylabel("Loss", color="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 2: Held-Out Concept Alignment vs Baselines
    ax = axes[0, 1]
    ax.plot(eps, [r["val_1step_cos"] for r in history], color="#38bdf8", lw=2.2, label="Concept-JEPA 1-Step")
    ax.plot(eps, [r["val_rollout_cos"] for r in history], color="#a78bfa", lw=2.2, label="Concept-JEPA 4-Step Open-Loop")
    ax.axhline(final_val["baseline_persist_cos"], color="#f59e0b", ls="--", lw=1.6, label=f"Persistence Baseline ({final_val['baseline_persist_cos']:.3f})")
    ax.axhline(final_val["baseline_goal_cos"], color="#fb7185", ls=":", lw=1.6, label=f"Goal-Copy Baseline ({final_val['baseline_goal_cos']:.3f})")
    ax.set_title("2. Held-Out Unseen Wikipedia Concept Prediction", color="#f8fafc", fontweight="bold")
    ax.set_xlabel("Epoch", color="#cbd5e1")
    ax.set_ylabel("Cosine Alignment in 256-D Wernicke Space", color="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

    # Panel 3: Anti-Collapse Effective Rank & Contractive Stability rho < 1
    ax = axes[1, 0]
    ax.plot(eps, [r["empirical_rho"] for r in history], color="#34d399", lw=2.2, marker="o", ms=3.5, label="Empirical Contraction rho")
    ax.axhline(1.0, color="#fb7185", ls="--", lw=1.6, label="Contractive Stability Ceiling (rho = 1.0)")
    ax.set_ylim(0, 1.15)
    ax.set_title("3. Contractive Homeostasis Verification (rho < 1)", color="#f8fafc", fontweight="bold")
    ax.set_xlabel("Epoch", color="#cbd5e1")
    ax.set_ylabel("Empirical Jacobian Ratio rho", color="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 4: Representation Anti-Collapse (Effective Rank & Role Accuracy)
    ax = axes[1, 1]
    ax.plot(eps, [r["effective_rank"] for r in history], color="#fbbf24", lw=2.2, label="Effective Concept Rank (of 256)")
    ax.plot(eps, [r["val_role_acc_pct"] for r in history], color="#38bdf8", lw=2.0, ls="--", label="Val Rhetorical Role Acc (%)")
    ax.set_title("4. VICReg Anti-Collapse Rank & Discourse Role Accuracy", color="#f8fafc", fontweight="bold")
    ax.set_xlabel("Epoch", color="#cbd5e1")
    ax.set_ylabel("Rank / Accuracy (%)", color="#cbd5e1")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("\n" + "=" * 78)
    print(f"VITA v5 STAGE-1 PRETRAINING COMPLETE -> {V5_OUT_DIR / 'concept_jepa_base.pt'}")
    print(f"  Dataset      : {n_total:,} Wikipedia discourse chains ({n_total * (n_steps - 1):,} concept transitions)")
    print(f"  Held-Out Cos : 1-step={final_val['val_1step_cos']:.4f} | 4-step rollout={final_val['val_rollout_cos']:.4f}")
    print(f"  Baselines    : persist={final_val['baseline_persist_cos']:.4f} | goal_copy={final_val['baseline_goal_cos']:.4f}")
    print(f"  Anti-Collapse: eff_rank={final_val['effective_rank']:.1f}/256 | dim_std={final_val['pred_dim_std']:.5f} | role_acc={final_val['val_role_acc_pct']:.1f}%")
    print(f"  Contractivity: empirical rho={final_rho:.4f} (< 1.0: {final_rho < 1.0}) | total={total_sec:.1f}s")
    print("=" * 78)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VITA v5 Stage-1 Concept-JEPA on Wikipedia parquet.")
    parser.add_argument("--n-sequences", type=int, default=24000)
    parser.add_argument("--n-steps", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--tier", choices=["compact", "standard"], default="standard")
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    train_stage1_concept_jepa(
        n_sequences=args.n_sequences,
        n_steps=args.n_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        tier=args.tier,
        rebuild_cache=args.rebuild_cache,
    )


if __name__ == "__main__":
    main()
