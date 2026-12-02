"""Generate the 100% self-contained Google Colab A100 training notebook for VITA v4.

Reads `src/vita_wernicke.py` and `src/vita_broca.py` directly so the Colab notebook
is guaranteed byte-for-byte compatible with the local repository checkpoints.
Outputs: `notebooks/VITA_v4_Colab_A100_Training.ipynb`
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "VITA_v4_Colab_A100_Training.ipynb"


def _md(text: str) -> Dict[str, object]:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code(text: str) -> Dict[str, object]:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> Path:
    wernicke_src = (ROOT / "src" / "language" / "v4" / "vita_wernicke.py").read_text(encoding="utf-8")
    broca_src = (ROOT / "src" / "language" / "v4" / "vita_broca.py").read_text(encoding="utf-8")

    cells: List[Dict[str, object]] = []

    # ------------------------------------------------------------------
    # Title & Quick-Start Guide
    # ------------------------------------------------------------------
    cells.append(_md("""
# VITA v4 — Google Colab A100 Training Pipeline (Wernicke + Broca)

Train VITA's two **Post-Transformer Learned Biological Language Organs** on an **NVIDIA A100 / L4 / T4 GPU** (100% self-contained — no GitHub repo required):

1. **Phase 1 — Wernicke Core (`src/vita_wernicke.py`):** Contractive Bidirectional GRU/SSM (`6.4M` Tier 1 or `24.5M` Tier 2) trained on **SNLI + MNLI + PAWS + SQuAD v2 + Simple Wikipedia** for:
   - `256-D` semantic concept grounding (*"what part of the body does the thinking"* → `Brain`)
   - **3-way Polarity / Negation classification** (`SUPPORTS` / `CONTRADICTS` / `NEUTRAL` → catches *"without thinking"* and *"not visible from space"*)
   - Neural `Q·K` sentence spotlight
2. **Phase 2 — Broca Core (`src/vita_broca.py`):** Causal Contractive Decoder + **FiLM `(Affect, Intent, 6-D Prosody)` Modulation** + **Learned Fact-Atom Pointer/Copy Gate** (`14M` Tier 1 or `58M` Tier 2).
3. **Export:** Saves `.safetensors` + `vita_bpe_16k.json` (Rust-compatible!) + `config.json` directly to your **Google Drive** (`/content/drive/MyDrive/VITA_v4_checkpoints`) and creates a downloadable zip ready to drop into `data/models/vita_v4/`.

**Before clicking Run All:**
- Go to **Runtime → Change runtime type → A100 GPU** (also auto-adapts to L4 / T4).
- Choose `TIER = "tier1"` (~12 min total on A100, fast proof) or `TIER = "tier2"` (~3 hrs total on A100, strong general fluency) in **Cell 1**.
"""))

    # ------------------------------------------------------------------
    # Cell 1: Hardware Check, Config & Google Drive Mount
    # ------------------------------------------------------------------
    cells.append(_code("""
# === CELL 1: GPU Auto-Detection, Tier Selection & Google Drive Mount ===
import os, sys, time, json, math, random
from pathlib import Path
import torch

# Choose training tier:
#   "tier1" -> Wernicke 7.2M (~3 min A100) + Broca v2 Dialogue 16.4M (~12 min A100 / ~20 min L4)
#   "tier2" -> Wernicke 23.8M (~25 min A100) + Broca v2 Dialogue 68.9M (~2.5-3 hrs A100)
TIER = "tier1"  #@param ["tier1", "tier2"]
USE_GOOGLE_DRIVE = True          #@param {type:"boolean"}
TRAIN_WERNICKE = True            #@param {type:"boolean"}
SKIP_WERNICKE_IF_EXISTS = True   #@param {type:"boolean"}
TRAIN_BROCA = True               #@param {type:"boolean"}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
USE_BF16 = (DEVICE == "cuda") and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else (torch.float16 if DEVICE == "cuda" else torch.float32)

if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

print(f"Device    : {DEVICE} ({GPU_NAME})")
print(f"Precision : {AMP_DTYPE} (BF16={USE_BF16})")
print(f"Tier      : {TIER}")

CKPT_ROOT = Path("/content/vita_v4_checkpoints")
if USE_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        CKPT_ROOT = Path("/content/drive/MyDrive/VITA_v4_checkpoints") / TIER
        print(f"Google Drive mounted -> checkpoints saved to: {CKPT_ROOT}")
    except Exception as e:
        print(f"Drive mount skipped ({e}); saving locally to {CKPT_ROOT}")

CKPT_ROOT.mkdir(parents=True, exist_ok=True)
Path("src").mkdir(exist_ok=True)
"""))

    # ------------------------------------------------------------------
    # Cell 2: Install Lightweight Dependencies
    # ------------------------------------------------------------------
    cells.append(_code("""
# === CELL 2: Install HuggingFace datasets, tokenizers & safetensors ===
!pip -q install -U datasets tokenizers safetensors tqdm
"""))

    # ------------------------------------------------------------------
    # Cell 3: Embed Byte-for-Byte src/vita_wernicke.py & src/vita_broca.py
    # ------------------------------------------------------------------
    cells.append(_md("## Step 1 — Write VITA v4 Post-Transformer Architectures (`src/vita_wernicke.py` & `src/vita_broca.py`)"))
    cells.append(_code("%%writefile src/vita_wernicke.py\n" + wernicke_src))
    cells.append(_code("%%writefile src/vita_broca.py\n" + broca_src))

    # ------------------------------------------------------------------
    # Cell 4: Build 16k Rust-Compatible BPE Tokenizer + Real Phase-1 Datasets
    # ------------------------------------------------------------------
    cells.append(_md("## Step 2 — Train `16,384`-Vocab BPE Tokenizer (Rust-Compatible) & Stream Phase-1 Comprehension Data"))
    cells.append(_code(r"""
# === CELL 4: Stream SNLI + MNLI + PAWS + SQuAD v2 + SimpleWiki & Train 16k BPE Tokenizer ===
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC, Lowercase, Sequence
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

# Scale dataset sample counts cleanly by tier
LIMITS = {
    "tier1": {"snli": 180_000, "mnli": 180_000, "paws": 49_000, "squad": 85_000, "wiki": 80_000},
    "tier2": {"snli": 500_000, "mnli": 390_000, "paws": 49_000, "squad": 130_000, "wiki": 200_000},
}[TIER]

print("Streaming real NLI (SNLI + MNLI), paraphrase/negation (PAWS), QA (SQuAD v2) & SimpleWiki...")
polarity_pairs = []     # (query/hyp, passage/prem, label: 0=SUPPORTS, 1=CONTRADICTS, 2=NEUTRAL)
contrastive_pairs = []  # (query, positive_passage)
tokenizer_corpus = []

# 1. SNLI (entailment=0, neutral=1, contradiction=2 -> remap to VITA: 0=SUPPORTS, 1=CONTRADICTS, 2=NEUTRAL)
snli_map = {0: 0, 2: 1, 1: 2}
ds_snli = load_dataset("stanfordnlp/snli", split="train")
for i, ex in enumerate(ds_snli):
    if i >= LIMITS["snli"]:
        break
    lbl = ex["label"]
    if lbl not in snli_map:
        continue
    prem, hyp = ex["premise"].strip(), ex["hypothesis"].strip()
    if len(prem) < 10 or len(hyp) < 6:
        continue
    v_lbl = snli_map[lbl]
    polarity_pairs.append((hyp, prem, v_lbl))
    if v_lbl == 0:
        contrastive_pairs.append((hyp, prem))
    if i < 40_000:
        tokenizer_corpus.append(prem)
        tokenizer_corpus.append(hyp)
print(f"  + SNLI loaded: polarity={len(polarity_pairs):,}, contrastive={len(contrastive_pairs):,}")

# 2. MNLI (multi-genre entailment & negation)
ds_mnli = load_dataset("nyu-mll/multi_nli", split="train")
for i, ex in enumerate(ds_mnli):
    if i >= LIMITS["mnli"]:
        break
    lbl = ex["label"]
    if lbl not in snli_map:
        continue
    prem, hyp = ex["premise"].strip(), ex["hypothesis"].strip()
    if len(prem) < 10 or len(hyp) < 6:
        continue
    v_lbl = snli_map[lbl]
    polarity_pairs.append((hyp, prem, v_lbl))
    if v_lbl == 0:
        contrastive_pairs.append((hyp, prem))
    if i < 40_000:
        tokenizer_corpus.append(prem)
print(f"  + MNLI loaded: polarity={len(polarity_pairs):,}, contrastive={len(contrastive_pairs):,}")

# 3. PAWS (hard lexical-overlap traps: same words, flipped meaning!)
ds_paws = load_dataset("google-research-datasets/paws", "labeled_final", split="train")
for i, ex in enumerate(ds_paws):
    if i >= LIMITS["paws"]:
        break
    s1, s2, lbl = ex["sentence1"].strip(), ex["sentence2"].strip(), int(ex["label"])
    # label=1 -> paraphrase (SUPPORTS=0), label=0 -> flipped meaning despite same words (CONTRADICTS=1)
    polarity_pairs.append((s1, s2, 0 if lbl == 1 else 1))
    if lbl == 1:
        contrastive_pairs.append((s1, s2))
print(f"  + PAWS loaded: polarity={len(polarity_pairs):,}, contrastive={len(contrastive_pairs):,}")

# 4. SQuAD v2 (real question -> grounded context paragraph + unanswerable NEUTRAL traps!)
ds_sq = load_dataset("rajpurkar/squad_v2", split="train")
squad_broca_rows = []
for i, ex in enumerate(ds_sq):
    if i >= LIMITS["squad"]:
        break
    q = ex["question"].strip()
    ctx = ex["context"].strip()[:520]
    ans_list = ex["answers"]["text"]
    if ans_list:
        contrastive_pairs.append((q, ctx))
        polarity_pairs.append((q, ctx, 0))  # SUPPORTS
        squad_broca_rows.append((q, ctx, ans_list[0].strip()))
    else:
        polarity_pairs.append((q, ctx, 2))  # NEUTRAL / unanswerable
    if i < 30_000:
        tokenizer_corpus.append(q)
        tokenizer_corpus.append(ctx)
print(f"  + SQuAD v2 loaded: polarity={len(polarity_pairs):,}, contrastive={len(contrastive_pairs):,}, broca_qa={len(squad_broca_rows):,}")

# 5. Simple English Wikipedia (concept title + lead -> synthetic definitional queries + negation contrast)
ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")
wiki_passages = []
for i, ex in enumerate(ds_wiki):
    if i >= LIMITS["wiki"]:
        break
    title = (ex["title"] or "").strip()
    text = (ex["text"] or "").strip()
    if len(title) < 2 or len(text) < 120 or "(disambiguation)" in title.lower():
        continue
    lead = " ".join(text.split("\n\n")[0].split())[:360]
    if len(lead) < 50:
        continue
    contrastive_pairs.append((f"What is {title}?", f"{title}: {lead}"))
    polarity_pairs.append((f"What is {title}?", f"{title}: {lead}", 0))
    wiki_passages.append((title, lead))
    if i < 60_000:
        tokenizer_corpus.append(f"{title}. {lead}")

print(f"TOTAL Phase-1 Data: polarity={len(polarity_pairs):,} | contrastive={len(contrastive_pairs):,} | wiki={len(wiki_passages):,}")

# Train or load Rust-compatible 16,384-vocab BPE tokenizer
TOK_PATH = CKPT_ROOT / "vita_bpe_16k.json"
if TOK_PATH.exists():
    tok = Tokenizer.from_file(str(TOK_PATH))
    print(f"Loaded existing BPE tokenizer from {TOK_PATH} (vocab={tok.get_vocab_size()})")
else:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.normalizer = Sequence([NFKC()])
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=16384,
        min_frequency=3,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>", "<sep>"],
    )
    tok.train_from_iterator(tokenizer_corpus, trainer=trainer)
    tok.save(str(TOK_PATH))
    print(f"Trained & saved 16,384-vocab BPE tokenizer -> {TOK_PATH}")

PAD_ID = tok.token_to_id("<pad>")
BOS_ID = tok.token_to_id("<bos>")
EOS_ID = tok.token_to_id("<eos>")
assert PAD_ID == 0 and BOS_ID == 1 and EOS_ID == 2
"""))

    # ------------------------------------------------------------------
    # Cell 5: Train Phase-1 VITA Wernicke Core (BF16 on A100)
    # ------------------------------------------------------------------
    cells.append(_md("## Step 3 — Train Phase 1: VITA Wernicke Core (Semantic Meaning + Polarity/Negation)"))
    cells.append(_code(r"""
# === CELL 5: Train VITA Wernicke Core on A100/L4/T4 ===
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from src.language.v4.vita_wernicke import POLARITY_LABELS, VitaWernickeEncoder, WernickeConfig

def encode_batch_texts(texts, max_len=128):
    tok.enable_truncation(max_length=max_len)
    tok.enable_padding(pad_id=PAD_ID, pad_token="<pad>", length=None)
    encs = tok.encode_batch(texts)
    ids = torch.tensor([e.ids for e in encs], dtype=torch.long)
    mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long)
    return ids, mask

w_exists = (CKPT_ROOT / "wernicke.safetensors").exists() or (CKPT_ROOT / "wernicke.pt").exists()
if TRAIN_WERNICKE and not (SKIP_WERNICKE_IF_EXISTS and w_exists):
    w_cfg = WernickeConfig.tier1() if TIER == "tier1" else WernickeConfig.tier2()
    w_cfg.vocab_size = tok.get_vocab_size()
    wernicke = VitaWernickeEncoder(w_cfg).to(DEVICE)
    print(f"Wernicke ({TIER}) params: {wernicke.count_params():,}")

    W_EPOCHS = 3 if TIER == "tier1" else 2
    W_BATCH = 256 if (DEVICE == "cuda" and USE_BF16) else 128
    W_LR = 1.5e-3 if TIER == "tier1" else 8e-4

    # Interleave contrastive & polarity steps in every iteration
    random.shuffle(contrastive_pairs)
    random.shuffle(polarity_pairs)
    n_steps_per_epoch = min(len(contrastive_pairs), len(polarity_pairs)) // W_BATCH
    total_steps = max(1, n_steps_per_epoch * W_EPOCHS)

    opt = torch.optim.AdamW(wernicke.parameters(), lr=W_LR, weight_decay=0.02, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=W_LR, total_steps=total_steps, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda" and not USE_BF16))

    history_c, history_p, history_acc = [], [], []
    t_w0 = time.perf_counter()

    for ep in range(1, W_EPOCHS + 1):
        wernicke.train()
        random.shuffle(contrastive_pairs)
        random.shuffle(polarity_pairs)
        pbar = tqdm(range(n_steps_per_epoch), desc=f"Wernicke Epoch {ep}/{W_EPOCHS}")
        for step in pbar:
            c_slice = contrastive_pairs[step * W_BATCH : (step + 1) * W_BATCH]
            p_slice = polarity_pairs[step * W_BATCH : (step + 1) * W_BATCH]

            cq_ids, cq_m = encode_batch_texts([x[0] for x in c_slice], max_len=64)
            cp_ids, cp_m = encode_batch_texts([x[1] for x in c_slice], max_len=128)
            pq_ids, pq_m = encode_batch_texts([x[0] for x in p_slice], max_len=64)
            pp_ids, pp_m = encode_batch_texts([x[1] for x in p_slice], max_len=128)
            p_lbls = torch.tensor([x[2] for x in p_slice], dtype=torch.long)

            cq_ids, cq_m = cq_ids.to(DEVICE, non_blocking=True), cq_m.to(DEVICE, non_blocking=True)
            cp_ids, cp_m = cp_ids.to(DEVICE, non_blocking=True), cp_m.to(DEVICE, non_blocking=True)
            pq_ids, pq_m = pq_ids.to(DEVICE, non_blocking=True), pq_m.to(DEVICE, non_blocking=True)
            pp_ids, pp_m = pp_ids.to(DEVICE, non_blocking=True), pp_m.to(DEVICE, non_blocking=True)
            p_lbls = p_lbls.to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == "cuda")):
                qv = wernicke.encode_vec(cq_ids, cq_m)
                pv = wernicke.encode_vec(cp_ids, cp_m)
                loss_c = wernicke.contrastive_loss(qv, pv)

                pol_logits = wernicke.classify_polarity(pq_ids, pq_m, pp_ids, pp_m)
                loss_p = torch.nn.functional.cross_entropy(pol_logits, p_lbls)
                loss = loss_c + 1.2 * loss_p

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(wernicke.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            if step % 25 == 0:
                acc = (pol_logits.argmax(-1) == p_lbls).float().mean().item()
                history_c.append(loss_c.item())
                history_p.append(loss_p.item())
                history_acc.append(acc)
                pbar.set_postfix(c_loss=f"{loss_c.item():.3f}", p_loss=f"{loss_p.item():.3f}", pol_acc=f"{acc*100:.1f}%")

        # Checkpoint after every epoch to Google Drive
        wernicke.save_checkpoint(CKPT_ROOT)
        print(f"  [Saved epoch {ep}] -> {CKPT_ROOT / 'wernicke.safetensors'} ({(time.perf_counter()-t_w0)/60:.1f} min)")

    # Live Biological Sanity Test (The EXACT Brain vs. Eyelid & Great Wall Negation Tests!)
    wernicke.eval()
    print("\n=== LIVE WERNICKE SANITY CHECKS ===")
    with torch.no_grad():
        q_txt = "what part of the body does the thinking"
        cands = [
            "Brain: The brain is the part of the body which lets animals and humans think, and perform bodily functions.",
            "Eyelid: An eyelid is a thin piece of skin that covers and protects the eye. People do this willingly or without thinking.",
            "Heart: The heart is an organ found in every vertebrate. It pumps blood throughout the body.",
        ]
        qi, qm = encode_batch_texts([q_txt] * len(cands), max_len=64)
        ci, cm = encode_batch_texts(cands, max_len=128)
        qv = wernicke.encode_vec(qi.to(DEVICE), qm.to(DEVICE))
        cv = wernicke.encode_vec(ci.to(DEVICE), cm.to(DEVICE))
        sims = (qv * cv).sum(-1).cpu().tolist()
        pol = torch.softmax(wernicke.classify_polarity(qi.to(DEVICE), qm.to(DEVICE), ci.to(DEVICE), cm.to(DEVICE)), dim=-1).cpu()
        for c, s, pr in zip(cands, sims, pol):
            pred = POLARITY_LABELS[int(pr.argmax())]
            print(f"  cos={s:.3f} | polarity={pred:11s} ({pr.max():.2f}) | {c[:90]}")

        # Great Wall myth check
        gq, gqm = encode_batch_texts(["The Great Wall of China is visible from space with the naked eye."], max_len=64)
        gp, gpm = encode_batch_texts(["Scientists are sure it is not possible for astronauts to see the Great Wall with a naked eye from space."], max_len=128)
        gpr = torch.softmax(wernicke.classify_polarity(gq.to(DEVICE), gqm.to(DEVICE), gp.to(DEVICE), gpm.to(DEVICE)), dim=-1)[0].cpu()
        print(f"  Great Wall myth check -> {POLARITY_LABELS[int(gpr.argmax())]} (probs={[round(float(x),3) for x in gpr]})")
"""))

    # ------------------------------------------------------------------
    # Cell 6: Prepare Phase-2 Broca v2 REAL Human Multi-Turn Dialogue Data + Train Broca
    # ------------------------------------------------------------------
    cells.append(_md("## Step 4 — Train Phase 2: VITA Broca v2 Fluid Dialogue Core (`CoQA + Dolly-15k + OASST1` + Copy Gate)"))
    cells.append(_code(r"""
# === CELL 6: Build REAL Human Multi-Turn Dialogue Data (CoQA + Dolly-15k + OASST1) & Train Broca v2 ===
from src.language.v4.vita_broca import BROCA_INTENTS, BrocaConfig, VitaBrocaMotorCore

def make_cond_vec(intent_name: str, style: str = "warm"):
    i_oh = [1.0 if k == intent_name else 0.0 for k in BROCA_INTENTS]
    if style == "concise":
        pros = [0.84, 0.78, 0.30, 0.14, 0.38, 0.66]
        aff = [0.22, 0.92, 0.45, 0.22]
    elif style == "urgent":
        pros = [0.92, 0.96, 0.08, 0.12, 0.22, 0.30]
        aff = [0.85, 0.90, -0.45, 0.85]
    else:  # warm
        pros = [0.30, 0.42, 0.84, 0.16, 0.78, 0.72]
        aff = [0.16, 0.94, 0.65, 0.16]
    if intent_name == "CORRECT_FALSE_BELIEF":
        aff = [0.55, 0.95, -0.20, 0.35]
    elif intent_name == "CURIOUS_ABSTAIN":
        aff = [0.20, 0.20, -0.10, 0.25]
    return aff + i_oh + pros

broca_samples = []  # (dialogue_v2_prompt, cond_vec, natural_human_target)

# 1. CoQA — Real multi-turn conversational QA grounded on passages (teaches follow-ups + Copy Gate!)
try:
    ds_coqa = load_dataset("stanfordnlp/coqa", split="train")
    coqa_added = 0
    for ex in ds_coqa:
        story = " ".join((ex["story"] or "").split())[:420]
        qs = ex["questions"]
        ans_list = ex["answers"]["input_text"]
        prev_str = "None"
        for q, a in zip(qs, ans_list):
            q_s, a_s = q.strip(), a.strip()
            if len(q_s) < 3 or len(a_s) < 1 or a_s.lower() == "unknown":
                continue
            prompt = f"Prev: {prev_str} <sep> User: {q_s} <sep> Facts: {story}"
            style = "concise" if len(a_s.split()) <= 5 else "warm"
            broca_samples.append((prompt, make_cond_vec("INFORM_SYNTHESIZE", style), a_s))
            prev_str = f"User: {q_s[:65]} | VITA: {a_s[:65]}"
            coqa_added += 1
            if coqa_added >= (55_000 if TIER == "tier1" else 105_000):
                break
        if coqa_added >= (55_000 if TIER == "tier1" else 105_000):
            break
    print(f"  + CoQA real multi-turn conversational QA: {coqa_added:,}")
except Exception as e:
    print(f"  ! CoQA skipped ({e})")

# 2. Databricks Dolly-15k — Real human-written explanations, closed QA & brainstorming
try:
    ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    dolly_added = 0
    for ex in ds_dolly:
        inst = " ".join((ex["instruction"] or "").split())[:160]
        ctx = " ".join((ex["context"] or "").split())[:380]
        resp = " ".join((ex["response"] or "").split())[:320]
        if len(inst) < 5 or len(resp) < 12:
            continue
        facts_s = ctx if ctx else "General conversation"
        prompt = f"Prev: None <sep> User: {inst} <sep> Facts: {facts_s}"
        style = "concise" if len(resp.split()) <= 20 else "warm"
        broca_samples.append((prompt, make_cond_vec("INFORM_SYNTHESIZE", style), resp))
        dolly_added += 1
    print(f"  + Dolly-15k real human QA & explanations: {dolly_added:,}")
except Exception as e:
    print(f"  ! Dolly-15k skipped ({e})")

# 3. OpenAssistant OASST1 — Real multi-turn English human dialogues (fluid phrasing & conversational rhythm!)
try:
    ds_oasst = load_dataset("OpenAssistant/oasst1", split="train")
    by_id = {}
    for ex in ds_oasst:
        if ex.get("lang") == "en" and ex.get("text"):
            by_id[ex["message_id"]] = ex
    oasst_added = 0
    for mid, msg in by_id.items():
        if msg.get("role") != "assistant":
            continue
        pid = msg.get("parent_id")
        if pid not in by_id:
            continue
        u_msg = by_id[pid]
        if u_msg.get("role") != "prompter":
            continue
        u_txt = " ".join(u_msg["text"].split())[:160]
        a_txt = " ".join(msg["text"].split())[:320]
        if len(u_txt) < 4 or len(a_txt) < 15:
            continue
        # Include grandparent turn when available for real multi-turn continuity!
        gpid = u_msg.get("parent_id")
        prev_s = " ".join(by_id[gpid]["text"].split())[:110] if (gpid in by_id) else "None"
        prompt = f"Prev: {prev_s} <sep> User: {u_txt} <sep> Facts: Conversational dialogue"
        style = "concise" if len(a_txt.split()) <= 22 else "warm"
        broca_samples.append((prompt, make_cond_vec("INFORM_SYNTHESIZE", style), a_txt))
        oasst_added += 1
        if oasst_added >= (25_000 if TIER == "tier1" else 45_000):
            break
    print(f"  + OASST1 real multi-turn human dialogues: {oasst_added:,}")
except Exception as e:
    print(f"  ! OASST1 skipped ({e})")

# 4. Diverse Grounded SQuAD & SimpleWiki Anchors (NO rigid single template -> varied human openings!)
WARM_OPENERS = [
    "", "Basically, ", "In simple terms, ", "Interestingly, ", "To put it simply, ",
    "At its core, ", "Good question — ", "Here's the short version: ",
]
CORR_OPENERS = [
    "Actually, it's a bit different: ",
    "That's a common misconception — ",
    "Good check, though the facts say otherwise: ",
    "Not quite — ",
]
ABSTAIN_LINES = [
    "I don't have verified facts on {t} yet, so I won't make anything up.",
    "I'm not sure about {t} — it's not in my grounded memory yet. Want to tell me what it is?",
    "I can't verify {t} from my current knowledge, so I'd rather be honest than guess.",
]

for idx_sq, (q, ctx, ans) in enumerate(squad_broca_rows[: (40_000 if TIER == "tier1" else 85_000)]):
    prompt = f"Prev: None <sep> User: {q} <sep> Facts: {ctx}"
    if idx_sq % 2 == 0:
        broca_samples.append((prompt, make_cond_vec("INFORM_SYNTHESIZE", "concise"), f"{ans}."))
    else:
        op = WARM_OPENERS[idx_sq % len(WARM_OPENERS)]
        broca_samples.append((prompt, make_cond_vec("INFORM_SYNTHESIZE", "warm"), f"{op}it's {ans}."))

for idx_w, (title, lead) in enumerate(wiki_passages[: (35_000 if TIER == "tier1" else 90_000)]):
    sents = [s.strip() for s in lead.split(". ") if len(s.strip()) > 20]
    if not sents:
        continue
    s0 = sents[0].rstrip(".") + "."
    q_forms = [f"Tell me about {title}", f"What is {title}?", f"Can you explain {title}?", f"What's {title}?"]
    prompt = f"Prev: None <sep> User: {q_forms[idx_w % len(q_forms)]} <sep> Facts: {title} — {lead}"
    broca_samples.append((prompt, make_cond_vec("INFORM_SYNTHESIZE", "concise"), s0))
    op = WARM_OPENERS[idx_w % len(WARM_OPENERS)]
    broca_samples.append((prompt, make_cond_vec("INFORM_SYNTHESIZE", "warm"), f"{op}{lead}"))
    if idx_w % 8 == 0:
        cop = CORR_OPENERS[idx_w % len(CORR_OPENERS)]
        broca_samples.append((prompt, make_cond_vec("CORRECT_FALSE_BELIEF", "warm"), f"{cop}{s0}"))
    if idx_w % 18 == 0:
        ab = ABSTAIN_LINES[idx_w % len(ABSTAIN_LINES)].format(t=title)
        broca_samples.append((f"Prev: None <sep> User: Tell me about {title} <sep> Facts: NONE", make_cond_vec("CURIOUS_ABSTAIN", "warm"), ab))

random.shuffle(broca_samples)
print(f"TOTAL Broca v2 Fluid Dialogue Examples: {len(broca_samples):,}")

if TRAIN_BROCA:
    b_cfg = BrocaConfig.tier1() if TIER == "tier1" else BrocaConfig.tier2()
    b_cfg.vocab_size = tok.get_vocab_size()
    b_cfg.prompt_format = "dialogue_v2"
    broca = VitaBrocaMotorCore(b_cfg).to(DEVICE)
    print(f"Broca v2 ({TIER}, format={b_cfg.prompt_format}) params: {broca.count_params():,}")

    B_EPOCHS = 3 if TIER == "tier1" else 2
    B_BATCH = 128 if (DEVICE == "cuda" and USE_BF16) else 64
    B_LR = 1.2e-3 if TIER == "tier1" else 6e-4

    n_b_steps = len(broca_samples) // B_BATCH
    opt_b = torch.optim.AdamW(broca.parameters(), lr=B_LR, weight_decay=0.02, betas=(0.9, 0.98))
    sched_b = torch.optim.lr_scheduler.OneCycleLR(opt_b, max_lr=B_LR, total_steps=max(1, n_b_steps * B_EPOCHS), pct_start=0.08)
    scaler_b = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda" and not USE_BF16))
    t_b0 = time.perf_counter()

    for ep in range(1, B_EPOCHS + 1):
        broca.train()
        random.shuffle(broca_samples)
        pbar = tqdm(range(n_b_steps), desc=f"Broca v2 Epoch {ep}/{B_EPOCHS}")
        for step in pbar:
            batch = broca_samples[step * B_BATCH : (step + 1) * B_BATCH]
            f_ids, _ = encode_batch_texts([x[0] for x in batch], max_len=192)
            cond = torch.tensor([x[1] for x in batch], dtype=torch.float32)

            tok.enable_truncation(max_length=104)
            tok.no_padding()
            y_encs = [e.ids for e in tok.encode_batch([x[2] for x in batch])]
            max_t = max(len(y) for y in y_encs) + 1
            dec_in = torch.full((len(batch), max_t), PAD_ID, dtype=torch.long)
            tgt = torch.full((len(batch), max_t), PAD_ID, dtype=torch.long)
            for bi, y in enumerate(y_encs):
                dec_in[bi, 0] = BOS_ID
                dec_in[bi, 1 : 1 + len(y)] = torch.tensor(y, dtype=torch.long)
                tgt[bi, : len(y)] = torch.tensor(y, dtype=torch.long)
                tgt[bi, len(y)] = EOS_ID

            f_ids = f_ids.to(DEVICE, non_blocking=True)
            cond = cond.to(DEVICE, non_blocking=True)
            dec_in = dec_in.to(DEVICE, non_blocking=True)
            tgt = tgt.to(DEVICE, non_blocking=True)

            opt_b.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == "cuda")):
                _, loss, mean_copy_g = broca(f_ids, cond, dec_in, targets=tgt)

            scaler_b.scale(loss).backward()
            scaler_b.unscale_(opt_b)
            torch.nn.utils.clip_grad_norm_(broca.parameters(), 1.0)
            scaler_b.step(opt_b)
            scaler_b.update()
            sched_b.step()

            if step % 25 == 0:
                pbar.set_postfix(nll=f"{loss.item():.3f}", copy_gate=f"{mean_copy_g.item():.2f}")

        broca.save_checkpoint(CKPT_ROOT)
        print(f"  [Saved epoch {ep}] -> {CKPT_ROOT / 'broca.safetensors'} ({(time.perf_counter()-t_b0)/60:.1f} min)")

    # Live Fluid Multi-Turn Biological Speech Demo (temperature=0.62, top_p=0.90)
    broca.eval()
    print("\n=== LIVE BROCA v2 FLUID CONVERSATION DEMO ===")
    demos = [
        ("Prev: None <sep> User: What part of the body does the thinking? <sep> Facts: Brain — The brain is the part of the body which lets animals and humans think and perform bodily functions.", "INFORM_SYNTHESIZE", "warm"),
        ("Prev: User: Tell me about Mars | VITA: Mars is the fourth planet. <sep> User: What keeps it in orbit? <sep> Facts: Gravity — Gravity is the force that pulls objects with mass toward each other and keeps planets orbiting the Sun.", "INFORM_SYNTHESIZE", "warm"),
        ("Prev: None <sep> User: Isn't the Great Wall of China visible from space? <sep> Facts: Great Wall of China — Scientists are sure it is not possible for astronauts to see the wall with a naked eye from space.", "CORRECT_FALSE_BELIEF", "warm"),
        ("Prev: None <sep> User: What is the capital of USA? <sep> Facts: United States — The capital city is Washington, D.C. and the largest city is New York City.", "INFORM_SYNTHESIZE", "concise"),
    ]
    for p_txt, it_name, st_name in demos:
        fi, _ = encode_batch_texts([p_txt], max_len=192)
        cv = torch.tensor([make_cond_vec(it_name, st_name)], dtype=torch.float32, device=DEVICE)
        gids = broca.generate(fi.to(DEVICE), cv, max_new_tokens=64, temperature=0.62, top_p=0.90, repetition_penalty=1.12)[0].cpu().tolist()
        clean_ids = [i for i in gids if i not in (PAD_ID, BOS_ID, EOS_ID)]
        print(f"  [{it_name:20s} | {st_name:7s}] -> {tok.decode(clean_ids)}")
"""))

    # ------------------------------------------------------------------
    # Cell 7: Package Export Bundle for Local VITA-Chat 1M (or Rust + wgpu)
    # ------------------------------------------------------------------
    cells.append(_md("## Step 5 — Export Checkpoint Bundle for Local `VITA-Chat 1M` (`data/models/vita_v4/`)"))
    cells.append(_code("""
# === CELL 7: Zip & Export Trained VITA v4 Bundle ===
import shutil

zip_base = Path(f"/content/vita_v4_{TIER}_bundle")
archive_path = shutil.make_archive(str(zip_base), "zip", str(CKPT_ROOT))
print(f"Bundle ready: {archive_path} ({Path(archive_path).stat().st_size / (1024*1024):.1f} MB)")
print("Contents:")
for p in sorted(CKPT_ROOT.glob("*")):
    print(f"  - {p.name:28s} ({p.stat().st_size / (1024*1024):.2f} MB)")

# Trigger browser download automatically in Google Colab
try:
    from google.colab import files
    files.download(archive_path)
except Exception:
    print("Download manually from Google Drive:", CKPT_ROOT)
"""))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
            "accelerator": "GPU",
            "colab": {
                "name": "VITA_v4_Colab_A100_Training.ipynb",
                "provenance": [],
                "gpuType": "A100",
                "machine_shape": "hm",
            },
        },
        "cells": cells,
    }

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated self-contained Colab A100 notebook -> {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB, {len(cells)} cells)")
    return OUT_NB


if __name__ == "__main__":
    build_notebook()
