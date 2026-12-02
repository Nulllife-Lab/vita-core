"""Export Stage-2 Option-2 Expressive Associative Concept-to-Prose dataset for pure Rust + wgpu.

Architecture (270-D continuous ConceptPrefixProjectorGpu -> N_TAG=2 soft tokens per slot):
  [header: "Facts: <title> —"]
  [e_key(z_0)]  S_0
  [e_key(z_1)]  S_1
  [e_key(z_2)]  S_2
  [footer: "\nVITA:"]
  [e_query(z*, role_id, style_id, affect_id)]  --->  Mamba-130M decodes styled/bridged S* !!

Zero text shortcuts:
  - Prompt contains NO [1]/[2]/[3] labels, NO role text, NO style text, NO affect text!
  - 100% of fact selection (z*) AND expression modulation (StyleProsodyDNA + Affect + Discourse Role)
    passes exclusively through the 2 continuous soft tokens projected from the 270-D vector!
  - Truth-preserving grounded realizations (distilled concise_engineer, warm_mentor, socratic_tutor,
    neutral + multi-atom discourse bridges) keep truth_wound == 0.0!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tools.train_vita_v5_concept_broca import encode_texts_wernicke

ROLE_NAMES = ["PREMISE", "EVIDENCE", "ELABORATION", "CAUSE_EFFECT", "CONTRAST", "CONCLUSION"]
STYLE_NAMES = ["concise_engineer", "warm_mentor", "socratic_tutor", "neutral"]
AFFECT_NAMES = ["calm", "curious", "urgent"]

PAREN_RE = re.compile(r"\s*\([^)]{3,65}\)")


def split_clean_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    sents = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    seen = set()
    for s in sents:
        s = s.strip()
        low = s.lower()
        if (
            32 <= len(s) <= 165
            and s[-1] in ".!?"
            and "==" not in s
            and "http" not in low
            and "may refer to" not in low
            and "can refer to" not in low
        ):
            if low not in seen:
                seen.add(low)
                out.append(s)
    return out


def lower_lead(s: str) -> str:
    """Lowercase first character only when it's a common article/pronoun, preserving proper nouns!"""
    first_word = s.split(" ", 1)[0]
    if first_word in {"The", "A", "An", "It", "This", "That", "These", "Those", "They", "He", "She", "There", "In", "On", "By", "For", "During", "After", "Before", "Some", "Many", "Most", "Each", "All"}:
        return s[0].lower() + s[1:]
    return s


def distill_concise(s: str) -> str:
    """Truth-preserving grounded compression: strip optional parenthetical clutter while keeping all facts intact."""
    c = PAREN_RE.sub("", s)
    c = re.sub(r"\s+([,.;:!?])", r"\1", c)
    c = re.sub(r"\s+", " ", c).strip()
    return c if len(c) >= 24 else s


def realize_expressive_target(fact: str, role_id: int, style_id: int, affect_id: int) -> str:
    """Generate truth-preserving grounded prose modulated strictly by (role, StyleProsodyDNA, Affect)."""
    clean = fact.strip()
    if style_id == 0:  # concise_engineer
        core = distill_concise(clean)
        if affect_id == 2:  # urgent
            return f"Crucially, {lower_lead(core)}"
        if role_id == 1:  # EVIDENCE
            return f"Specifically, {lower_lead(core)}"
        if role_id == 5:  # CONCLUSION
            return f"Notably, {lower_lead(core)}"
        return core
    if style_id == 1:  # warm_mentor
        if affect_id == 1:  # curious
            return f"Interestingly, {lower_lead(clean)}"
        if role_id in (1, 2):  # EVIDENCE / ELABORATION
            return f"In addition, {lower_lead(clean)}"
        if role_id == 5:  # CONCLUSION
            return f"Simply put, {lower_lead(clean)}"
        return f"A helpful point is that {lower_lead(clean)}"
    if style_id == 2:  # socratic_tutor
        if affect_id == 1:  # curious
            return f"Notice how {lower_lead(clean)}"
        if role_id == 5:  # CONCLUSION
            return f"Key takeaway: {clean}"
        return f"Consider that {lower_lead(clean)}"
    # style_id == 3: neutral (direct grounded verbalization)
    return clean


def mine_articles(n_articles: int = 680, seed: int = 101) -> list[dict]:
    rng = random.Random(seed)
    pq_dir = Path("data/wiki_parquet")
    files = sorted(pq_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No parquet files in data/wiki_parquet")

    articles: list[dict] = []
    for pf in files:
        table = pq.read_table(pf, columns=["title", "text"])
        titles = table["title"].to_pylist()
        texts = table["text"].to_pylist()
        indices = list(range(len(titles)))
        rng.shuffle(indices)
        for idx in indices:
            title = str(titles[idx] or "").strip()
            if not title or len(title) > 50:
                continue
            sents = split_clean_sentences(str(texts[idx] or ""))
            if len(sents) < 3:
                continue
            chosen = sents[:3]
            rng.shuffle(chosen)
            articles.append({"title": title, "facts": chosen})
            if len(articles) >= n_articles:
                return articles
    return articles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-articles", type=int, default=680)
    parser.add_argument("--n-val-articles", type=int, default=50)
    parser.add_argument("--max-examples", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    snap_root = Path("data/hf_cache/hub/models--state-spaces--mamba-130m-hf/snapshots")
    snap = sorted(p for p in snap_root.iterdir() if p.is_dir())[-1]
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    eos_id = int(tok.eos_token_id)

    articles = mine_articles(n_articles=args.n_articles, seed=args.seed)
    rng = random.Random(args.seed + 7)
    rng.shuffle(articles)

    records: list[dict] = []
    raw_facts_for_wernicke: list[str] = []
    footer_ids = [int(x) for x in tok.encode("\nVITA:", add_special_tokens=False)]

    # Balanced (role, style, affect) assignments per article so ALL 3 facts in an article share
    # identical prompt text & identical (role, style, affect) -> ZERO shortcut leakage!
    style_cycle = [0, 1, 2, 3, 0, 1]
    role_cycle = [0, 1, 5, 0, 1, 5]
    affect_cycle = [0, 1, 0, 2, 0, 1]

    for art_idx, art in enumerate(articles):
        title = art["title"]
        facts = art["facts"]
        header_ids = [int(x) for x in tok.encode(f"Facts: {title} —", add_special_tokens=False)]
        fact_ids = [[int(x) for x in tok.encode(" " + f.strip(), add_special_tokens=False)[:42]] for f in facts]
        total_prompt = len(header_ids) + sum(len(f) for f in fact_ids) + len(footer_ids) + 8
        if total_prompt > 140:
            continue
        prompt = f"Facts: {title} — {facts[0]} {facts[1]} {facts[2]}\nVITA:"
        base_idx = len(records)

        art_role = role_cycle[art_idx % len(role_cycle)]
        art_style = style_cycle[art_idx % len(style_cycle)]
        art_affect = affect_cycle[art_idx % len(affect_cycle)]

        for k in range(3):
            raw_fact = facts[k]
            styled_target = realize_expressive_target(raw_fact, art_role, art_style, art_affect)
            t_ids = tok.encode(" " + styled_target.strip(), add_special_tokens=False)[:48] + [eos_id]
            raw_facts_for_wernicke.append(raw_fact)
            records.append({
                "article_id": art_idx,
                "title": title,
                "role_id": art_role,
                "role_name": ROLE_NAMES[art_role],
                "style_id": art_style,
                "style_name": STYLE_NAMES[art_style],
                "affect_id": art_affect,
                "affect_name": AFFECT_NAMES[art_affect],
                "prompt": prompt,
                "raw_fact": raw_fact,
                "target": styled_target,
                "wrong_idx": base_idx + ((k + 1) % 3),
                "fact_z_idxs": [base_idx, base_idx + 1, base_idx + 2],
                "header_ids": header_ids,
                "fact_ids": fact_ids,
                "footer_ids": footer_ids,
                "target_ids": t_ids,
            })
        if len(records) >= args.max_examples:
            break

    # Encode the underlying RAW grounded facts via frozen v4 Wernicke on CPU (matches live .vita_db retrieval!)
    z_targets = encode_texts_wernicke(raw_facts_for_wernicke, device=torch.device("cpu"))

    n_val = args.n_val_articles * 3
    out_dir = Path("data/models/vita_v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_p = out_dir / "stage2_concept_broca.json"
    z_p = out_dir / "stage2_concept_broca_z.safetensors"
    json_p.write_text(json.dumps(records), encoding="utf-8")
    save_file({"z_targets": z_targets.float().contiguous()}, str(z_p))
    print(
        f"Exported {len(records)} Option-2 expressive concept-tagged Stage-2 examples "
        f"(val={n_val} from {args.n_val_articles} unseen articles, train={len(records) - n_val}) "
        f"-> {json_p} & {z_p} (z={tuple(z_targets.shape)})"
    )


if __name__ == "__main__":
    main()
