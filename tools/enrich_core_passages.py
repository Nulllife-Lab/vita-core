"""Enrich foundational core articles in data/vita_world_1m.vita_db with deeper clean body text.

Expands `detail` (up to 12,000 chars, stripping References/External links boilerplate)
in-place for foundational articles from data/wiki_parquet/simple_0.parquet so
VITA Focal Attention can run sentence-level Q-K-V cross-attention across full articles
(capitals, inventors, dates, myth debunks, mechanisms) in <1 ms per query.
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import List, Tuple

import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.language.vita_db import normalize_title

WS_RE = re.compile(r"\s+")
TAIL_SECTION_RE = re.compile(
    r"\n\s*(?:References|Other websites|Related pages|External links|Further reading|Sources|Notes|See also)\s*\n",
    re.I,
)


def clean_article_body(text: str, max_chars: int = 12_000) -> str:
    if not text:
        return ""
    m = TAIL_SECTION_RE.search(text)
    if m:
        text = text[: m.start()]
    # Preserve clean sentence boundaries across paragraphs & strip empty IPA remnants
    paras = [WS_RE.sub(" ", p.strip()) for p in text.split("\n") if len(p.strip()) >= 25]
    # Ensure short standalone section headers don't glue awkwardly into sentences
    cleaned_paras: List[str] = []
    for p in paras:
        p = re.sub(r"\(\s*[,;:\s]+\)", "", p)
        p = re.sub(r"\(\s*[;,]+\s*", "(", p)
        p = re.sub(r"\s+[;,]\s*\)", ")", p)
        p = WS_RE.sub(" ", p).strip()
        if not p:
            continue
        # Skip heading-only lines without sentence punctuation
        if len(p) < 60 and not any(ch in p for ch in ".!?"):
            continue
        cleaned_paras.append(p)
    joined = " ".join(cleaned_paras)
    if len(joined) > max_chars:
        cut = joined[:max_chars]
        dot = cut.rfind(". ")
        joined = cut[: dot + 1] if dot > 400 else cut
    return joined


def enrich_core_passages(
    parquet_path: Path = Path("data/wiki_parquet/simple_0.parquet"),
    db_path: Path = Path("data/vita_world_1m.vita_db"),
    max_chars: int = 12_000,
) -> int:
    t0 = time.perf_counter()
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing {parquet_path}")
    if not db_path.exists():
        raise FileNotFoundError(f"Missing {db_path}")

    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA cache_size=-131072;")

    # Load existing foundational title_lower -> id map (priority >= 1.2)
    rows = con.execute("SELECT id, title_lower FROM nodes WHERE priority >= 1.2").fetchall()
    title_to_id = {str(r[1]): int(r[0]) for r in rows}
    print(f"Loaded {len(title_to_id):,} foundational core node IDs from {db_path}.")

    pf = pq.ParquetFile(str(parquet_path))
    updates: List[Tuple[str, int]] = []
    updated = 0
    for rb in pf.iter_batches(batch_size=8192, columns=["title", "text"]):
        for title, text in zip(rb["title"].to_pylist(), rb["text"].to_pylist()):
            if not title or not text:
                continue
            tl = normalize_title(title)
            nid = title_to_id.get(tl)
            if nid is None:
                continue
            body = clean_article_body(text, max_chars=max_chars)
            if len(body) > 200:
                updates.append((body, nid))
            if len(updates) >= 20_000:
                con.executemany("UPDATE nodes SET detail = ? WHERE id = ?", updates)
                con.commit()
                updated += len(updates)
                updates.clear()
                print(f"  -> enriched {updated:,} core articles ({time.perf_counter() - t0:.1f}s)")

    if updates:
        con.executemany("UPDATE nodes SET detail = ? WHERE id = ?", updates)
        con.commit()
        updated += len(updates)
        updates.clear()

    con.close()
    dt = time.perf_counter() - t0
    db_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"Done: enriched {updated:,} foundational core articles in {dt:.1f}s (DB size: {db_mb:.1f} MB).")
    return updated


if __name__ == "__main__":
    enrich_core_passages()
