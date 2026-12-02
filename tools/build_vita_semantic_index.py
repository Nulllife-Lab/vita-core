"""Build VITA's 128-D Continuous Semantic Concept Index & Auto-Mine Real Corpus Aliases.

Reads foundational core concepts (priority >= 1.2, ~210k real concepts) from
data/vita_world_1m.vita_db and:
  1. Mines real nickname / "known as" / "also called" aliases directly from article leads
     into the SQLite `aliases` table (e.g., "Red Planet" -> Mars, "Big Apple" -> New York City).
  2. Fits a 128-D L2-normalized TruncatedSVD semantic space over TF-IDF(title + lead text)
     and saves memory-mapped float16 vectors + projector to data/models/vita_semantic/.
"""
from __future__ import annotations

import os
import pickle
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.language.vita_db import DEFAULT_COMMON_ALIASES, normalize_title

ALIAS_PATTERNS = [
    re.compile(
        r"(?:also known as|commonly known as|nicknamed|often called|also called|sometimes called|known as)\s+(?:the\s+)?\"?([A-Z][A-Za-z0-9\-']+(?:\s+[A-Z][A-Za-z0-9\-']+){0,3})\"?",
    ),
]


def mine_corpus_aliases(con: sqlite3.Connection, rows: List[Tuple[int, str, str, str]]) -> int:
    """Extract real nickname/synonym aliases directly from verified article leads & details."""
    existing_titles = {
        str(r[0]) for r in con.execute("SELECT title_lower FROM nodes WHERE priority >= 1.2").fetchall()
    }
    mined: Dict[str, int] = {}
    for nid, title, summary, detail in rows:
        head = f"{summary} {detail[:1800]}"
        for pat in ALIAS_PATTERNS:
            for m in pat.finditer(head):
                cand = normalize_title(m.group(1))
                # Keep clean multi-word or distinctive aliases (avoid overwriting real existing titles)
                if not cand or len(cand) < 4 or len(cand) > 40:
                    continue
                if cand in existing_titles or cand == normalize_title(title):
                    continue
                if cand.split()[0] in ("the", "a", "an", "in", "of", "and", "or", "for", "with"):
                    continue
                if cand not in mined:
                    mined[cand] = nid
    if mined:
        con.executemany(
            "INSERT OR IGNORE INTO aliases(alias_lower, node_id) VALUES (?, ?)",
            list(mined.items()),
        )
        con.commit()
    return len(mined)


def build_semantic_index(
    db_path: Path = Path("data/vita_world_1m.vita_db"),
    out_dir: Path = Path("data/models/vita_semantic"),
    n_components: int = 128,
    max_features: int = 60_000,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    con = sqlite3.connect(str(db_path))
    rows = con.execute(
        "SELECT id, title, summary, detail, degree FROM nodes WHERE priority >= 1.2 ORDER BY id ASC"
    ).fetchall()
    print(f"[1/3] Loaded {len(rows):,} foundational concepts from {db_path} ({time.perf_counter() - t0:.1f}s).")

    # Mine real corpus aliases from summary + detail leads + refresh default aliases
    n_aliases = mine_corpus_aliases(con, [(int(r[0]), str(r[1]), str(r[2]), str(r[3])) for r in rows])
    for al, target in DEFAULT_COMMON_ALIASES.items():
        r_t = con.execute("SELECT id FROM nodes WHERE title_lower = ? LIMIT 1", (target.lower(),)).fetchone()
        if r_t is not None:
            con.execute("INSERT OR IGNORE INTO aliases(alias_lower, node_id) VALUES (?, ?)", (al.lower(), int(r_t[0])))
    con.commit()
    print(f"      Auto-mined {n_aliases:,} real nickname/synonym aliases into `aliases` table.")
    con.close()

    # Build rich semantic text per concept: title repeated twice + summary + first 550 chars of detail
    node_ids = np.array([int(r[0]) for r in rows], dtype=np.int32)
    node_degrees = np.array([int(r[4]) for r in rows], dtype=np.int32)
    docs = [f"{r[1]} {r[1]} {r[2]} {str(r[3])[:550]}" for r in rows]

    t1 = time.perf_counter()
    print(f"[2/3] Fitting TF-IDF (max_features={max_features:,}) + {n_components}-D TruncatedSVD semantic space...")
    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.45,
        sublinear_tf=True,
        stop_words="english",
        dtype=np.float32,
    )
    X = vec.fit_transform(docs).tocsr()
    print(f"      TF-IDF matrix: {X.shape}, nnz={X.nnz:,} ({time.perf_counter() - t1:.1f}s)")

    t2 = time.perf_counter()
    svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=42)
    Z = svd.fit_transform(X).astype(np.float32)
    # L2-normalize every concept vector for exact unit-sphere cosine similarity
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    Z_norm = (Z / norms).astype(np.float16)
    print(f"[3/3] SVD complete in {time.perf_counter() - t2:.1f}s | explained_var={svd.explained_variance_ratio_.sum():.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(out_dir / "node_ids.npy"), node_ids)
    np.save(str(out_dir / "node_degrees.npy"), node_degrees)
    np.save(str(out_dir / "vecs_f16.npy"), Z_norm)
    sp.save_npz(str(out_dir / "tfidf_csr.npz"), X)
    with open(out_dir / "projector.pkl", "wb") as f:
        pickle.dump(
            {
                "vectorizer": vec,
                "svd_components": svd.components_.astype(np.float32),
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    tot_mb = sum(p.stat().st_size for p in out_dir.glob("*")) / (1024 * 1024)
    dt = time.perf_counter() - t0
    print(f"Done in {dt:.1f}s | {len(node_ids):,} concepts indexed -> {out_dir} ({tot_mb:.1f} MB).")
    return {
        "indexed_concepts": int(len(node_ids)),
        "mined_aliases": int(n_aliases),
        "dim": int(n_components),
        "size_mb": round(tot_mb, 2),
        "build_seconds": round(dt, 2),
    }


if __name__ == "__main__":
    build_semantic_index()
