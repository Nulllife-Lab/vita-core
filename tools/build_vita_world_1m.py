"""Stream-build VITA-Core's 1,000,000-Node Real Open-Knowledge .vita_db Graph.

Reads HuggingFace Wikimedia English Wikipedia Parquet shards (data/wiki_parquet/*.parquet)
and builds a disk-backed, FTS5-indexed, sparse-contractive SQLite knowledge graph:
  - Target: 1,000,000 clean real Wikipedia concepts (A-Z foundational coverage)
  - Millions of real concept-to-concept semantic edges extracted from abstracts
  - Zero file/codebase access: pure general-purpose human knowledge
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.language.vita_db import (
    DEFAULT_COMMON_ALIASES,
    FTS_AND_INDEX_SQL,
    SCHEMA_SQL,
    STOPWORDS,
    normalize_title,
)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")

# Generic high-frequency single words we never want as auto-linked graph hubs
GENERIC_SINGLE_WORDS: Set[str] = STOPWORDS | {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "first", "second", "third", "new", "old", "big", "small", "large", "long", "short",
    "high", "low", "good", "bad", "great", "best", "well", "part", "form", "type", "kind",
    "name", "named", "called", "known", "used", "made", "born", "died", "lived", "built",
    "time", "year", "years", "day", "days", "month", "century", "modern", "ancient",
    "early", "late", "later", "former", "current", "present", "main", "major", "common",
    "general", "special", "public", "private", "local", "national", "international",
    "north", "south", "east", "west", "northern", "southern", "eastern", "western",
    "central", "upper", "lower", "world", "life", "work", "works", "city", "town",
    "village", "county", "state", "states", "country", "region", "area", "place",
    "people", "person", "man", "men", "woman", "women", "family", "group", "groups",
    "number", "series", "list", "system", "order", "class", "level", "point", "line",
    "side", "case", "way", "ways", "use", "using", "found", "based", "located", "near",
    "part", "parts", "member", "members", "head", "body", "hand", "end", "back", "home",
    "house", "school", "university", "college", "church", "park", "river", "lake",
    "mountain", "island", "sea", "ocean", "road", "street", "station", "center", "centre",
    "company", "organization", "party", "government", "king", "queen", "president",
    "war", "battle", "book", "film", "album", "song", "band", "play", "game", "games",
    "team", "club", "league", "cup", "season", "award", "prize", "language", "english",
    "american", "british", "french", "german", "italian", "spanish", "russian", "chinese",
    "japanese", "indian", "african", "european", "asian", "australian", "canadian",
    "may", "june", "july", "april", "march", "august", "october", "january", "february",
    "september", "november", "december", "black", "white", "red", "blue", "green", "gold",
}

KEEP_SHORT_ACRONYMS: Set[str] = {
    "dna", "rna", "atp", "cpu", "gpu", "ram", "rom", "sql", "xml", "api", "url",
    "sun", "ion", "ice", "gas", "oil", "art", "law", "god", "eye", "ear", "ego",
    "jet", "bit", "led", "hiv", "mri", "gps", "ufo", "war", "tao", "zen",
}

DOMAIN_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Physics & Space", ("physics", "quantum", "planet", "galaxy", "star", "asteroid", "astronomy", "relativity", "particle", "thermodynamics", "electromagnetic", "spacecraft", "telescope", "orbit", "gravity", "photon", "electron", "nuclear", "cosmology")),
    ("Biology & Medicine", ("species", "genus", "family of", "biology", "organism", "protein", "enzyme", "disease", "syndrome", "medical", "medicine", "anatomy", "cell", "cellular", "bacteria", "virus", "plant", "animal", "mammal", "bird", "fish", "insect", "fungus", "evolution", "genetics", "chromosome", "muscle", "organ", "brain", "neuro")),
    ("Computing & Tech", ("software", "computer", "programming", "algorithm", "operating system", "database", "internet", "processor", "microprocessor", "network", "protocol", "cryptography", "machine learning", "artificial intelligence", "video game", "electronics", "semiconductor", "robotics", "engineering", "telecommunications")),
    ("Mathematics", ("mathematics", "mathematical", "theorem", "geometry", "algebra", "calculus", "topology", "probability", "statistics", "equation", "polynomial", "matrix", "prime number", "function in mathematics", "differential")),
    ("History & Politics", ("empire", "dynasty", "kingdom", "war", "battle", "treaty", "revolution", "politician", "president", "prime minister", "monarch", "emperor", "parliament", "constitution", "historical", "century", "ancient", "medieval", "colony", "military", "army", "navy")),
    ("Geography & Places", ("municipality", "commune", "village", "town", "city in", "capital of", "river", "mountain", "island", "peninsula", "valley", "province", "district", "county", "prefecture", "archipelago", "volcano", "glacier", "desert", "national park")),
    ("Arts, Music & Culture", ("album", "song", "musician", "singer", "composer", "band", "symphony", "opera", "novel", "poet", "poetry", "writer", "author", "painter", "painting", "sculptor", "architecture", "film", "movie", "television", "actor", "actress", "theatre", "literature", "mythology")),
    ("Philosophy & Religion", ("philosophy", "philosopher", "ethics", "epistemology", "metaphysics", "religion", "theology", "buddhism", "christianity", "islam", "hinduism", "judaism", "scripture", "deity", "monastery", "cathedral", "saint")),
    ("Economics & Society", ("economy", "economics", "currency", "bank", "corporation", "company", "market", "trade", "finance", "sociology", "psychology", "education", "university", "law", "legal", "court", "human rights")),
    ("Sports & Games", ("football", "soccer", "basketball", "baseball", "cricket", "tennis", "olympic", "championship", "athlete", "player", "coach", "stadium", "tournament", "chess", "racing", "boxing", "swimming", "golf", "hockey")),
]


def classify_domain(title_low: str, summary_low: str) -> str:
    blob = f"{title_low} {summary_low[:260]}"
    for dom, kws in DOMAIN_RULES:
        for kw in kws:
            if kw in blob:
                return dom
    return "General Knowledge"


def extract_clean_summary_and_detail(text: str) -> Tuple[str, str]:
    # Take opening paragraphs before the first section or double-newline bulk
    raw = text.strip()
    if not raw:
        return "", ""
    paras = [p.strip() for p in raw.split("\n\n") if len(p.strip()) >= 35]
    if not paras:
        paras = [WS_RE.sub(" ", raw)]
    lead = WS_RE.sub(" ", paras[0])
    detail_src = WS_RE.sub(" ", " ".join(paras[:3]))

    # Strip empty Wikimedia pronunciation/IPA remnants like "( ; ; )" or "(; 14 March)"
    def _clean_ipa(s: str) -> str:
        s = re.sub(r"\(\s*[,;:\s]+\)", "", s)
        s = re.sub(r"\(\s*[;,]+\s*", "(", s)
        s = re.sub(r"\s+[;,]\s*\)", ")", s)
        return WS_RE.sub(" ", s).strip()

    lead = _clean_ipa(lead)
    detail_src = _clean_ipa(detail_src)

    # Summary: first 2 crisp sentences, capped at ~360 chars
    sents = SENT_SPLIT_RE.split(lead)
    summary = sents[0]
    if len(sents) >= 2 and len(summary) < 170:
        cand = f"{summary} {sents[1]}"
        if len(cand) <= 380:
            summary = cand
    if len(summary) > 380:
        cut = summary[:377]
        sp = cut.rfind(" ")
        summary = (cut[:sp] if sp > 120 else cut) + "..."

    # Detail: up to ~850 chars ending cleanly on sentence boundary
    detail = detail_src[:880]
    if len(detail_src) > 880:
        dot = detail.rfind(". ")
        if dot > 260:
            detail = detail[: dot + 1]
        else:
            sp = detail.rfind(" ")
            detail = (detail[:sp] if sp > 260 else detail) + "..."
    return summary, detail


def should_skip_article(title: str, text: str) -> bool:
    if not title or not text or len(text) < 150:
        return True
    tl = title.lower()
    if "(disambiguation)" in tl:
        return True
    if tl.startswith(("wikipedia:", "template:", "category:", "portal:", "file:", "help:", "draft:")):
        return True
    if tl.startswith(("list of ", "index of ", "outline of ")) and len(text) < 600:
        return True
    head = text[:200].lower()
    if "may refer to:" in head or "can refer to:" in head or head.startswith("#redirect"):
        return True
    return False


def build_vita_world_db(
    parquet_dir: Path,
    db_path: Path,
    target_nodes: int = 1_000_000,
    max_edges_per_node: int = 6,
) -> Dict[str, object]:
    t_start = time.perf_counter()
    # Load Simple English Wikipedia core shard(s) FIRST for complete A-Z foundational coverage,
    # then fill to exact target_nodes with full English Wikipedia shards!
    simple_shards = sorted(parquet_dir.glob("simple_*.parquet"))
    en_shards = sorted(
        [p for p in parquet_dir.glob("*.parquet") if not p.name.startswith("simple_")],
        key=lambda p: int(p.stem) if p.stem.isdigit() else 9999,
    )
    shard_files = simple_shards + en_shards
    if not shard_files:
        raise FileNotFoundError(f"No .parquet shards found in {parquet_dir}")

    if db_path.exists():
        db_path.unlink()
    for suf in ("-wal", "-shm"):
        p = Path(str(db_path) + suf)
        if p.exists():
            p.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(db_path))
    # Ultra-fast bulk-load pragmas (switched to safe WAL after build)
    con.execute("PRAGMA journal_mode=OFF;")
    con.execute("PRAGMA synchronous=OFF;")
    con.execute("PRAGMA temp_store=MEMORY;")
    con.execute("PRAGMA cache_size=-262144;")  # 256 MB build cache
    con.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------
    # PASS 1: Stream Parquet shards -> insert exactly target_nodes clean concepts
    # ------------------------------------------------------------------
    print(f"[Pass 1/3] Streaming up to {target_nodes:,} clean Wikipedia concepts from {len(shard_files)} shard(s)...")
    t_p1 = time.perf_counter()

    title_to_id: Dict[str, int] = {}
    linkable_titles: Dict[str, int] = {}
    domain_counts: Counter = Counter()
    batch_rows: List[Tuple[int, str, str, str, str, str, str, int, float]] = []
    summaries_for_edges: List[Tuple[int, str]] = []

    nid = 0
    raw_seen = 0
    skipped = 0

    for sf in shard_files:
        if nid >= target_nodes:
            break
        pf = pq.ParquetFile(str(sf))
        for rb in pf.iter_batches(batch_size=8192, columns=["url", "title", "text"]):
            urls = rb["url"].to_pylist()
            titles = rb["title"].to_pylist()
            texts = rb["text"].to_pylist()
            for url, title, text in zip(urls, titles, texts):
                raw_seen += 1
                if should_skip_article(title, text):
                    skipped += 1
                    continue
                t_low = normalize_title(title)
                if not t_low or t_low in title_to_id:
                    skipped += 1
                    continue
                summary, detail = extract_clean_summary_and_detail(text)
                if len(summary) < 45:
                    skipped += 1
                    continue

                nid += 1
                dom = classify_domain(t_low, summary.lower())
                domain_counts[dom] += 1
                title_to_id[t_low] = nid
                is_core_simple = sf.name.startswith("simple_")
                prio = 1.4 if is_core_simple else 1.0

                # Register linkable target titles (high-precision semantic edge targets)
                if " " in t_low:
                    if len(t_low) >= 5 and "(" not in t_low:
                        linkable_titles[t_low] = nid
                else:
                    if (len(t_low) >= 4 or t_low in KEEP_SHORT_ACRONYMS) and t_low not in GENERIC_SINGLE_WORDS and t_low.isalpha():
                        linkable_titles[t_low] = nid

                batch_rows.append((nid, title.strip(), t_low, dom, summary, detail, str(url or ""), 0, prio))
                summaries_for_edges.append((nid, summary))

                if len(batch_rows) >= 25_000:
                    con.executemany(
                        "INSERT INTO nodes(id, title, title_lower, domain, summary, detail, source_url, degree, priority) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        batch_rows,
                    )
                    con.commit()
                    batch_rows.clear()
                    if nid % 100_000 == 0:
                        el = time.perf_counter() - t_p1
                        print(f"  -> {nid:,} / {target_nodes:,} concepts inserted ({el:.1f}s, {nid/max(el,0.1):,.0f} nodes/s)")

                if nid >= target_nodes:
                    break
            if nid >= target_nodes:
                break

    if batch_rows:
        con.executemany(
            "INSERT INTO nodes(id, title, title_lower, domain, summary, detail, source_url, degree, priority) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            batch_rows,
        )
        con.commit()
        batch_rows.clear()

    t_p1_done = time.perf_counter() - t_p1
    print(f"[Pass 1/3] Done: {nid:,} concepts inserted in {t_p1_done:.1f}s (raw_seen={raw_seen:,}, skipped={skipped:,}, linkable={len(linkable_titles):,}).")

    # ------------------------------------------------------------------
    # PASS 2: Extract Real Concept-to-Concept Semantic Edges across all 1M nodes
    # ------------------------------------------------------------------
    print(f"[Pass 2/3] Extracting real semantic concept edges (up to {max_edges_per_node}/node)...")
    t_p2 = time.perf_counter()

    degree_counts = [0] * (nid + 1)
    edge_batch: List[Tuple[int, int, str, float]] = []
    total_edges = 0
    lt_get = linkable_titles.get

    for idx, (src_id, summary) in enumerate(summaries_for_edges, 1):
        words = [w.lower() for w in WORD_RE.findall(summary)]
        n_w = len(words)
        if n_w < 2:
            continue
        found: List[Tuple[int, float]] = []
        seen_dst: Set[int] = {src_id}

        # Prefer 3-gram and 2-gram concept matches first (highest semantic precision)
        for i in range(n_w):
            w0 = words[i]
            if i + 2 < n_w:
                cand3 = f"{w0} {words[i+1]} {words[i+2]}"
                dst = lt_get(cand3)
                if dst is not None and dst not in seen_dst:
                    seen_dst.add(dst)
                    found.append((dst, 1.0))
                    if len(found) >= max_edges_per_node:
                        break
            if i + 1 < n_w:
                cand2 = f"{w0} {words[i+1]}"
                dst = lt_get(cand2)
                if dst is not None and dst not in seen_dst:
                    seen_dst.add(dst)
                    found.append((dst, 0.95))
                    if len(found) >= max_edges_per_node:
                        break

        # Fill remaining edge slots with salient single-word concept matches
        if len(found) < max_edges_per_node:
            for w0 in words:
                dst = lt_get(w0)
                if dst is not None and dst not in seen_dst:
                    seen_dst.add(dst)
                    found.append((dst, 0.75))
                    if len(found) >= max_edges_per_node:
                        break

        for dst_id, w in found:
            edge_batch.append((src_id, dst_id, "related_concept", w))
            degree_counts[src_id] += 1
            degree_counts[dst_id] += 1
            total_edges += 1

        if len(edge_batch) >= 100_000:
            con.executemany("INSERT INTO edges(src, dst, rel, weight) VALUES (?, ?, ?, ?)", edge_batch)
            con.commit()
            edge_batch.clear()

        if idx % 200_000 == 0:
            el = time.perf_counter() - t_p2
            print(f"  -> scanned {idx:,}/{nid:,} nodes | {total_edges:,} semantic edges ({el:.1f}s)")

    if edge_batch:
        con.executemany("INSERT INTO edges(src, dst, rel, weight) VALUES (?, ?, ?, ?)", edge_batch)
        con.commit()
        edge_batch.clear()

    # Free large Python buffers before indexing
    summaries_for_edges.clear()
    linkable_titles.clear()

    # Batch-update real degrees on nodes table
    print("  -> Updating node degrees...")
    deg_batch: List[Tuple[int, int]] = []
    for i in range(1, nid + 1):
        d = degree_counts[i]
        if d > 0:
            deg_batch.append((d, i))
            if len(deg_batch) >= 50_000:
                con.executemany("UPDATE nodes SET degree = ? WHERE id = ?", deg_batch)
                con.commit()
                deg_batch.clear()
    if deg_batch:
        con.executemany("UPDATE nodes SET degree = ? WHERE id = ?", deg_batch)
        con.commit()
        deg_batch.clear()
    degree_counts.clear()

    t_p2_done = time.perf_counter() - t_p2
    print(f"[Pass 2/3] Done: {total_edges:,} real semantic edges built in {t_p2_done:.1f}s.")

    # ------------------------------------------------------------------
    # PASS 3: Indexes, External-Content FTS5 Rebuild, Aliases & Metadata
    # ------------------------------------------------------------------
    print("[Pass 3/3] Building B-tree indexes, FTS5 full-text index & aliases...")
    t_p3 = time.perf_counter()

    con.executescript(FTS_AND_INDEX_SQL)
    con.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild');")
    con.commit()

    # Populate common human-friendly aliases
    alias_rows: List[Tuple[str, int]] = []
    for al, target in DEFAULT_COMMON_ALIASES.items():
        tid = title_to_id.get(target.lower())
        if tid is not None:
            alias_rows.append((al.lower(), tid))
    con.executemany("INSERT OR IGNORE INTO aliases(alias_lower, node_id) VALUES (?, ?)", alias_rows)

    meta_items = [
        ("total_nodes", str(nid)),
        ("total_edges", str(total_edges)),
        ("source", "wikimedia/wikipedia 20231101.simple + 20231101.en (1M real concepts)"),
        ("schema_version", "vita_db_v1"),
        ("contraction_rho", "0.85"),
        ("created_at", time.strftime("%Y-%m-%dT%H:%M:%S")),
    ]
    con.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", meta_items)
    con.commit()

    # Switch to safe fast runtime mode
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("ANALYZE;")
    con.commit()
    con.close()

    t_p3_done = time.perf_counter() - t_p3
    t_total = time.perf_counter() - t_start
    db_mb = db_path.stat().st_size / (1024 * 1024)

    print(
        f"[Pass 3/3] Done in {t_p3_done:.1f}s | TOTAL BUILD: {t_total:.1f}s | "
        f"{nid:,} nodes | {total_edges:,} edges | {db_mb:.1f} MB -> {db_path}"
    )
    print("Top domains:", domain_counts.most_common(10))
    return {
        "total_nodes": nid,
        "total_edges": total_edges,
        "aliases": len(alias_rows),
        "db_size_mb": round(db_mb, 2),
        "build_seconds": round(t_total, 2),
        "pass1_seconds": round(t_p1_done, 2),
        "pass2_seconds": round(t_p2_done, 2),
        "pass3_seconds": round(t_p3_done, 2),
        "domains": dict(domain_counts),
    }


def main():
    parser = argparse.ArgumentParser(description="Build VITA-Core 1M-Node Real Wikipedia .vita_db")
    parser.add_argument("--parquet-dir", type=str, default="data/wiki_parquet", help="Directory containing Wikipedia .parquet shards")
    parser.add_argument("--out", type=str, default="data/vita_world_1m.vita_db", help="Output .vita_db SQLite path")
    parser.add_argument("--target-nodes", type=int, default=1_000_000, help="Target number of clean real concept nodes")
    parser.add_argument("--max-edges", type=int, default=6, help="Max outgoing semantic edges per concept node")
    args = parser.parse_args()

    build_vita_world_db(
        parquet_dir=Path(args.parquet_dir),
        db_path=Path(args.out),
        target_nodes=args.target_nodes,
        max_edges_per_node=args.max_edges,
    )


if __name__ == "__main__":
    main()
