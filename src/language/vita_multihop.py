"""VITA Recursive Multi-Hop Chained Reasoning (Feature 2: A -> B -> C).

Decomposes nested compositional questions into auditable 2-hop working-memory chains:
  - "What river flows through the capital of France?"
      Hop 1: France [capital] -> Paris
      Hop 2: Paris [river]    -> Seine
  - "What country was the discoverer of penicillin born in?"
      Hop 1: Penicillin [discoverer] -> Alexander Fleming
      Hop 2: Alexander Fleming [born/country] -> Scotland
  - "When was the inventor of the telephone born?"
      Hop 1: Telephone [inventor] -> Alexander Graham Bell
      Hop 2: Alexander Graham Bell [born] -> 3 March 1847
  - "What is the population of the capital of Japan?"
      Hop 1: Japan [capital] -> Tokyo
      Hop 2: Tokyo [population] -> ...

Every intermediate bridge entity B is strictly verified against the 1,000,000-node
.vita_db before Hop 2 executes (zero hallucinated intermediate bridges).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.language.vita_attention import (
    ATTRIBUTE_LENSES,
    FocalQuery,
    _expand_predicate_terms,
    _strip_leading_article,
    attend_over_passages,
)
from src.language.vita_db import ConceptNode, VitaDiskGraph, normalize_title

PROPER_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z'\-]+(?:\s+(?:of|the|de|van|von|da|la|[A-Z][a-zA-Z'\-]+)){0,3}\b")

_SKIP_BRIDGE_WORDS = {
    "the", "this", "that", "these", "those", "however", "although", "during",
    "in", "on", "at", "from", "with", "for", "and", "or", "but", "after",
    "before", "most", "many", "some", "its", "his", "her", "their", "sir",
    "dr", "mr", "mrs", "ms", "king", "queen", "president", "scottish", "british",
    "american", "french", "german", "japanese", "chinese", "english", "scientist",
    "world", "national", "capital", "city", "country", "river", "war",
}

_INNER_AGENT_ROLES = {
    "discoverer": ("discovered", "WHO"),
    "inventor": ("invented", "WHO"),
    "creator": ("created", "WHO"),
    "founder": ("founded", "WHO"),
    "author": ("wrote", "WHO"),
    "writer": ("wrote", "WHO"),
    "composer": ("composed", "WHO"),
}


@dataclass
class MultiHopChainResult:
    hop1_node: ConceptNode
    hop1_predicate: str
    hop1_evidence: str
    bridge_node: ConceptNode
    hop2_predicate: str
    hop2_evidence: str
    chain_summary: str
    active_nodes_touched: int
    grounded: bool


def _extract_verified_bridge_entity(
    text: str,
    db: VitaDiskGraph,
    exclude_title: str,
    prefer_person: bool = False,
) -> Optional[ConceptNode]:
    """Extract the highest-salience real 1M-DB entity from a Hop-1 attended sentence."""
    ex_low = normalize_title(exclude_title)
    # Candidate proper-noun spans from longest to shortest
    candidates: List[str] = []
    for m in PROPER_SPAN_RE.finditer(text):
        span = m.group(0).strip(".,;:()")
        words = span.split()
        # Strip leading honorifics or sentence-initial filler words
        while words and words[0].lower() in _SKIP_BRIDGE_WORDS:
            words.pop(0)
        if not words:
            continue
        # Generate full span and 2-word / 1-word sub-spans
        for k in range(len(words), 0, -1):
            for i in range(0, len(words) - k + 1):
                sub = " ".join(words[i : i + k])
                sub_low = normalize_title(sub)
                if sub_low in _SKIP_BRIDGE_WORDS or sub_low == ex_low or len(sub_low) < 3:
                    continue
                if sub_low in ex_low or ex_low in sub_low:
                    continue
                if sub not in candidates:
                    candidates.append(sub)

    scored: List[Tuple[float, ConceptNode]] = []
    seen_ids = set()
    for cand in candidates[:24]:
        nd = db.lookup_exact(cand)
        if nd is None or nd.id in seen_ids or normalize_title(nd.title) == ex_low:
            continue
        seen_ids.add(nd.id)
        n_words = len(cand.split())
        sc = 4.0 * n_words + 0.5 * (1.0 if nd.degree > 0 else 0.0)
        # Prefer persons when Hop-1 was a WHO/discoverer/inventor query
        if prefer_person:
            if n_words >= 2 and any(w in nd.summary.lower() for w in ("born", "scientist", "inventor", "writer", "composer", "was a", "was an")):
                sc += 8.0
        else:
            # Prefer cities/places when Hop-1 was a capital/location query
            if any(w in nd.summary.lower() for w in ("capital", "city", "town", "country", "river", "state")):
                sc += 6.0
        # Slight bonus for appearing earlier in the sentence (e.g. "Washington, D.C." before "New York City")
        pos = text.find(cand)
        if pos >= 0:
            sc += max(0.0, 3.0 - pos / 60.0)
        scored.append((sc, nd))

    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def parse_multihop_query(query: str) -> Optional[Tuple[str, str, str, str, str]]:
    """Return (hop1_subject, hop1_pred, hop1_qtype, hop2_pred, hop2_qtype) if nested 2-hop query."""
    ql = query.strip().rstrip("?!.").lower()

    # Pattern 1: "when was the [inventor/discoverer/author/founder] of [X] [born/died]"
    m1 = re.match(
        r"^when\s+(?:was|did)\s+(?:the\s+)?(discoverer|inventor|creator|founder|author|writer|composer)\s+of\s+(?:the\s+)?(.+?)\s+(born|die|died)$",
        ql,
    )
    if m1:
        role, subj, verb = m1.group(1), _strip_leading_article(m1.group(2)), m1.group(3)
        h1_pred, h1_qt = _INNER_AGENT_ROLES[role]
        return (subj, h1_pred, h1_qt, verb, "WHEN")

    # Pattern 2: "what [country/city/continent] was the [inventor/discoverer/author] of [X] born in"
    m2 = re.match(
        r"^what\s+(country|city|continent|nation|place)\s+(?:was|were)\s+(?:the\s+)?(discoverer|inventor|creator|founder|author|writer|composer)\s+of\s+(?:the\s+)?(.+?)\s+(?:born|from)(?:\s+in)?$",
        ql,
    )
    if m2:
        outer_attr, role, subj = m2.group(1), m2.group(2), _strip_leading_article(m2.group(3))
        h1_pred, h1_qt = _INNER_AGENT_ROLES[role]
        return (subj, h1_pred, h1_qt, f"born {outer_attr}", "WHERE")

    # Pattern 3: "what [river/continent/country/population/currency/language] (flows through|runs through|is in|of) the [capital/largest city] of [X]"
    m3 = re.match(
        r"^what\s+(?:is\s+the\s+)?(river|continent|country|population|currency|language|area|mayor|founder)\s+(?:flows through|runs through|is in|is located in|of)\s+(?:the\s+)?(capital|capital city|largest city|biggest city)\s+of\s+(?:the\s+)?(.+?)(?:\s+in|\s+located)?$",
        ql,
    )
    if m3:
        outer_attr, inner_attr, subj = m3.group(1), m3.group(2), _strip_leading_article(m3.group(3))
        h1_attr = "capital" if "capital" in inner_attr else inner_attr
        return (subj, h1_attr, "ATTRIBUTE", outer_attr, "ATTRIBUTE")

    # Pattern 4: "what [continent/country] is the [capital] of [X] in"
    m4 = re.match(
        r"^what\s+(continent|country|region)\s+is\s+(?:the\s+)?(capital|capital city|largest city)\s+of\s+(?:the\s+)?(.+?)\s+(?:in|located in)$",
        ql,
    )
    if m4:
        outer_attr, inner_attr, subj = m4.group(1), m4.group(2), _strip_leading_article(m4.group(3))
        h1_attr = "capital" if "capital" in inner_attr else inner_attr
        return (subj, h1_attr, "ATTRIBUTE", outer_attr, "ATTRIBUTE")

    # Pattern 5: "where was the [inventor/discoverer/author/founder] of [X] born"
    m5 = re.match(
        r"^where\s+(?:was|were)\s+(?:the\s+)?(discoverer|inventor|creator|founder|author|writer|composer)\s+of\s+(?:the\s+)?(.+?)\s+(?:born|from)$",
        ql,
    )
    if m5:
        role, subj = m5.group(1), _strip_leading_article(m5.group(2))
        h1_pred, h1_qt = _INNER_AGENT_ROLES[role]
        return (subj, h1_pred, h1_qt, "born", "WHERE")

    return None


def execute_multihop_chain(query: str, db: VitaDiskGraph) -> Optional[MultiHopChainResult]:
    """Execute a verified 2-hop chain: Hop 1 (A -> B) -> Hop 2 (B -> C)."""
    parsed = parse_multihop_query(query)
    if parsed is None:
        return None
    h1_subj, h1_pred, h1_qtype, h2_pred, h2_qtype = parsed

    # Hop 1: Retrieve subject A and attend with inner predicate
    res1 = db.query_contractive(h1_subj, top_k=5, hops=1)
    if not res1.activated or res1.confidence < 0.40:
        return None
    hop1_node = res1.activated[0]
    extra1 = list(res1.activated[1:3])
    if h1_qtype == "ATTRIBUTE":
        comp = db.lookup_exact(f"{h1_pred} of {h1_subj}")
        if comp is not None and comp.id != hop1_node.id:
            extra1.insert(0, comp)

    f1 = FocalQuery(
        raw_query=query,
        subject=hop1_node.title,
        predicate=h1_pred,
        predicate_terms=_expand_predicate_terms([h1_pred]),
        question_type=h1_qtype,
    )
    att1 = attend_over_passages(f1, hop1_node, extra_nodes=extra1, top_n=1)
    if not att1.predicate_grounded:
        return None

    # Extract verified intermediate entity B from Hop-1 attended evidence
    bridge = _extract_verified_bridge_entity(
        att1.selected_text,
        db=db,
        exclude_title=hop1_node.title,
        prefer_person=(h1_qtype == "WHO"),
    )
    if bridge is None:
        return None

    # Hop 2: Query verified entity B and attend ONLY within B's own passages (never steal another person's bio!)
    res2 = db.query_contractive(bridge.title, top_k=4, hops=1)
    hop2_node = res2.activated[0] if res2.activated else bridge
    h2_terms = _expand_predicate_terms(h2_pred.split())
    if "born" in h2_pred or "country" in h2_pred:
        # Include demonyms/nationalities so "Scottish biologist" grounds birthplace country cleanly
        for dem in ("scottish", "scotland", "british", "english", "american", "german", "french", "japanese", "italian", "chinese"):
            if dem not in h2_terms:
                h2_terms.append(dem)
    f2 = FocalQuery(
        raw_query=query,
        subject=hop2_node.title,
        predicate=h2_pred,
        predicate_terms=h2_terms,
        question_type=h2_qtype,
    )
    att2 = attend_over_passages(f2, hop2_node, extra_nodes=None, top_n=1)

    chain_str = f"{hop1_node.title} [{h1_pred}] -> {hop2_node.title} [{h2_pred}]"
    return MultiHopChainResult(
        hop1_node=hop1_node,
        hop1_predicate=h1_pred,
        hop1_evidence=att1.selected_text,
        bridge_node=hop2_node,
        hop2_predicate=h2_pred,
        hop2_evidence=att2.selected_text,
        chain_summary=chain_str,
        active_nodes_touched=res1.active_nodes_touched + res2.active_nodes_touched,
        grounded=bool(att2.predicate_grounded),
    )
