"""VITA Focal Attention: Post-Transformer Top-Down Executive Attention (Q, K, V).

Implements genuine top-down selective binding & filtering without an O(N^2) Transformer:
  1. Self-Model & Dialogue Deixis Binding (`check_self_reference`):
       Resolves `you / your / yourself` -> VITA's own identity & capabilities,
       and `what is my name` -> user working memory (never falls back to Wikipedia "Name").
  2. Relational Role Binding (`parse_focal_query`):
       Separates Target Entity (Key Subject) from Focal Predicate (Query Lens):
         - "what is the capital of USA" -> Subject="USA", Lens="capital"
         - "who discovered penicillin"  -> Subject="penicillin", Lens="discovered" (WHO)
         - "when was Albert Einstein born" -> Subject="Albert Einstein", Lens="born" (WHEN)
         - "Isn't the Great Wall of China visible from space?"
             -> Subject="Great Wall of China", Lens="visible from space" (CLAIM_CHECK)
  3. Sentence-Level Softmax Cross-Attention Spotlight (`attend_over_passages`):
       Scores every sentence s_i in the target entity's full passage against Query Lens Q:
         a_i = softmax(energy(Q, s_i) / tau)
       Suppresses irrelevant background and extracts ONLY the highest-attended answer sentence(s).
  4. Predicate Grounding & Contradiction Gate:
       Verifies whether the attended sentence ACTUALLY grounds the requested predicate/claim,
       and detects factual refutation cues (`not`, `myth`, `impossible`, `false`, `cannot`)
       so VITA never hallucinates or emits an off-topic paragraph as a fake "correction".
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.language.vita_db import ConceptNode, VitaDiskGraph, normalize_title, tokenize_clean

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9]|[1-9][0-9]{2}\s*(?:BC|AD|BCE|CE))\b")
PROPER_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,2}\b")

# Relation / attribute nouns that act as Query Lenses in "[PREDICATE] of [SUBJECT]"
ATTRIBUTE_LENSES: Dict[str, List[str]] = {
    "capital": ["capital", "capital city"],
    "capital city": ["capital", "capital city"],
    "largest city": ["largest city", "biggest city", "most populous"],
    "biggest city": ["biggest city", "largest city"],
    "population": ["population", "people", "million", "billion", "inhabitants"],
    "currency": ["currency", "dollar", "euro", "yen", "pound", "money"],
    "language": ["language", "official language", "speak", "spoken"],
    "official language": ["official language", "language", "spoken"],
    "president": ["president", "head of state", "leader"],
    "prime minister": ["prime minister", "head of government"],
    "leader": ["leader", "president", "prime minister", "king", "queen", "head of state"],
    "king": ["king", "monarch", "reign"],
    "queen": ["queen", "monarch", "reign"],
    "founder": ["founder", "founded", "started", "established", "created"],
    "inventor": ["inventor", "invented", "patent", "created", "developed"],
    "creator": ["creator", "created", "made", "developed", "designed"],
    "author": ["author", "written", "wrote", "writer", "novel", "book"],
    "writer": ["writer", "wrote", "written", "author"],
    "composer": ["composer", "composed", "music", "written"],
    "director": ["director", "directed", "film"],
    "location": ["located", "country", "continent", "region", "in"],
    "height": ["height", "tall", "high", "metres", "meters", "feet"],
    "length": ["length", "long", "kilometers", "kilometres", "miles"],
    "area": ["area", "square", "km", "miles", "size"],
    "size": ["size", "area", "diameter", "mass", "largest", "long"],
    "mass": ["mass", "kilograms", "weight", "heavy"],
    "age": ["age", "years old", "billion years", "million years", "formed", "born"],
    "temperature": ["temperature", "degrees", "celsius", "kelvin", "hot", "cold"],
    "boiling point": ["boiling point", "boils", "degrees", "celsius"],
    "melting point": ["melting point", "melts", "degrees", "celsius"],
    "formula": ["formula", "equation", "symbol", "chemical"],
    "chemical formula": ["formula", "chemical", "atoms", "h2o"],
    "symbol": ["symbol", "atomic", "represented"],
    "atomic number": ["atomic number", "protons", "element"],
    "meaning": ["means", "meaning", "refers", "definition", "word"],
    "origin": ["origin", "comes from", "started", "began", "history"],
    "cause": ["cause", "caused", "causes", "because", "due to"],
    "purpose": ["purpose", "used for", "meant to", "designed to", "function"],
    "distance": ["distance", "kilometers", "miles", "light-years", "away"],
    "speed": ["speed", "velocity", "meters per second", "km/h", "mph"],
    "flag": ["flag", "stripes", "stars", "colors", "colours"],
    "motto": ["motto", "phrase"],
    "religion": ["religion", "christianity", "islam", "buddhism", "hinduism", "faith"],
    "government": ["government", "republic", "democracy", "monarchy", "parliament"],
    "continent": ["continent", "asia", "europe", "africa", "america", "oceania", "antarctica"],
    "country": ["country", "born in", "scotland", "england", "germany", "france", "united states", "japan", "nation"],
    "river": ["river", "flows", "seine", "thames", "nile", "amazon", "danube", "waterway"],
    "nationality": ["born", "scottish", "british", "american", "german", "french", "japanese", "nationality"],
    "birthplace": ["born", "birth", "born in"],
    "birthdate": ["born", "birth"],
    "birthday": ["born", "birth"],
}

_META_BOILERPLATE_RE = re.compile(
    r"^(?:this article is about|for the current|for other uses|for other meanings|see also|redirected from|not to be confused with|\"[^\"]+\" redirects here)",
    re.I,
)

PREDICATE_EXPANSIONS: Dict[str, List[str]] = {
    "invented": ["invented", "inventor", "patent", "patented", "created", "developed", "built"],
    "invent": ["invented", "inventor", "patent", "patented", "created", "developed"],
    "discovered": ["discovered", "discoverer", "found", "identified", "isolated", "first"],
    "discover": ["discovered", "discoverer", "found", "identified"],
    "wrote": ["wrote", "written", "author", "composed", "published"],
    "write": ["wrote", "written", "author", "published"],
    "founded": ["founded", "founder", "established", "started", "created"],
    "built": ["built", "constructed", "finished", "made", "erected"],
    "born": ["born", "birth"],
    "died": ["died", "death", "killed", "passed"],
    "end": ["end", "ended", "finished", "over", "surrender", "concluded", "until", "to"],
    "ended": ["ended", "end", "finished", "surrender", "until"],
    "start": ["started", "began", "start", "beginning", "from"],
    "started": ["started", "began", "beginning", "from"],
    "begin": ["began", "started", "beginning", "from"],
    "began": ["began", "started", "beginning", "from"],
    "visible": ["visible", "see", "seen", "visibility", "naked eye", "orbit", "moon", "space", "myth"],
    "space": ["space", "orbit", "moon", "astronaut", "astronauts", "low earth orbit"],
    "live": ["live", "lives", "lived", "habitat", "native", "found in"],
    "eat": ["eat", "eats", "diet", "feed", "feeds", "food", "carnivore", "herbivore", "omnivore"],
    "make": ["make", "makes", "made", "produce", "produces", "creates"],
    "work": ["work", "works", "process", "mechanism", "uses", "converts", "allows"],
    "cause": ["cause", "causes", "caused", "because", "happens when"],
    "located": ["located", "country", "continent", "region", "flows", "situated", "border"],
}

REFUTATION_MARKERS: Tuple[str, ...] = (
    "not visible", "not possible", "cannot be seen", "can not be seen", "impossible", "myth",
    "rumour", "rumor", "false", "incorrect", "not true", "misconception",
    "contrary to", "actually not", "never ", "no longer", "does not", "do not",
    "did not", "is not", "are not", "was not", "were not", "unable to see",
)


@dataclass
class SelfReferenceAnswer:
    intent: str
    text: str
    attribute: str


@dataclass
class FocalQuery:
    raw_query: str
    subject: str
    predicate: str
    predicate_terms: List[str]
    question_type: str  # ATTRIBUTE | WHO | WHEN | WHERE | CLAIM_CHECK | GENERAL
    is_claim_check: bool = False
    is_false_belief_framing: bool = False


@dataclass
class AttendedPassage:
    selected_text: str
    top_sentences: List[Tuple[str, float]]  # (sentence, attention_weight)
    peak_attention: float
    predicate_coverage: float
    predicate_grounded: bool
    has_refutation: bool
    sentences_scanned: int


# ---------------------------------------------------------------------------
# 1. Self-Model & Dialogue Deixis Binding
# ---------------------------------------------------------------------------

def check_self_reference(
    query: str,
    total_nodes: int,
    total_edges: int,
    active_style: str,
    user_name: Optional[str],
) -> Optional[SelfReferenceAnswer]:
    """Bind `you/your` -> VITA self-model and `my name` -> user working memory."""
    ql = query.strip().lower().rstrip("?!.")

    # Direct user-name recall ("what is my name", "do you remember my name")
    if re.fullmatch(r"(?:what is|what's|whats|do you know|do you remember|tell me)\s+my\s+name", ql):
        if user_name:
            return SelfReferenceAnswer(
                intent="INFORM_SYNTHESIZE",
                text=f"Your name is {user_name} — saved in my working memory.",
                attribute="user_name",
            )
        return SelfReferenceAnswer(
            intent="CURIOUS_ABSTAIN",
            text="You haven't told me your name yet! Just say `My name is ...` and I'll remember it.",
            attribute="user_name",
        )

    # VITA identity ("what is your name", "who are you", "what should i call you")
    if any(
        p in ql
        for p in (
            "what is your name", "what's your name", "whats your name",
            "who are you", "what are you", "what should i call you",
            "tell me your name", "do you have a name",
        )
    ):
        return SelfReferenceAnswer(
            intent="SOCIAL_GREET",
            text=(
                f"My name is VITA-Core — a Post-Transformer conversational AI grounded in "
                f"{total_nodes:,} real concepts and {total_edges:,} semantic edges, speaking through "
                f"homeostatic affect, focal attention, and closed-loop truth verification."
            ),
            attribute="self_name",
        )

    # VITA architecture / how it works / LLM check
    if any(
        p in ql
        for p in (
            "how do you work", "how do you think", "are you an llm", "are you a transformer",
            "are you chatgpt", "are you gpt", "how big is your brain", "how many nodes do you have",
            "what style are you", "what is your style",
        )
    ):
        return SelfReferenceAnswer(
            intent="SOCIAL_GREET",
            text=(
                f"I'm not a Transformer LLM — I'm VITA-Core, running 100% locally on CPU. "
                f"I hold {total_nodes:,} real concepts and {total_edges:,} semantic edges in a disk-backed "
                f"contractive graph, use top-down focal attention (Subject × Predicate) to zoom into exact facts, "
                f"speak with `{active_style}` prosody DNA, and verify every claim with an efference-copy brake."
            ),
            attribute="self_architecture",
        )

    # Capabilities / conversation starter
    if any(p in ql for p in ("what can you do", "what can we talk about", "help me", "how can you help")):
        return SelfReferenceAnswer(
            intent="SOCIAL_GREET",
            text=(
                f"We can talk about almost anything across my {total_nodes:,} grounded concepts — ask direct "
                f"questions ('what is the capital of USA?', 'who discovered penicillin?'), fact-check myths, "
                f"compare two ideas, do math/unit conversions, teach me personal facts ('Remember that...'), "
                f"or say 'surprise me'."
            ),
            attribute="self_capabilities",
        )

    # How are you / feelings
    if ql in ("how are you", "how are you doing", "how do you feel", "are you okay", "are you alive"):
        return SelfReferenceAnswer(
            intent="SOCIAL_GREET",
            text=(
                f"Running calm and steady on CPU — {total_nodes:,} concepts indexed, contraction radius ρ=0.85, "
                f"zero truth wounds. What would you like to explore?"
            ),
            attribute="self_state",
        )

    return None


# ---------------------------------------------------------------------------
# 2. Relational Role Binding: Separate Target Subject (Key) vs Predicate Lens (Query)
# ---------------------------------------------------------------------------

def _expand_predicate_terms(raw_terms: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for t in raw_terms:
        tl = t.strip().lower()
        if not tl:
            continue
        if tl not in seen:
            seen.add(tl)
            out.append(tl)
        for exp in ATTRIBUTE_LENSES.get(tl, []):
            if exp not in seen:
                seen.add(exp)
                out.append(exp)
        for exp in PREDICATE_EXPANSIONS.get(tl, []):
            if exp not in seen:
                seen.add(exp)
                out.append(exp)
    return out


def _strip_leading_article(s: str) -> str:
    return re.sub(r"^(?:the|a|an)\s+", "", s.strip(), flags=re.I).strip()


def _find_longest_db_entity(query: str, db: VitaDiskGraph) -> Optional[Tuple[str, str]]:
    """Scan contiguous n-grams (5 down to 1) to lock onto the longest real entity in the 1M DB.
    Returns (matched_phrase, remaining_predicate_text).
    """
    cleaned = re.sub(r"[?!.,;:\"]", " ", query)
    words = [w for w in cleaned.split() if w]
    if not words:
        return None

    # Ignore leading interrogative/presupposition wrappers when scanning for the entity
    skip_wrappers = {
        "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "didn't", "didnt",
        "doesn't", "doesnt", "don't", "dont", "is", "are", "was", "were", "did",
        "does", "do", "can", "could", "would", "will", "it", "true", "that",
        "what", "who", "when", "where", "why", "how", "the", "a", "an", "of",
        "about", "tell", "me", "explain", "i", "thought", "heard",
    }

    best: Optional[Tuple[int, int, int, str, str]] = None  # (n_words, -pos, char_len, phrase, remainder)
    n = len(words)
    for span in range(min(6, n), 0, -1):
        for i in range(0, n - span + 1):
            chunk = words[i : i + span]
            low = [w.lower().strip("'") for w in chunk]
            if low[0] in skip_wrappers or low[-1] in skip_wrappers:
                continue
            if span == 1 and (low[0] in ATTRIBUTE_LENSES or low[0] in PREDICATE_EXPANSIONS or len(low[0]) < 3):
                continue
            ph = " ".join(low)
            nd = db.lookup_exact(ph)
            if nd is not None:
                rem_words = words[:i] + words[i + span :]
                rem = " ".join(rem_words)
                # Prefer longer entity span, then earlier grammatical subject position (-i)
                score_key = (span, -i, len(ph))
                if best is None or score_key > (best[0], best[1], best[2]):
                    best = (span, -i, len(ph), ph, rem)
        if best is not None and best[0] >= 2:
            break

    if best is None:
        return None
    return best[3], best[4]


# Compound proper titles that contain "of" and should NOT be split into (attr, subject)
_DO_NOT_SPLIT_COMPOUNDS: Set[str] = {
    "speed of light", "theory of relativity", "origin of species",
    "great wall of china", "tower of london", "statue of liberty",
    "declaration of independence", "bill of rights", "game of thrones",
    "lord of the rings", "state of matter", "law of conservation",
}


def parse_focal_query(query: str, db: VitaDiskGraph) -> FocalQuery:
    """Decompose a natural question into Target Subject (Key) + Focal Predicate (Query Lens)."""
    raw = query.strip()
    q_clean = raw.rstrip("?!.").strip()
    ql = q_clean.lower()

    # 1. Attribute-of-Subject: "what is the [ATTR] of [SUBJECT]" / "[ATTR] of [SUBJECT]"
    m_of = re.match(
        r"^(?:what\s+(?:is|was|are|'s)\s+|tell\s+me\s+)?(?:the\s+)?([a-z][a-z\s\-]{1,28}?)\s+of\s+(?:the\s+)?(.+)$",
        ql,
    )
    if m_of:
        attr = m_of.group(1).strip()
        subj = _strip_leading_article(m_of.group(2))
        whole_phrase = f"{attr} of {subj}"
        if (
            attr in ATTRIBUTE_LENSES
            and whole_phrase not in _DO_NOT_SPLIT_COMPOUNDS
            and db.lookup_exact(subj) is not None
        ):
            return FocalQuery(
                raw_query=raw,
                subject=subj,
                predicate=attr,
                predicate_terms=_expand_predicate_terms([attr]),
                question_type="ATTRIBUTE",
            )

    # 2. Possessive Attribute: "what is [SUBJECT]'s [ATTR]"
    m_poss = re.match(
        r"^(?:what\s+(?:is|was|are|'s)\s+)?(?:the\s+)?(.+?)'s\s+([a-z][a-z\s\-]{1,28})$",
        ql,
    )
    if m_poss:
        subj = _strip_leading_article(m_poss.group(1))
        attr = m_poss.group(2).strip()
        if attr in ATTRIBUTE_LENSES and db.lookup_exact(subj) is not None:
            return FocalQuery(
                raw_query=raw,
                subject=subj,
                predicate=attr,
                predicate_terms=_expand_predicate_terms([attr]),
                question_type="ATTRIBUTE",
            )

    # 3. WHO action query: "who invented/discovered/wrote/founded/built/created [SUBJECT]"
    m_who = re.match(
        r"^who\s+(invented|discovered|wrote|founded|created|built|made|composed|directed|designed|developed|painted|killed)\s+(?:the\s+|a\s+|an\s+)?(.+)$",
        ql,
    )
    if m_who:
        verb = m_who.group(1).strip()
        subj = _strip_leading_article(m_who.group(2))
        return FocalQuery(
            raw_query=raw,
            subject=subj,
            predicate=verb,
            predicate_terms=_expand_predicate_terms([verb]),
            question_type="WHO",
        )

    # 4. WHEN query: "when was/did [SUBJECT] [VERB]"
    m_when = re.match(
        r"^when\s+(?:was|were|did)\s+(?:the\s+)?(.+?)\s+(born|die|died|end|ended|start|started|begin|began|happen|happened|built|finished|founded|invented|discovered|created|written)$",
        ql,
    )
    if m_when:
        subj = _strip_leading_article(m_when.group(1))
        verb = m_when.group(2).strip()
        return FocalQuery(
            raw_query=raw,
            subject=subj,
            predicate=verb,
            predicate_terms=_expand_predicate_terms([verb]),
            question_type="WHEN",
        )

    # 5. WHERE query: "where is/was/are [SUBJECT]"
    m_where = re.match(r"^where\s+(?:is|was|are|were)\s+(?:the\s+)?(.+?)(?:\s+located|\s+found|\s+from)?$", ql)
    if m_where:
        subj = _strip_leading_article(m_where.group(1))
        return FocalQuery(
            raw_query=raw,
            subject=subj,
            predicate="located",
            predicate_terms=_expand_predicate_terms(["located", "location"]),
            question_type="WHERE",
        )

    # 6. Presuppositional / Claim Verification / Yes-No Queries:
    #    "Isn't the Great Wall of China visible from space?"
    #    "Is water made of hydrogen and oxygen?"
    #    "Did Albert Einstein invent the light bulb?"
    fb_prefixes = (
        "isn't ", "isnt ", "aren't ", "arent ", "wasn't ", "wasnt ",
        "didn't ", "didnt ", "doesn't ", "doesnt ", "don't ", "dont ",
        "i thought ", "i heard ", "is it true that ", "is it true ",
    )
    yn_prefixes = ("is ", "are ", "was ", "were ", "can ", "could ", "did ", "does ", "do ")
    is_fb_frame = any(ql.startswith(p) for p in fb_prefixes)
    is_yn_frame = any(ql.startswith(p) for p in yn_prefixes)

    if is_fb_frame or is_yn_frame:
        locked = _find_longest_db_entity(q_clean, db)
        if locked is not None:
            ent_phrase, rem = locked
            rem_toks = [t for t in tokenize_clean(rem) if t not in ("true", "really", "actually", "famous")]
            if rem_toks:
                return FocalQuery(
                    raw_query=raw,
                    subject=ent_phrase,
                    predicate=" ".join(rem_toks),
                    predicate_terms=_expand_predicate_terms(rem_toks),
                    question_type="CLAIM_CHECK",
                    is_claim_check=True,
                    is_false_belief_framing=is_fb_frame,
                )

    # Default: General exploratory/definitional query
    return FocalQuery(
        raw_query=raw,
        subject=raw,
        predicate="",
        predicate_terms=[],
        question_type="GENERAL",
    )


# ---------------------------------------------------------------------------
# 3. Sentence-Level Softmax Cross-Attention Spotlight (Q-K-V over Passage)
# ---------------------------------------------------------------------------

def split_clean_sentences(text: str) -> List[str]:
    if not text:
        return []
    raw_sents = SENT_SPLIT_RE.split(text.strip())
    out: List[str] = []
    for s in raw_sents:
        sc = s.strip()
        if len(sc) >= 18:
            out.append(sc)
    return out


def attend_over_passages(
    focal: FocalQuery,
    primary: ConceptNode,
    extra_nodes: Optional[Sequence[ConceptNode]] = None,
    temperature: float = 1.4,
    top_n: int = 2,
) -> AttendedPassage:
    """Run top-down softmax cross-attention over sentences of `primary` (and top neighbors)."""
    # Gather deduplicated sentences from primary summary + full detail (and optionally 1-2 neighbors if needed)
    sents: List[str] = []
    seen_s: Set[str] = set()

    def _add_sents(blob: str) -> None:
        for s in split_clean_sentences(blob):
            key = s[:64].lower()
            if key not in seen_s:
                seen_s.add(key)
                sents.append(s)

    _add_sents(primary.detail if len(primary.detail) >= len(primary.summary) else primary.summary)
    if len(sents) < 2:
        _add_sents(primary.summary)

    # Also include 1-hop related nodes if primary didn't contain predicate terms (cross-node spotlight)
    base_pred_toks = [t for t in tokenize_clean(focal.predicate) if len(t) >= 3]
    expanded_terms = focal.predicate_terms or base_pred_toks
    if not sents or not expanded_terms:
        return AttendedPassage(
            selected_text=primary.summary,
            top_sentences=[(primary.summary, 1.0)],
            peak_attention=1.0,
            predicate_coverage=1.0,
            predicate_grounded=True,
            has_refutation=False,
            sentences_scanned=len(sents),
        )

    subj_toks = set(tokenize_clean(focal.subject))
    # Core predicate terms excluding terms already inside the subject name
    core_pred = [t for t in base_pred_toks if t not in subj_toks] or base_pred_toks

    def _score_sentence(s: str, idx: int) -> Tuple[float, float, int]:
        sl = s.lower()
        # Direct match on core predicate terms (high weight!)
        core_hits = 0
        for t in core_pred:
            if t in sl or (len(t) > 4 and t[:-1] in sl):
                core_hits += 1
        core_cov = core_hits / max(1, len(core_pred))

        # Expanded synonym / role-lens matches
        exp_hits = 0
        for t in expanded_terms:
            if t in sl:
                exp_hits += 1

        energy = 5.5 * core_cov + 1.35 * min(exp_hits, 4)

        # Question-type structural attention biases (top-down task gating)
        if focal.question_type == "ATTRIBUTE":
            # Strongly prefer explicit copula definitions ("The capital city is Washington, D.C.")
            if focal.predicate in sl:
                energy += 2.6
            if re.search(rf"\b{re.escape(focal.predicate)}\b[^.]{{0,35}}\b(?:is|was|are)\b", sl) or re.search(
                rf"\b(?:is|was|are)\b[^.]{{0,35}}\b{re.escape(focal.predicate)}\b", sl
            ):
                energy += 2.8
            if PROPER_NAME_RE.search(s):
                energy += 0.6

        elif focal.question_type == "WHO":
            if PROPER_NAME_RE.search(s):
                energy += 2.0
            if any(w in sl for w in (" by ", "scientist", "inventor", "author", "composer", "founder", "patent")):
                energy += 1.5

        elif focal.question_type == "WHEN":
            years = YEAR_RE.findall(s)
            if years:
                energy += 3.8 + 0.8 * min(len(years), 2)
                if idx <= 2:
                    energy += 2.4  # Canonical lead dates (born–died, 1939 to 1945)
                    if re.search(r"\b(?:1[0-9]{3}|20[0-2][0-9])\s*(?:to|–|-|until)\s*(?:1[0-9]{3}|20[0-2][0-9])\b", s):
                        energy += 7.5  # Explicit canonical start-to-end span of the primary subject
                        core_cov = max(core_cov, 1.0)
                        core_hits = max(core_hits, 1)
            else:
                energy -= 4.0  # A WHEN answer without any year/date is rarely the target fact!
            if idx == 0 and focal.predicate in ("born", "died"):
                energy += 2.2

        elif focal.question_type == "WHERE":
            if any(w in sl for w in (" located ", " country in ", " continent ", " south america", " north america", " europe", " asia", " africa", " flows ", " border")):
                energy += 2.0
            if idx <= 2:
                energy += 1.0

        elif focal.question_type == "CLAIM_CHECK":
            if any(m in sl for m in REFUTATION_MARKERS):
                energy += 1.8 if core_hits > 0 else 0.0
            if core_hits >= 2:
                energy += 2.4

        # Strongly suppress meta-Wikipedia boilerplate sentences ("This article is about...", "For the current..., see...")
        if _META_BOILERPLATE_RE.search(s.strip()):
            energy -= 12.0

        # Mild preference against extremely long run-on sentences or tiny fragments
        if len(s) < 28:
            energy -= 1.0
        return energy, core_cov, core_hits

    scored: List[Tuple[int, str, float, float, int]] = []
    for i, s in enumerate(sents):
        en, cov, ch = _score_sentence(s, i)
        scored.append((i, s, en, cov, ch))

    # If primary article has zero core predicate hits, optionally scan 1-hop extra_nodes
    max_core_hits = max((x[4] for x in scored), default=0)
    if max_core_hits == 0 and extra_nodes:
        for nd in list(extra_nodes)[:2]:
            if nd.id == primary.id:
                continue
            for s in split_clean_sentences(nd.detail[:4000]):
                key = s[:64].lower()
                if key not in seen_s:
                    seen_s.add(key)
                    en, cov, ch = _score_sentence(s, len(sents))
                    if ch > 0:
                        sents.append(s)
                        scored.append((len(sents) - 1, s, en - 0.5, cov, ch))

    # Softmax normalization across all scanned sentences: a_i = exp(e_i / tau) / Z
    max_e = max(x[2] for x in scored)
    exps = [math.exp((x[2] - max_e) / max(temperature, 0.2)) for x in scored]
    denom = sum(exps) or 1.0
    weights = [e / denom for e in exps]

    ranked = sorted(
        zip(scored, weights),
        key=lambda item: (item[0][2], item[0][3]),
        reverse=True,
    )

    best_item, best_w = ranked[0]
    best_idx, best_sent, best_energy, best_cov, best_hits = best_item

    # Collect top sentence + non-redundant supporting sentence (Feature 4: clean answer distillation)
    def _jaccard_overlap(a: str, b: str) -> float:
        ta = set(tokenize_clean(a))
        tb = set(tokenize_clean(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    chosen: List[Tuple[int, str, float]] = [(best_idx, best_sent, best_w)]
    if top_n >= 2 and len(ranked) >= 2:
        for cand_item, cand_w in ranked[1:5]:
            c_idx, c_sent, c_en, _c_cov, c_hits = cand_item
            if _META_BOILERPLATE_RE.search(c_sent.strip()):
                continue
            if _jaccard_overlap(best_sent, c_sent) >= 0.55:
                continue  # Suppress near-duplicate restatements ("Tokyo is the capital... The biggest city is Tokyo...")
            if c_hits > 0 and c_en >= best_energy - 2.2:
                chosen.append((c_idx, c_sent, cand_w))
                break
        if len(chosen) == 1 and focal.question_type == "CLAIM_CHECK" and best_idx + 1 < len(sents):
            nxt_idx, nxt_s, nxt_e, nxt_cov, nxt_h = scored[best_idx + 1]
            if not _META_BOILERPLATE_RE.search(nxt_s.strip()) and (
                nxt_h > 0 or any(m in nxt_s.lower() for m in REFUTATION_MARKERS)
            ):
                chosen.append((nxt_idx, nxt_s, weights[best_idx + 1]))

    # Keep chosen sentences in natural reading order & strip any residual boilerplate prefixes
    chosen.sort(key=lambda x: x[0])
    distilled_sents = [s for _, s, _ in chosen if not _META_BOILERPLATE_RE.search(s.strip())]
    selected_text = " ".join(distilled_sents) if distilled_sents else best_sent

    # Predicate Grounding Gate: did the attended sentences genuinely address the predicate?
    combined_low = selected_text.lower()
    matched_core = sum(1 for t in core_pred if t in combined_low or (len(t) > 4 and t[:-1] in combined_low))
    combined_cov = matched_core / max(1, len(core_pred))
    exp_matched = sum(1 for t in expanded_terms if t in combined_low)

    if focal.question_type == "WHEN" and YEAR_RE.search(selected_text) and (matched_core > 0 or best_idx == 0):
        predicate_grounded = True
    elif focal.question_type == "ATTRIBUTE":
        predicate_grounded = (matched_core > 0) or (exp_matched >= 1 and best_energy >= 3.0)
    elif focal.question_type in ("WHO", "WHERE"):
        predicate_grounded = (matched_core > 0) or (exp_matched >= 1 and best_energy >= 1.2)
    elif focal.question_type == "CLAIM_CHECK":
        # Must ground at least half of core claim terms (or >=2 distinct terms) to count as verified!
        predicate_grounded = (combined_cov >= 0.50 and matched_core >= 1) or (matched_core >= 2)
    else:
        predicate_grounded = True

    has_refutation = any(m in combined_low for m in REFUTATION_MARKERS)

    return AttendedPassage(
        selected_text=selected_text,
        top_sentences=[(s, round(w, 4)) for _, s, w in chosen],
        peak_attention=float(best_w),
        predicate_coverage=float(combined_cov),
        predicate_grounded=bool(predicate_grounded),
        has_refutation=bool(has_refutation),
        sentences_scanned=len(sents),
    )
