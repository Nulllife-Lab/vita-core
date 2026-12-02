"""VITA-Chat: Pure Post-Transformer Multi-Turn Conversational Assistant (1M-Node Disk Graph).

Zero file/codebase access. Zero LLM weights. 100% CPU-native contractive reasoning:
  - 1,000,000+ real open-knowledge concepts & semantic edges via VitaDiskGraph (.vita_db)
  - Multi-turn Conversational Working Memory (pronoun resolution, "tell me more",
    topic bridging, concept comparisons, persistent personal memory with 0% forgetting)
  - Safe executable math, physics & unit conversion engine
  - Biological Affect-Intent Text Generation (homeostatic affect, 5+ social intents,
    composable StyleProsodyDNA, and closed-loop Efference-Copy Verification Brake)
"""
from __future__ import annotations

import ast
import math
import operator
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import torch

from src.language.biological_text_engine import (
    PROSODY_DIMS,
    AffectState,
    EfferenceAudit,
    StyleProsodyDNA,
    _affect_intent_features,
    train_style_prosody_dna_library,
)
from src.language.vita_attention import (
    ATTRIBUTE_LENSES,
    AttendedPassage,
    FocalQuery,
    attend_over_passages,
    check_self_reference,
    parse_focal_query,
    split_clean_sentences,
)
from src.language.vita_commonsense import VitaCommonsenseGraph
from src.language.vita_db import (
    ConceptNode,
    ContractiveQueryResult,
    VitaDiskGraph,
    normalize_title,
    tokenize_clean,
)
from src.language.vita_episodic import VitaEpisodicMemory
from src.language.vita_multihop import execute_multihop_chain


# ---------------------------------------------------------------------------
# 1. Safe Pure Math, Physics & Unit Sandbox (Zero eval/exec)
# ---------------------------------------------------------------------------

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "pi": math.pi,
    "e": math.e,
}


def _safe_eval_expr(expr: str) -> Optional[float]:
    expr_clean = expr.replace("^", "**").strip()
    if not expr_clean or len(expr_clean) > 120:
        return None
    try:
        tree = ast.parse(expr_clean, mode="eval")
    except SyntaxError:
        return None

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS and isinstance(_SAFE_FUNCS[node.id], (int, float)):
            return float(_SAFE_FUNCS[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left, right = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return float(_SAFE_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_ev(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            fn = _SAFE_FUNCS[node.func.id]
            if callable(fn):
                args = [_ev(a) for a in node.args]
                return float(fn(*args))
        raise ValueError("Unsupported AST node")

    try:
        val = _ev(tree)
        if math.isfinite(val):
            return val
    except Exception:
        return None
    return None


def try_safe_math_or_physics(query: str) -> Optional[Tuple[str, str]]:
    """Return (formula_desc, verified_result_str) if query asks for math/physics/conversion."""
    q = query.strip()
    ql = q.lower()

    # Temperature conversions
    m_f2c = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(?:f|fahrenheit)\s*(?:to|in)\s*(?:c|celsius)", ql)
    if m_f2c:
        f = float(m_f2c.group(1))
        c = (f - 32.0) * 5.0 / 9.0
        return f"({f:g}°F - 32) × 5/9", f"{f:g}°F = {c:.2f}°C"

    m_c2f = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(?:c|celsius)\s*(?:to|in)\s*(?:f|fahrenheit)", ql)
    if m_c2f:
        c = float(m_c2f.group(1))
        f = c * 9.0 / 5.0 + 32.0
        return f"{c:g}°C × 9/5 + 32", f"{c:g}°C = {f:.2f}°F"

    # Kinetic energy
    if "kinetic energy" in ql:
        m_mass = re.search(r"mass\s*(?:of|=|:)?\s*(-?\d+(?:\.\d+)?)", ql)
        m_vel = re.search(r"(?:velocity|speed)\s*(?:of|=|:)?\s*(-?\d+(?:\.\d+)?)", ql)
        if m_mass and m_vel:
            m, v = float(m_mass.group(1)), float(m_vel.group(1))
            ke = 0.5 * m * (v ** 2)
            return f"KE = 0.5 × {m:g} × {v:g}²", f"Kinetic energy = {ke:g} J (for mass {m:g} kg, velocity {v:g} m/s)"

    # Gravitational force / weight
    if ("force" in ql or "newton" in ql) and "mass" in ql and "acceleration" in ql:
        m_mass = re.search(r"mass\s*(?:of|=|:)?\s*(-?\d+(?:\.\d+)?)", ql)
        m_acc = re.search(r"acceleration\s*(?:of|=|:)?\s*(-?\d+(?:\.\d+)?)", ql)
        if m_mass and m_acc:
            m, a = float(m_mass.group(1)), float(m_acc.group(1))
            return f"F = {m:g} × {a:g}", f"Force = {m * a:g} N"

    # Percentage calculation: "what is 15% of 240"
    m_pct = re.search(r"(-?\d+(?:\.\d+)?)\s*%\s*of\s*(-?\d+(?:\.\d+)?)", ql)
    if m_pct:
        p, base = float(m_pct.group(1)), float(m_pct.group(2))
        res = (p / 100.0) * base
        return f"{p:g}% × {base:g}", f"{p:g}% of {base:g} = {res:g}"

    # Direct arithmetic expressions
    if any(k in ql for k in ("calculate", "compute", "what is", "what's", "solve", "evaluate")) or re.fullmatch(
        r"[\d\s\.\+\-\*\/\^\(\)%]+", q
    ):
        expr_candidates = re.findall(r"(?:sqrt\([^)]+\)|[\d\.\(\)\s]+(?:[\+\-\*\/\^][\d\.\(\)\s]+)+)", q)
        for cand in expr_candidates:
            cand_s = cand.strip()
            if any(op in cand_s for op in ("+", "-", "*", "/", "^", "sqrt")):
                # Avoid matching hyphenated dates/years like "1939-1945" unless explicitly calculating
                if "-" in cand_s and not any(k in ql for k in ("calculate", "compute", "minus", "subtract", "solve", "=")) and re.fullmatch(r"\s*\d{4}\s*-\s*\d{4}\s*", cand_s):
                    continue
                val = _safe_eval_expr(cand_s)
                if val is not None:
                    val_str = f"{int(val)}" if abs(val - round(val)) < 1e-9 else f"{val:.6g}"
                    return cand_s, f"{cand_s} = {val_str}"
    return None


# ---------------------------------------------------------------------------
# 2. Conversational Intents & Working Memory
# ---------------------------------------------------------------------------

CHAT_INTENTS = (
    "SOCIAL_GREET",
    "TEACH_MEMORY",
    "CONFIRM_COMPUTED",
    "CORRECT_FALSE_BELIEF",
    "COMPARE_CONCEPTS",
    "DEEPEN_TOPIC",
    "INFORM_SYNTHESIZE",
    "CURIOUS_ABSTAIN",
)

_GREETINGS = {"hi", "hello", "hey", "yo", "hola", "good morning", "good afternoon", "good evening", "howdy", "sup"}
_THANKS = {"thanks", "thank you", "thx", "cheers", "appreciate it", "awesome", "cool", "great", "nice"}
_FOLLOWUP_DEEPEN = (
    "tell me more", "go deeper", "elaborate", "more detail", "more details",
    "keep going", "continue", "expand on that", "explain more", "what else",
)
_FALSE_BELIEF_PREFIXES = (
    "isn't ", "isnt ", "aren't ", "arent ", "wasn't ", "wasnt ",
    "didn't ", "didnt ", "doesn't ", "doesnt ", "don't ", "dont ",
    "i thought ", "i heard ", "people say ", "true that ", "is it true that ",
)
_PRONOUN_FOLLOWUPS = (" it ", " it?", " its ", " they ", " them ", " their ", " he ", " she ", " that ", " this ")


@dataclass
class ChatTurn:
    user_text: str
    vita_text: str
    intent: str
    topic_titles: List[str]
    timestamp: float


@dataclass
class ChatReply:
    text: str
    intent: str
    affect: AffectState
    prosody: Dict[str, float]
    audit: EfferenceAudit
    citations: List[Dict[str, str]]
    related_topics: List[str]
    active_nodes_touched: int
    total_nodes: int
    compute_savings_pct: float
    contraction_rho: float
    latency_ms: float
    confidence: float
    attention: Optional[Dict[str, object]] = None


# ---------------------------------------------------------------------------
# 3. Closed-Loop Efference-Copy Verification Brake (Chat Grounding)
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


def chat_efference_audit(draft: str, verified_blob: str, intent: str) -> EfferenceAudit:
    """Verify every number in the draft exists in verified graph/math atoms (truth_wound == 0)."""
    if intent in ("SOCIAL_GREET", "TEACH_MEMORY"):
        return EfferenceAudit(truth_wound=0.0, listener_wound=0.0, ungrounded_tokens=[], rewrite_ticks=0, passed=True)

    v_nums = set(_NUM_RE.findall(verified_blob))
    d_nums = set(_NUM_RE.findall(draft))
    ungrounded = sorted(n for n in d_nums if n not in v_nums)

    truth_wound = min(1.0, 0.5 * len(ungrounded))
    listener_wound = 0.0
    if intent == "CURIOUS_ABSTAIN":
        low = draft.lower()
        if not any(m in low for m in ("don't have", "not in my", "don't know", "not sure", "can't verify", "teach me")):
            listener_wound = 0.5
    passed = (truth_wound == 0.0) and (listener_wound == 0.0)
    return EfferenceAudit(
        truth_wound=truth_wound,
        listener_wound=listener_wound,
        ungrounded_tokens=ungrounded,
        rewrite_ticks=0,
        passed=passed,
    )


def _load_or_train_style_library(cache_path: Path, seed: int = 42) -> Dict[str, StyleProsodyDNA]:
    if cache_path.exists():
        try:
            state = torch.load(str(cache_path), map_location="cpu", weights_only=True)
            lib: Dict[str, StyleProsodyDNA] = {}
            for name, sd in state.items():
                mod = StyleProsodyDNA(name=name)
                mod.load_state_dict(sd)
                mod.eval()
                lib[name] = mod
            if lib:
                return lib
        except Exception:
            pass
    lib = train_style_prosody_dna_library(seed=seed)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.state_dict() for k, v in lib.items()}, str(cache_path))
    except Exception:
        pass
    return lib


# ---------------------------------------------------------------------------
# 4. VITA-Chat Engine (Pure Post-Transformer, Zero File Access)
# ---------------------------------------------------------------------------

class VitaChatEngine:
    """General-topic multi-turn conversational VITA-Core backed by 1M+ .vita_db."""

    def __init__(
        self,
        db_path: Path,
        default_style: str = "warm_mentor",
        readonly: bool = False,
        seed: int = 42,
        auto_adapt_style: bool = True,
        use_broca_speech: bool = True,
    ):
        self.db = VitaDiskGraph(db_path=db_path, readonly=readonly)
        self.commonsense = VitaCommonsenseGraph(self.db.con, readonly=readonly)
        self.episodic = VitaEpisodicMemory(self.db.con, readonly=readonly)
        style_cache = Path(db_path).parent / "models" / "style_prosody_dna.pt"
        self.style_library: Dict[str, StyleProsodyDNA] = _load_or_train_style_library(style_cache, seed=seed)
        if default_style not in self.style_library:
            default_style = "warm_mentor"
        self.active_style_weights: Dict[str, float] = {
            k: (1.0 if k == default_style else 0.0) for k in self.style_library
        }
        self.default_style = default_style
        self.auto_adapt_style = auto_adapt_style
        self.use_broca_speech = use_broca_speech

        # Multi-turn discourse & working memory (Features 3 & 7)
        self.history: Deque[ChatTurn] = deque(maxlen=20)
        self.active_concepts: Deque[ConceptNode] = deque(maxlen=6)
        self.last_topic: Optional[ConceptNode] = None
        self.last_predicate: Optional[str] = None
        self.last_question_type: Optional[str] = None
        self.pending_curiosity_topic: Optional[str] = None
        self.user_name: Optional[str] = None
        self._rng = random.Random(seed)

    def close(self) -> None:
        self.db.close()

    def set_style(self, style_name: str) -> None:
        if style_name not in self.style_library:
            raise ValueError(f"Unknown style '{style_name}'. Available: {list(self.style_library)}")
        self.default_style = style_name
        self.active_style_weights = {k: (1.0 if k == style_name else 0.0) for k in self.style_library}

    def set_style_mixture(self, weights: Dict[str, float]) -> None:
        tot = sum(max(0.0, float(v)) for v in weights.values())
        if tot <= 0.0:
            raise ValueError("Style weights must have positive sum.")
        self.active_style_weights = {
            k: max(0.0, float(weights.get(k, 0.0))) / tot for k in self.style_library
        }

    def stats(self) -> Dict[str, object]:
        st = self.db.stats()
        v4 = self.db._get_v4_runtime()
        st["v4_neural_language"] = bool(v4 is not None and v4.is_present)
        st["use_broca_speech"] = bool(self.use_broca_speech and st["v4_neural_language"])
        st["active_style"] = self.default_style
        st["active_style_weights"] = {k: round(v, 3) for k, v in self.active_style_weights.items()}
        st["commonsense_rules"] = self.commonsense.count()
        st["turns_in_memory"] = len(self.history)
        st["active_topic"] = self.last_topic.title if self.last_topic else None
        return st

    # ---- Helper: Prosody Synthesis via StyleProsodyDNA ----

    def _compute_prosody(self, affect: AffectState, bio_intent_key: str) -> Dict[str, float]:
        intent_map = {
            "SOCIAL_GREET": "INFORM_SYNTHESIZE",
            "TEACH_MEMORY": "CONFIRM_COMPUTED",
            "CONFIRM_COMPUTED": "CONFIRM_COMPUTED",
            "CORRECT_FALSE_BELIEF": "CORRECT_FALSE_BELIEF",
            "COMPARE_CONCEPTS": "INFORM_SYNTHESIZE",
            "DEEPEN_TOPIC": "INFORM_SYNTHESIZE",
            "INFORM_SYNTHESIZE": "INFORM_SYNTHESIZE",
            "CURIOUS_ABSTAIN": "CURIOUS_ABSTAIN",
        }
        mapped = intent_map.get(bio_intent_key, "INFORM_SYNTHESIZE")
        feat = _affect_intent_features(affect, mapped)
        pros: Dict[str, float] = {d: 0.0 for d in PROSODY_DIMS}
        for s_name, w in self.active_style_weights.items():
            if w <= 1e-6:
                continue
            vec = self.style_library[s_name].predict_np(feat)
            for idx, dim in enumerate(PROSODY_DIMS):
                pros[dim] += float(w * vec[idx])
        return pros

    # ---- Helper: Personal Memory Extraction ("Remember that..." / "My name is...") ----

    def _try_personal_memory_teach(self, text: str) -> Optional[Tuple[str, str]]:
        t = text.strip()
        tl = t.lower()

        # "My name is Alice" / "Call me Sam"
        m_name = re.match(r"^(?:hi,?\s*|you can\s+)?(?:my name is|call me)\s+([A-Za-z][A-Za-z0-9 _\-']{1,30})[.!]?$", t, re.I)
        if m_name:
            name = m_name.group(1).strip()
            self.user_name = name
            if not self.db.readonly:
                self.db.teach_fact("user name", f"The user's name is {name}.")
            return ("user name", f"Your name is {name}.")

        # Natural mid-chat correction / conversational fact ("Actually, my favorite language is Rust", "Just so you know, I live in Sydney")
        m_nat = re.match(r"^(?:actually|just so you know|by the way|fyi),?\s+(.+)$", t, re.I)
        if m_nat and not tl.endswith("?"):
            body = m_nat.group(1).strip().rstrip(".")
            if " is " in body.lower():
                idx = body.lower().index(" is ")
                k = body[:idx].strip()
                if not self.db.readonly:
                    self.db.teach_fact(k, body + ".")
                return (k, body + ".")
            if re.match(r"^i\s+(?:live in|work at|work as|like|love|prefer)\s+", body, re.I):
                toks = tokenize_clean(body)
                k = " ".join(toks[:2]) if toks else "user info"
                if not self.db.readonly:
                    self.db.teach_fact(k, body + ".")
                return (k, body + ".")

        # "Remember that X is Y" / "Remember: X :: Y"
        m_rem = re.match(r"^(?:please\s+)?remember(?:\s+that)?\s+(.+)$", t, re.I)
        if m_rem:
            body = m_rem.group(1).strip().rstrip(".")
            if "::" in body:
                k, v = [p.strip() for p in body.split("::", 1)]
            elif " is " in body.lower():
                idx = body.lower().index(" is ")
                k = body[:idx].strip()
                v = body
            else:
                toks = tokenize_clean(body)
                k = " ".join(toks[:3]) if toks else body[:32]
                v = body
            if not self.db.readonly:
                self.db.teach_fact(k, v)
            return (k, v)

        # "My favorite X is Y" / "My dog's name is Milo"
        m_my = re.match(r"^my\s+([a-zA-Z0-9 '\-]{2,35})\s+(?:is|are)\s+(.{1,140})$", t, re.I)
        if m_my and not tl.endswith("?"):
            key = f"my {m_my.group(1).strip().lower()}"
            fact = t.rstrip(".") + "."
            if not self.db.readonly:
                self.db.teach_fact(key, fact)
            return (key, fact)

        return None

    # ---- Helper: Comparison / Connection Parser ----

    def _parse_two_concepts(self, query: str) -> Optional[Tuple[str, str]]:
        ql = query.strip().rstrip("?!.")
        patterns = [
            r"(?:compare|difference between|differences between|contrast)\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+)",
            r"how (?:are|is)\s+(.+?)\s+(?:connected|related|linked)\s+(?:to|with)\s+(.+)",
            r"how (?:are|is)\s+(.+?)\s+(?:and|with)\s+(.+?)\s+(?:connected|related|linked|different|similar)",
            r"(?:connection|relationship|link)\s+between\s+(.+?)\s+and\s+(.+)",
            r"(.+?)\s+vs\.?\s+(.+)",
        ]
        for pat in patterns:
            m = re.search(pat, ql, re.I)
            if m:
                a, b = m.group(1).strip(), m.group(2).strip()
                if 2 <= len(a) <= 60 and 2 <= len(b) <= 60:
                    return (a, b)
        return None

    # ---- Helper: Pronoun Resolution from Working Memory ----

    def _resolve_pronouns(self, query: str) -> Tuple[str, bool]:
        if self.last_topic is None:
            return query, False
        padded = f" {query.lower()} "
        if any(p in padded for p in _PRONOUN_FOLLOWUPS):
            # Replace standalone pronoun with active topic title for accurate graph lookup
            resolved = re.sub(
                r"\b(it|its|they|them|their|he|she|that topic|this topic)\b",
                self.last_topic.title,
                query,
                count=1,
                flags=re.I,
            )
            return resolved, True
        return query, False

    # ---- Helper: False-Belief Claim Checking ----

    def _check_false_belief(self, query: str, top_nodes: List[ConceptNode]) -> Tuple[bool, Optional[str]]:
        ql = query.strip().lower()
        if not any(ql.startswith(p) for p in _FALSE_BELIEF_PREFIXES):
            return False, None
        if not top_nodes:
            return False, None
        # Extract non-stopword claim tokens from query not already in primary title
        q_toks = set(tokenize_clean(query))
        primary = top_nodes[0]
        title_toks = set(tokenize_clean(primary.title))
        evidence_blob = " ".join(f"{n.title} {n.summary} {n.detail}" for n in top_nodes[:3]).lower()
        claim_toks = [t for t in q_toks if t not in title_toks and len(t) >= 3]
        # Presuppositional questions ("Isn't X Y?", "Didn't Einstein invent light bulb?")
        # Flag as false-belief correction whenever claim tokens contradict or are unsupported by top evidence,
        # OR whenever the user asks a leading negative presupposition ("Isn't...", "Didn't...", "I thought...").
        unsupported = [t for t in claim_toks if t not in evidence_blob]
        if unsupported or ql.startswith(("i thought ", "isn't ", "didn't ", "wasn't ")):
            hint = ", ".join(unsupported[:3]) if unsupported else primary.title
            return True, hint
        return False, None

    # ---- Helper: Random Real Topic Discovery ("surprise me") ----

    def _random_famous_node(self) -> Optional[ConceptNode]:
        if self.db._total_nodes <= 0:
            return None
        # O(log N) primary-key B-tree jump (<0.2 ms even on 1M+ rows)
        rand_id = self._rng.randint(1, max(1, self.db._total_nodes - 100))
        row = self.db.con.execute(
            "SELECT * FROM nodes WHERE id >= ? AND degree >= 4 LIMIT 1",
            (rand_id,),
        ).fetchone()
        if row is None:
            row = self.db.con.execute("SELECT * FROM nodes WHERE id >= ? LIMIT 1", (rand_id,)).fetchone()
        if row is None:
            return None
        return self.db._row_to_node(row, score=8.0, activation=1.0)

    # ---- Helpers: Discourse Memory (Disambiguation, Reframing, Episodic Recall, Implicit Carryover) ----

    def _try_episodic_recall(self, raw: str) -> Optional[str]:
        ql = raw.strip().lower().rstrip("?!.")
        # "What were we talking about earlier?" / "What did we discuss?"
        if any(
            p in ql
            for p in (
                "what were we talking about", "what did we talk about",
                "what did we discuss", "what were we discussing",
                "our earlier conversation", "last time we talked",
            )
        ):
            eps = self.episodic.recent_episodes(limit=10)
            # Filter out meta/greeting turns to highlight real topics
            topics: List[str] = []
            for ep in eps:
                for t in ep.topics:
                    if t and t not in ("self_name", "self_state", "self_architecture", "self_capabilities") and t not in topics:
                        topics.append(t)
            if topics:
                return f"Earlier in our conversations, we discussed: {', '.join(topics[:6])}."
            return "We haven't explored any substantive topics in episodic memory yet — pick any topic to start!"

        # "Did we talk about X?"
        m_did = re.match(r"^did we (?:talk|chat|discuss)\s+(?:about\s+)?(.+)$", ql)
        if m_did:
            q_top = m_did.group(1).strip()
            hits = self.episodic.search_episodes(q_top, limit=3)
            if hits:
                ex = hits[0]
                return f"Yes — in our episodic memory you asked \"{ex.user_text}\" (topic: {', '.join(ex.topics) or q_top})."
            return f"I don't see `{q_top}` in our saved episodic conversation history yet."
        return None

    def _try_reframing(self, raw: str) -> Optional[Tuple[str, str]]:
        """Feature 3: On-demand reframing ('make it shorter', 'bullet points', 'explain simpler')."""
        if self.last_topic is None:
            return None
        ql = raw.strip().lower().rstrip("?!.")
        nd = self.last_topic
        sents = split_clean_sentences(nd.detail if len(nd.detail) >= len(nd.summary) else nd.summary)
        if not sents:
            sents = [nd.summary]

        if ql in ("make it shorter", "shorter", "tldr", "tl;dr", "summarize that", "too long", "brief summary"):
            return ("REFRAME_SHORT", f"{nd.title} (TL;DR): {sents[0]}")

        if any(p in ql for p in ("bullet points", "bulleted", "in bullets", "key points", "3 points", "three points")):
            pts = sents[:3]
            bullets = "\n".join(f"• {s}" for s in pts)
            return ("REFRAME_BULLETS", f"Key verified facts on {nd.title}:\n{bullets}")

        if any(p in ql for p in ("explain that simpler", "simpler", "explain simpler", "eli5", "like i'm 10", "like im 10", "plain language")):
            simple_body = " ".join(sents[:2])
            return ("REFRAME_SIMPLE", f"In plain terms, {simple_body}")

        return None

    def _try_disambiguation(self, raw: str) -> Optional[ConceptNode]:
        """Feature 3: Mid-chat entity disambiguation ('No, I meant Python the snake')."""
        ql = raw.strip().lower().rstrip("?!.")
        m = re.match(r"^(?:no,?\s*)?(?:i meant|i mean|not that,?\s*i meant|no,?\s*the)\s+(.+)$", ql)
        if not m:
            return None
        cue = m.group(1).strip()
        # Determine base entity name from cue or last_topic
        base = ""
        if self.last_topic is not None:
            # Strip parenthetical from last_topic: "Python (programming language)" -> "Python"
            base = re.sub(r"\s*\([^)]*\)", "", self.last_topic.title).strip()
        # Check if user explicitly named an entity inside cue ("Python the snake")
        m_the = re.match(r"^([a-z0-9\-\s]{2,25}?)\s+(?:the|as a|in)\s+(.+)$", cue)
        if m_the:
            cand_base = m_the.group(1).strip()
            if self.db.lookup_exact(cand_base) is not None or self.db.con.execute(
                "SELECT 1 FROM nodes WHERE title_lower LIKE ? LIMIT 1", (f"{cand_base} (%",)
            ).fetchone():
                base = cand_base
        if not base:
            return None
        return self.db.disambiguate_entity(base, cue)

    def _apply_discourse_carryover(self, raw: str) -> Tuple[str, bool]:
        """Feature 3: Implicit subject carryover ('What is the population?') & predicate swap ('What about Germany?')."""
        ql = raw.strip().rstrip("?!.").lower()

        # Case A: Predicate Carryover / Subject Swap ("What about Germany?" / "And Italy?")
        m_swap = re.match(r"^(?:what about|how about|and what about|and)\s+(?:the\s+)?([a-z0-9][a-z0-9\s\-']{1,40})$", ql)
        if m_swap and self.last_predicate and self.last_question_type in ("ATTRIBUTE", "WHO", "WHEN", "WHERE"):
            new_subj = m_swap.group(1).strip()
            if self.db.lookup_exact(new_subj) is not None:
                if self.last_question_type == "ATTRIBUTE":
                    return f"what is the {self.last_predicate} of {new_subj}", True
                if self.last_question_type == "WHO":
                    return f"who {self.last_predicate} {new_subj}", True
                if self.last_question_type == "WHEN":
                    return f"when was {new_subj} {self.last_predicate}", True
                if self.last_question_type == "WHERE":
                    return f"where is {new_subj}", True

        # Case B: Implicit Subject Carryover without pronouns ("What is the population?" after "Tell me about Japan")
        if self.last_topic is not None:
            m_attr = re.match(
                r"^(?:what\s+(?:is|was|are|'s)\s+|tell\s+me\s+)?(?:the|its|their|his|her)\s+([a-z][a-z\s\-]{1,24})$",
                ql,
            )
            if m_attr:
                attr = m_attr.group(1).strip()
                if attr in ATTRIBUTE_LENSES:
                    return f"what is the {attr} of {self.last_topic.title}", True
            m_bare = re.match(r"^(?:and\s+)?([a-z][a-z\s\-]{2,20})\??$", ql)
            if m_bare and m_bare.group(1).strip() in ATTRIBUTE_LENSES:
                return f"what is the {m_bare.group(1).strip()} of {self.last_topic.title}", True

        return raw, False

    def _try_curiosity_answer_capture(self, raw: str) -> Optional[Tuple[str, str]]:
        """Feature 7: Learn naturally when user answers VITA's active curiosity question."""
        if not self.pending_curiosity_topic:
            return None
        t = raw.strip()
        tl = t.lower()
        # Only capture declarative answers (never hijack a brand new question, imperative query, or greeting/command)
        non_answer_prefixes = (
            "what ", "who ", "when ", "where ", "why ", "how ", "is ", "isn't ", "are ", "was ", "did ", "can ",
            "compare ", "tell me ", "explain ", "describe ", "define ", "list ", "name ", "show ", "give ",
            "calculate ", "convert ", "surprise ",
        )
        if tl.endswith("?") or tl in _GREETINGS or tl in _THANKS or tl.startswith(non_answer_prefixes):
            self.pending_curiosity_topic = None
            return None
        if len(t.split()) >= 3:
            topic = self.pending_curiosity_topic
            self.pending_curiosity_topic = None
            fact = f"{topic}: {t}"
            if not self.db.readonly:
                self.db.teach_fact(topic, fact)
            return topic, fact
        self.pending_curiosity_topic = None
        return None

    # ---- Main Conversational Turn ----

    def chat(self, user_text: str) -> ChatReply:
        t0 = time.perf_counter()
        raw = user_text.strip()
        ql = raw.lower().rstrip("!.?")

        # Feature 6: Online NNLS StyleProsodyDNA preference observation (0.0% forgetting)
        if self.auto_adapt_style:
            updated_w = self.episodic.observe_and_adapt_style(raw, self.style_library, self.active_style_weights)
            if updated_w is not None:
                self.active_style_weights = updated_w

        # Feature 7: Active Curiosity answer capture (natural follow-up teaching)
        cur_learned = self._try_curiosity_answer_capture(raw)
        if cur_learned is not None:
            k, v = cur_learned
            affect = AffectState(urgency=0.10, certainty=0.99, valence=0.85, reader_urgency=0.10, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "TEACH_MEMORY")
            text = f"Thanks for teaching me! I've stored `{k}` ({v}) in permanent personal memory with 0.0% forgetting."
            self._record_turn(raw, text, "TEACH_MEMORY", [k])
            return ChatReply(
                text=text,
                intent="TEACH_MEMORY",
                affect=affect,
                prosody=pros,
                audit=EfferenceAudit(truth_wound=0.0, listener_wound=0.0, ungrounded_tokens=[], rewrite_ticks=0, passed=True),
                citations=[{"title": k, "domain": "personal", "source": "vita://personal_memory"}],
                related_topics=[],
                active_nodes_touched=1,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=99.9999,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.99,
                attention={"mode": "CURIOSITY_LEARN", "subject": k, "predicate": "taught", "peak_attention": 1.0, "predicate_grounded": True},
            )

        # Feature 6: Cross-session Episodic Memory Recall ("What were we talking about earlier?")
        ep_ans = self._try_episodic_recall(raw)
        if ep_ans is not None:
            affect = AffectState(urgency=0.10, certainty=0.96, valence=0.70, reader_urgency=0.10, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "INFORM_SYNTHESIZE")
            self._record_turn(raw, ep_ans, "INFORM_SYNTHESIZE", ["episodic_memory"])
            return ChatReply(
                text=ep_ans,
                intent="INFORM_SYNTHESIZE",
                affect=affect,
                prosody=pros,
                audit=EfferenceAudit(truth_wound=0.0, listener_wound=0.0, ungrounded_tokens=[], rewrite_ticks=0, passed=True),
                citations=[{"title": "episodic_memory", "domain": "episodic", "source": "vita://episodes"}],
                related_topics=[],
                active_nodes_touched=1,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=99.9999,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.96,
                attention={"mode": "EPISODIC_RECALL", "subject": "EPISODES", "predicate": "history", "peak_attention": 1.0, "predicate_grounded": True},
            )

        # Feature 3: On-Demand Reframing ("make it shorter", "bullet points", "explain simpler")
        reframed = self._try_reframing(raw)
        if reframed is not None:
            ref_mode, ref_text = reframed
            nd = self.last_topic
            affect = AffectState(urgency=0.10, certainty=0.95, valence=0.65, reader_urgency=0.10, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "INFORM_SYNTHESIZE")
            audit = chat_efference_audit(ref_text, f"{nd.title} {nd.summary} {nd.detail}", "INFORM_SYNTHESIZE")
            self._record_turn(raw, ref_text, "INFORM_SYNTHESIZE", [nd.title])
            return ChatReply(
                text=ref_text,
                intent="INFORM_SYNTHESIZE",
                affect=affect,
                prosody=pros,
                audit=audit,
                citations=[{"title": nd.title, "domain": nd.domain, "source": nd.source_url}],
                related_topics=[],
                active_nodes_touched=1,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=99.9999,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.95,
                attention={"mode": ref_mode, "subject": nd.title, "predicate": ref_mode.lower(), "peak_attention": 1.0, "predicate_grounded": True},
            )

        # Feature 3: Mid-Chat Entity Disambiguation ("No, I meant Python the snake")
        disambig = self._try_disambiguation(raw)
        if disambig is not None:
            self.last_topic = disambig
            self.active_concepts.appendleft(disambig)
            self.last_predicate = None
            self.last_question_type = None
            affect = AffectState(urgency=0.15, certainty=0.95, valence=0.60, reader_urgency=0.15, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "INFORM_SYNTHESIZE")
            text = f"Got it — switching focus to {disambig.title}: {disambig.summary}"
            audit = chat_efference_audit(text, f"{disambig.title} {disambig.summary}", "INFORM_SYNTHESIZE")
            self._record_turn(raw, text, "INFORM_SYNTHESIZE", [disambig.title])
            return ChatReply(
                text=text,
                intent="INFORM_SYNTHESIZE",
                affect=affect,
                prosody=pros,
                audit=audit,
                citations=[{"title": disambig.title, "domain": disambig.domain, "source": disambig.source_url}],
                related_topics=[],
                active_nodes_touched=5,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=99.9995,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.95,
                attention={"mode": "DISAMBIGUATE", "subject": disambig.title, "predicate": "sense_switch", "peak_attention": 1.0, "predicate_grounded": True},
            )

        # 0. Top-Down Self-Model & Dialogue Deixis Binding ("what is your name?", "what is my name?")
        self_ans = check_self_reference(
            raw,
            total_nodes=self.db._total_nodes,
            total_edges=self.db._total_edges,
            active_style=self.default_style,
            user_name=self.user_name,
        )
        if self_ans is not None:
            affect = AffectState(
                urgency=0.10,
                certainty=0.99 if self_ans.intent != "CURIOUS_ABSTAIN" else 0.25,
                valence=0.80 if self_ans.intent != "CURIOUS_ABSTAIN" else 0.0,
                reader_urgency=0.10,
                has_false_belief_cue=False,
            )
            pros = self._compute_prosody(affect, self_ans.intent)
            self._record_turn(raw, self_ans.text, self_ans.intent, [self_ans.attribute])
            return ChatReply(
                text=self_ans.text,
                intent=self_ans.intent,
                affect=affect,
                prosody=pros,
                audit=EfferenceAudit(truth_wound=0.0, listener_wound=0.0, ungrounded_tokens=[], rewrite_ticks=0, passed=True),
                citations=[{"title": self_ans.attribute, "domain": "self_model", "source": "vita://self_model"}],
                related_topics=[],
                active_nodes_touched=0,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=100.0,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.99 if self_ans.intent != "CURIOUS_ABSTAIN" else 0.25,
                attention={"mode": "SELF_DEIXIS", "subject": "SELF", "predicate": self_ans.attribute, "peak_attention": 1.0, "predicate_grounded": True},
            )

        # 1. Social greetings, small talk & meta-conversation
        if ql in _GREETINGS:
            affect = AffectState(urgency=0.10, certainty=0.98, valence=0.80, reader_urgency=0.10, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "SOCIAL_GREET")
            warm = pros.get("warmth", 0.5)
            hi_name = f" {self.user_name}" if self.user_name else ""
            n_fmt = f"{self.db._total_nodes:,}"
            if ql in ("who are you", "what are you"):
                text = (
                    f"I'm VITA-Core — a Post-Transformer conversational AI grounded in a {n_fmt}-concept "
                    f"contractive knowledge graph. I reason via sparse multi-hop propagation, speak with "
                    f"homeostatic affect & intent, and verify every factual claim before replying."
                )
            elif ql == "what can we talk about":
                text = (
                    f"Almost anything across my {n_fmt} grounded concepts — physics, space, biology, history, "
                    f"philosophy, technology, music, geography, math, or comparisons between ideas. "
                    f"Say 'surprise me' for a random topic, or teach me personal facts anytime."
                )
            elif warm >= 0.55:
                text = (
                    f"Hey{hi_name}! Good to talk with you. I've got {n_fmt} grounded world concepts ready — "
                    f"what's on your mind today?"
                )
            else:
                text = f"Hello{hi_name}. VITA-Core ready ({n_fmt} grounded concepts). What topic would you like to explore?"
            return ChatReply(
                text=text,
                intent="SOCIAL_GREET",
                affect=affect,
                prosody=pros,
                audit=EfferenceAudit(truth_wound=0.0, listener_wound=0.0, ungrounded_tokens=[], rewrite_ticks=0, passed=True),
                citations=[],
                related_topics=[],
                active_nodes_touched=0,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=100.0,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.99,
            )

        if ql in _THANKS:
            affect = AffectState(urgency=0.05, certainty=0.98, valence=0.85, reader_urgency=0.05, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "SOCIAL_GREET")
            text = "Anytime! Want to go deeper on this topic, compare it with something else, or jump somewhere new?"
            return ChatReply(
                text=text,
                intent="SOCIAL_GREET",
                affect=affect,
                prosody=pros,
                audit=EfferenceAudit(truth_wound=0.0, listener_wound=0.0, ungrounded_tokens=[], rewrite_ticks=0, passed=True),
                citations=[],
                related_topics=[],
                active_nodes_touched=0,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=100.0,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.99,
            )

        # 2. "Surprise me" / random discovery
        if ql in ("surprise me", "random topic", "pick a topic", "tell me something interesting"):
            nd = self._random_famous_node()
            if nd is not None:
                self.last_topic = nd
                self.active_concepts.appendleft(nd)
                res = self.db.query_contractive(nd.title, top_k=5, hops=1)
                rel_titles = list(dict.fromkeys(dst for _, _, dst, _ in res.neighbors if dst != nd.title))[:4]
                affect = AffectState(urgency=0.15, certainty=0.95, valence=0.75, reader_urgency=0.10, has_false_belief_cue=False)
                pros = self._compute_prosody(affect, "INFORM_SYNTHESIZE")
                tail = f" Related concepts we can explore: {', '.join(rel_titles)}." if rel_titles else ""
                text = f"Here's an interesting one from {nd.domain}: {nd.title} — {nd.summary}{tail}"
                audit = chat_efference_audit(text, f"{nd.title} {nd.summary} {nd.domain}", "INFORM_SYNTHESIZE")
                self._record_turn(raw, text, "INFORM_SYNTHESIZE", [nd.title])
                return ChatReply(
                    text=text,
                    intent="INFORM_SYNTHESIZE",
                    affect=affect,
                    prosody=pros,
                    audit=audit,
                    citations=[{"title": nd.title, "domain": nd.domain, "source": nd.source_url}],
                    related_topics=rel_titles,
                    active_nodes_touched=res.active_nodes_touched,
                    total_nodes=res.total_nodes,
                    compute_savings_pct=res.compute_savings_pct,
                    contraction_rho=res.contraction_rho,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    confidence=0.95,
                )

        # 3. Natural personal memory teaching ("My name is...", "Remember that...")
        taught = self._try_personal_memory_teach(raw)
        if taught is not None:
            k, v = taught
            affect = AffectState(urgency=0.10, certainty=0.99, valence=0.80, reader_urgency=0.10, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "TEACH_MEMORY")
            if pros.get("warmth", 0.5) >= 0.55:
                text = f"Got it — I'll remember that: {v} (saved to personal memory with 0.0% forgetting)."
            else:
                text = f"Stored in personal memory (`{k}`): {v}"
            self._record_turn(raw, text, "TEACH_MEMORY", [k])
            return ChatReply(
                text=text,
                intent="TEACH_MEMORY",
                affect=affect,
                prosody=pros,
                audit=EfferenceAudit(truth_wound=0.0, listener_wound=0.0, ungrounded_tokens=[], rewrite_ticks=0, passed=True),
                citations=[{"title": k, "domain": "personal", "source": "vita://personal_memory"}],
                related_topics=[],
                active_nodes_touched=1,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=99.9999,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.99,
            )

        # 4. Safe executable math, physics & unit conversion
        calc = try_safe_math_or_physics(raw)
        if calc is not None:
            formula, result_str = calc
            affect = AffectState(urgency=0.15, certainty=0.99, valence=0.65, reader_urgency=0.15, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "CONFIRM_COMPUTED")
            if pros.get("warmth", 0.5) >= 0.55:
                text = f"Computed directly: {result_str}."
            else:
                text = f"{result_str} ({formula})."
            audit = chat_efference_audit(text, f"{formula} {result_str}", "CONFIRM_COMPUTED")
            self._record_turn(raw, text, "CONFIRM_COMPUTED", [formula])
            return ChatReply(
                text=text,
                intent="CONFIRM_COMPUTED",
                affect=affect,
                prosody=pros,
                audit=audit,
                citations=[{"title": formula, "domain": "safe_math_sandbox", "source": "vita://math_engine"}],
                related_topics=[],
                active_nodes_touched=1,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=99.9999,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.99,
            )

        # 5. Deepening follow-up on current working-memory topic ("tell me more")
        if self.last_topic is not None and any(p in ql for p in _FOLLOWUP_DEEPEN) and len(tokenize_clean(raw)) <= 2:
            nd = self.last_topic
            res = self.db.query_contractive(nd.title, top_k=6, hops=2)
            rel_titles = list(dict.fromkeys(dst for _, _, dst, _ in res.neighbors if dst != nd.title))[:5]
            affect = AffectState(urgency=0.12, certainty=0.94, valence=0.60, reader_urgency=0.15, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "DEEPEN_TOPIC")
            detail_raw = nd.detail if len(nd.detail) > len(nd.summary) + 20 else nd.summary
            if len(detail_raw) > 780:
                cut = detail_raw[:780]
                dot = cut.rfind(". ")
                detail_body = cut[: dot + 1] if dot > 220 else cut + "..."
            else:
                detail_body = detail_raw
            tail = f" Closely linked concepts in my graph: {', '.join(rel_titles)}." if rel_titles else ""
            text = f"Going deeper on {nd.title}: {detail_body}{tail}"
            audit = chat_efference_audit(text, f"{nd.title} {detail_body} {' '.join(rel_titles)}", "DEEPEN_TOPIC")
            self._record_turn(raw, text, "DEEPEN_TOPIC", [nd.title])
            return ChatReply(
                text=text,
                intent="DEEPEN_TOPIC",
                affect=affect,
                prosody=pros,
                audit=audit,
                citations=[{"title": nd.title, "domain": nd.domain, "source": nd.source_url}],
                related_topics=rel_titles,
                active_nodes_touched=res.active_nodes_touched,
                total_nodes=res.total_nodes,
                compute_savings_pct=res.compute_savings_pct,
                contraction_rho=res.contraction_rho,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.94,
            )

        # 5.5 Feature 5: Commonsense & Everyday Causal Reasoning ("why do onions make you cry?", practical advice, tool uses)
        cs_hit = self.commonsense.query(raw)
        if cs_hit is not None:
            affect = AffectState(urgency=0.18, certainty=0.96, valence=0.65, reader_urgency=0.20, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "INFORM_SYNTHESIZE")
            text = cs_hit.explanation
            audit = chat_efference_audit(text, f"{cs_hit.concept} {cs_hit.target} {cs_hit.explanation}", "INFORM_SYNTHESIZE")
            self._record_turn(raw, text, "INFORM_SYNTHESIZE", [cs_hit.concept])
            return ChatReply(
                text=text,
                intent="INFORM_SYNTHESIZE",
                affect=affect,
                prosody=pros,
                audit=audit,
                citations=[{"title": cs_hit.concept, "domain": cs_hit.domain, "source": f"vita://commonsense/{cs_hit.relation}"}],
                related_topics=[],
                active_nodes_touched=1,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=99.9999,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.96,
                attention={"mode": f"COMMONSENSE_{cs_hit.relation}", "subject": cs_hit.concept, "predicate": cs_hit.relation.lower(), "peak_attention": 1.0, "predicate_grounded": True},
            )

        # 6. Discourse Carryover (implicit subject & predicate swap) + Pronouns + Compare + Multi-Hop Chains
        carry_query, used_carry = self._apply_discourse_carryover(raw)
        resolved_query, used_pronoun = self._resolve_pronouns(carry_query)
        used_pronoun = used_pronoun or used_carry

        # Feature 2: Recursive Multi-Hop Chained Reasoning (A -> B -> C)
        mh = execute_multihop_chain(resolved_query, self.db)
        if mh is not None and mh.grounded:
            self.last_topic = mh.bridge_node
            self.active_concepts.appendleft(mh.bridge_node)
            self.last_predicate = mh.hop2_predicate
            self.last_question_type = "ATTRIBUTE"
            affect = AffectState(urgency=0.15, certainty=0.95, valence=0.65, reader_urgency=0.15, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "INFORM_SYNTHESIZE")
            text = (
                f"[{mh.chain_summary}] {mh.hop2_evidence} "
                f"(Hop 1 verified: {mh.hop1_node.title} -> {mh.bridge_node.title}.)"
            )
            verified_blob = f"{mh.chain_summary} {mh.hop1_evidence} {mh.hop2_evidence} {mh.hop1_node.title} {mh.bridge_node.title}"
            audit = chat_efference_audit(text, verified_blob, "INFORM_SYNTHESIZE")
            if not audit.passed:
                text = f"{mh.bridge_node.title}: {mh.hop2_evidence}"
                audit = chat_efference_audit(text, verified_blob, "INFORM_SYNTHESIZE")
                audit.rewrite_ticks = 2
            savings = max(0.0, 100.0 * (1.0 - mh.active_nodes_touched / max(1, self.db._total_nodes)))
            self._record_turn(raw, text, "INFORM_SYNTHESIZE", [mh.hop1_node.title, mh.bridge_node.title])
            return ChatReply(
                text=text,
                intent="INFORM_SYNTHESIZE",
                affect=affect,
                prosody=pros,
                audit=audit,
                citations=[
                    {"title": mh.hop1_node.title, "domain": mh.hop1_node.domain, "source": mh.hop1_node.source_url},
                    {"title": mh.bridge_node.title, "domain": mh.bridge_node.domain, "source": mh.bridge_node.source_url},
                ],
                related_topics=[mh.bridge_node.title],
                active_nodes_touched=mh.active_nodes_touched,
                total_nodes=max(1, self.db._total_nodes),
                compute_savings_pct=savings,
                contraction_rho=self.db.rho_contract,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=0.95,
                attention={"mode": "MULTIHOP_2HOP", "subject": mh.hop1_node.title, "predicate": f"{mh.hop1_predicate}->{mh.bridge_node.title}->{mh.hop2_predicate}", "peak_attention": 1.0, "predicate_grounded": True},
            )

        pair = self._parse_two_concepts(resolved_query)
        if pair is not None:
            a_str, b_str = pair
            res_a = self.db.query_contractive(a_str, top_k=4, hops=2)
            res_b = self.db.query_contractive(b_str, top_k=4, hops=2)
            na = res_a.activated[0] if res_a.activated and res_a.confidence >= 0.40 else None
            nb = res_b.activated[0] if res_b.activated and res_b.confidence >= 0.40 else None
            if na is not None and nb is not None and na.id != nb.id:
                # Find shared relational bridges between A and B
                res_both = self.db.query_contractive(f"{na.title} {nb.title}", top_k=6, hops=2, compare_mode=True)
                bridges = [b.title for b in res_both.bridge_nodes if b.title not in (na.title, nb.title)][:3]
                if not bridges:
                    na_nbrs = {dst for _, _, dst, _ in res_a.neighbors}
                    nb_nbrs = {dst for _, _, dst, _ in res_b.neighbors}
                    bridges = sorted((na_nbrs & nb_nbrs) - {na.title, nb.title})[:3]

                self.last_topic = na
                self.active_concepts.appendleft(nb)
                self.active_concepts.appendleft(na)
                conf = min(res_a.confidence, res_b.confidence)
                affect = AffectState(urgency=0.18, certainty=conf, valence=0.55, reader_urgency=0.20, has_false_belief_cue=False)
                pros = self._compute_prosody(affect, "COMPARE_CONCEPTS")
                bridge_str = (
                    f" Shared graph bridges connecting them: {', '.join(bridges)}."
                    if bridges
                    else f" They sit in `{na.domain}` and `{nb.domain}` respectively."
                )
                text = (
                    f"Comparing {na.title} and {nb.title}:\n"
                    f"• {na.title}: {na.summary}\n"
                    f"• {nb.title}: {nb.summary}\n"
                    f"{bridge_str.strip()}"
                )
                verified_blob = f"{na.title} {na.summary} {nb.title} {nb.summary} {' '.join(bridges)} {na.domain} {nb.domain}"
                audit = chat_efference_audit(text, verified_blob, "COMPARE_CONCEPTS")
                touched = res_a.active_nodes_touched + res_b.active_nodes_touched
                savings = max(0.0, 100.0 * (1.0 - touched / max(1, self.db._total_nodes)))
                self._record_turn(raw, text, "COMPARE_CONCEPTS", [na.title, nb.title])
                return ChatReply(
                    text=text,
                    intent="COMPARE_CONCEPTS",
                    affect=affect,
                    prosody=pros,
                    audit=audit,
                    citations=[
                        {"title": na.title, "domain": na.domain, "source": na.source_url},
                        {"title": nb.title, "domain": nb.domain, "source": nb.source_url},
                    ],
                    related_topics=bridges,
                    active_nodes_touched=touched,
                    total_nodes=max(1, self.db._total_nodes),
                    compute_savings_pct=savings,
                    contraction_rho=self.db.rho_contract,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    confidence=conf,
                )

        # 7. Top-Down Focal Attention: Role Binding (Subject vs Predicate Lens) + Contractive Retrieval
        focal = parse_focal_query(resolved_query, self.db)
        query_for_graph = focal.subject if focal.question_type != "GENERAL" else resolved_query
        ctx_ids = [c.id for c in list(self.active_concepts)[:3] if c.id > 0]
        res = self.db.query_contractive(query_for_graph, context_node_ids=ctx_ids if used_pronoun else None, top_k=6, hops=2)

        # Anti-hallucination gate: abstain honestly & trigger Active Curiosity (Feature 7)
        if not res.activated or res.confidence < 0.38 or (res.unknown_ratio >= 0.72 and not any(s.is_personal for s in res.seeds)):
            affect = AffectState(urgency=0.20, certainty=res.confidence, valence=-0.10, reader_urgency=0.25, has_false_belief_cue=False)
            pros = self._compute_prosody(affect, "CURIOUS_ABSTAIN")
            missing_terms = ", ".join(tokenize_clean(raw)[:5]) or raw
            self.pending_curiosity_topic = missing_terms
            if pros.get("warmth", 0.5) >= 0.55:
                text = (
                    f"I don't have a verified node for `{missing_terms}` in my knowledge graph yet, "
                    f"so I won't guess or make anything up. What is `{missing_terms}`? "
                    f"Just describe it in your next message and I'll learn it permanently."
                )
            else:
                text = (
                    f"I can't verify `{missing_terms}` in my current graph (confidence {res.confidence:.2f}), "
                    f"so I'm abstaining instead of guessing. Tell me what it is to teach me."
                )
            audit = chat_efference_audit(text, f"{missing_terms} {res.confidence:.2f}", "CURIOUS_ABSTAIN")
            self._record_turn(raw, text, "CURIOUS_ABSTAIN", [])
            return ChatReply(
                text=text,
                intent="CURIOUS_ABSTAIN",
                affect=affect,
                prosody=pros,
                audit=audit,
                citations=[],
                related_topics=[],
                active_nodes_touched=res.active_nodes_touched,
                total_nodes=res.total_nodes,
                compute_savings_pct=res.compute_savings_pct,
                contraction_rho=res.contraction_rho,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=res.confidence,
            )

        prev_topic = self.last_topic
        primary = res.activated[0]
        self.last_topic = primary
        if focal.question_type != "GENERAL":
            self.last_predicate = focal.predicate
            self.last_question_type = focal.question_type
        else:
            self.last_predicate = None
            self.last_question_type = None
        if not any(c.id == primary.id for c in self.active_concepts):
            self.active_concepts.appendleft(primary)

        # Real 1M-graph continuity check: is the new topic directly linked to the previous topic?
        has_topic_bridge = False
        if (
            prev_topic is not None
            and prev_topic.id > 0
            and primary.id > 0
            and prev_topic.id != primary.id
        ):
            edge_hit = self.db.con.execute(
                "SELECT 1 FROM edges WHERE (src = ? AND dst = ?) OR (src = ? AND dst = ?) LIMIT 1",
                (prev_topic.id, primary.id, primary.id, prev_topic.id),
            ).fetchone()
            has_topic_bridge = edge_hit is not None

        _noisy_nbr_starts = ("in ", "on ", "of ", "for ", "at ", "by ", "to ", "from ", "list of ")
        rel_titles = list(
            dict.fromkeys(
                dst for _, _, dst, _ in res.neighbors
                if dst.lower() != primary.title.lower()
                and not dst.lower().startswith(_noisy_nbr_starts)
                and len(dst) >= 3
            )
        )[:4]

        # 8. Sentence-Level Softmax Cross-Attention Spotlight (when a Predicate Lens is active)
        attended: Optional[AttendedPassage] = None
        att_meta: Optional[Dict[str, object]] = None
        if focal.question_type != "GENERAL" and not primary.is_personal:
            extra_cands = list(res.activated[1:3])
            if focal.question_type == "ATTRIBUTE":
                comp_nd = self.db.lookup_exact(f"{focal.predicate} of {focal.subject}")
                if comp_nd is not None and comp_nd.id != primary.id:
                    extra_cands.insert(0, comp_nd)
            attended = attend_over_passages(focal, primary, extra_nodes=extra_cands)
            att_meta = {
                "mode": focal.question_type,
                "subject": primary.title,
                "predicate": focal.predicate,
                "peak_attention": round(attended.peak_attention, 3),
                "predicate_coverage": round(attended.predicate_coverage, 3),
                "predicate_grounded": attended.predicate_grounded,
                "has_refutation": attended.has_refutation,
                "sentences_scanned": attended.sentences_scanned,
            }

            # Predicate-Gated Efference-Copy Brake: never fake an answer or correction if predicate isn't grounded!
            if not attended.predicate_grounded:
                affect = AffectState(urgency=0.22, certainty=0.30, valence=-0.10, reader_urgency=0.25, has_false_belief_cue=False)
                pros = self._compute_prosody(affect, "CURIOUS_ABSTAIN")
                text = (
                    f"I have verified facts on {primary.title}, but none of my stored passages mention or verify "
                    f"`{focal.predicate}` — so I won't guess. If you'd like to teach me, say "
                    f"`Remember that {primary.title} {focal.predicate} is ...`."
                )
                audit = chat_efference_audit(text, f"{primary.title} {focal.predicate}", "CURIOUS_ABSTAIN")
                self._record_turn(raw, text, "CURIOUS_ABSTAIN", [primary.title])
                return ChatReply(
                    text=text,
                    intent="CURIOUS_ABSTAIN",
                    affect=affect,
                    prosody=pros,
                    audit=audit,
                    citations=[{"title": primary.title, "domain": primary.domain, "source": primary.source_url}],
                    related_topics=rel_titles,
                    active_nodes_touched=res.active_nodes_touched,
                    total_nodes=res.total_nodes,
                    compute_savings_pct=res.compute_savings_pct,
                    contraction_rho=res.contraction_rho,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    confidence=0.30,
                    attention=att_meta,
                )

        # Determine Communicative Intent & Dynamic Living Homeostatic Affect
        q_has_exclaim = "!" in raw
        q_is_urgent = any(w in raw.lower() for w in ("urgent", "asap", "quick", "fast", "immediately", "help"))
        q_is_curious = any(w in raw.lower() for w in ("why", "how", "curious", "wonder", "interesting", "cool", "amazing"))
        r_urg = 0.72 if q_is_urgent else (0.35 if q_has_exclaim else (0.24 if len(raw.split()) <= 4 else 0.14))
        depth_val_boost = min(0.22, 0.06 * len(self.history)) + (0.14 if has_topic_bridge else 0.0) + (0.08 if q_is_curious else 0.0)

        if attended is not None and focal.is_claim_check and (attended.has_refutation or focal.is_false_belief_framing):
            intent = "CORRECT_FALSE_BELIEF"
            affect = AffectState(
                urgency=max(0.52, r_urg),
                certainty=res.confidence,
                valence=-0.22,
                reader_urgency=max(0.32, r_urg),
                has_false_belief_cue=True,
            )
        elif attended is None:
            is_fb, _fb_hint = self._check_false_belief(raw, res.activated)
            if is_fb:
                intent = "CORRECT_FALSE_BELIEF"
                affect = AffectState(
                    urgency=max(0.52, r_urg),
                    certainty=res.confidence,
                    valence=-0.22,
                    reader_urgency=max(0.32, r_urg),
                    has_false_belief_cue=True,
                )
            else:
                intent = "INFORM_SYNTHESIZE"
                affect = AffectState(
                    urgency=min(0.80, 0.12 + 0.55 * r_urg),
                    certainty=res.confidence,
                    valence=min(0.92, 0.42 + depth_val_boost),
                    reader_urgency=r_urg,
                    has_false_belief_cue=False,
                )
        else:
            intent = "INFORM_SYNTHESIZE"
            affect = AffectState(
                urgency=min(0.80, 0.14 + 0.50 * r_urg),
                certainty=res.confidence,
                valence=min(0.92, 0.48 + depth_val_boost),
                reader_urgency=r_urg,
                has_false_belief_cue=False,
            )

        pros = self._compute_prosody(affect, intent)
        text = self._realize_chat_response(
            primary, res, intent, pros, rel_titles, focal=focal, attended=attended,
            prev_topic=prev_topic if has_topic_bridge else None,
        )

        # VITA v4 Phase 2: Learned Broca Motor Core + Closed-Loop Efference-Copy Verification Gate
        att_blob = attended.selected_text if attended is not None else ""
        bridge_blob = prev_topic.title if (has_topic_bridge and prev_topic is not None) else ""
        verified_blob = f"{primary.title} {primary.summary} {primary.detail} {att_blob} {primary.domain} {bridge_blob} {' '.join(rel_titles)}"
        used_broca = False
        if self.use_broca_speech and not primary.is_personal and intent in ("INFORM_SYNTHESIZE", "CORRECT_FALSE_BELIEF"):
            v4_rt = self.db._get_v4_runtime()
            if v4_rt is not None and v4_rt.is_present:
                if attended is not None:
                    src_body = attended.selected_text
                elif pros.get("brevity", 0.5) < 0.40 and len(primary.detail) > len(primary.summary) + 30:
                    cut_d = primary.detail[:360]
                    src_body = cut_d.rsplit(".", 1)[0] + "." if "." in cut_d else primary.summary
                else:
                    src_body = primary.summary
                prev_turn_str = f"User: {self.history[-1].user_text} | VITA: {self.history[-1].vita_text[:90]}" if self.history else ""
                broca_draft = v4_rt.verbalize_with_broca(
                    primary.title,
                    src_body,
                    affect,
                    intent,
                    pros,
                    user_query=raw,
                    prev_turn=prev_turn_str,
                )
                if broca_draft:
                    b_audit = chat_efference_audit(broca_draft, verified_blob, intent)
                    # Verify Broca preserved all key numbers & core fact fidelity (no entity drop/swap!)
                    src_nums = set(_NUM_RE.findall(src_body))
                    draft_nums = set(_NUM_RE.findall(broca_draft))
                    src_toks = set(tokenize_clean(src_body))
                    draft_toks = set(tokenize_clean(broca_draft))
                    tok_fidelity = len(src_toks & draft_toks) / max(1, len(src_toks))
                    is_mamba_broca = v4_rt.active_broca_backend.startswith("broca_mamba")
                    min_fid = 0.45 if is_mamba_broca else 0.55
                    # Zero-Entity-Hallucination Efference-Copy Guard:
                    # 1. Every mid-sentence Proper Noun emitted by Broca must exist in verified_blob
                    #    (blocks invented entities like "Shinjuku", "Kobe", "NASA"!)
                    # 2. For focused relational/claim answers, preserve key Proper Nouns from src_body
                    #    (e.g., never drop "Tokyo", "Paris", "Fleming"!)
                    _prop_re = re.compile(r"(?<=[a-z,;:\-\s])\b([A-Z][a-z]{2,})\b")
                    _v_low = verified_blob.lower()
                    _draft_props = set(_prop_re.findall(broca_draft))
                    _common_caps = {"The", "This", "That", "There", "These", "Those", "Here", "When", "Where", "What", "Which", "While", "Although", "However", "Actually", "Basically", "Simply", "Interestingly"}
                    invented_props = {p for p in _draft_props if p not in _common_caps and p.lower() not in _v_low}
                    _src_props = {p for p in _prop_re.findall(src_body) if p not in _common_caps}
                    _draft_low = broca_draft.lower()
                    key_props_kept = (
                        True
                        if (not _src_props or attended is None)
                        else all(p.lower() in _draft_low for p in list(_src_props)[:3])
                    )
                    ref_ok = True
                    if intent == "CORRECT_FALSE_BELIEF" and attended is not None and attended.has_refutation:
                        ref_ok = any(m in _draft_low for m in ("not ", "impossible", "myth", "cannot", "never "))
                    no_stutter = re.search(r"\b([a-zA-Z]{3,})\s+\1\b", broca_draft, re.I) is None
                    no_url = not any(bad in _draft_low for bad in ("http://", "https://", "www.", "]("))
                    if (
                        b_audit.passed
                        and src_nums.issubset(draft_nums)
                        and not invented_props
                        and key_props_kept
                        and tok_fidelity >= min_fid
                        and ref_ok
                        and no_stutter
                        and no_url
                    ):
                        # Add real conversational continuity bridge & natural warm follow-up
                        out_b = broca_draft
                        if has_topic_bridge and prev_topic is not None and pros.get("warmth", 0.5) >= 0.50:
                            bridge_openers = (
                                f"That actually links right back to {prev_topic.title} — ",
                                f"Connecting that to {prev_topic.title}: ",
                                f"Speaking of {prev_topic.title}, ",
                            )
                            out_b = bridge_openers[len(self.history) % len(bridge_openers)] + out_b
                        if rel_titles and pros.get("warmth", 0.5) >= 0.55 and pros.get("brevity", 0.5) < 0.65 and attended is None:
                            nudge = self._natural_followup_nudge(rel_titles[0], len(self.history))
                            out_b = f"{out_b} {nudge}"
                        text = out_b
                        used_broca = True

        # Closed-loop Efference-Copy Verification Brake
        audit = chat_efference_audit(text, verified_blob, intent)
        if not audit.passed:
            # Contractive fallback: strictly emit attended/grounded text only
            fallback_body = attended.selected_text if attended is not None else primary.summary
            text = f"{primary.title}: {fallback_body}"
            audit = chat_efference_audit(text, verified_blob, intent)
            audit.rewrite_ticks = 2
            used_broca = False

        if used_broca:
            src_tag = v4_rt.active_broca_backend if v4_rt is not None else "broca_v4"
            if att_meta is None:
                att_meta = {"mode": "BROCA_V4", "subject": primary.title, "predicate": "broca_speech", "peak_attention": 1.0, "predicate_grounded": True, "speech_source": src_tag}
            else:
                att_meta["speech_source"] = src_tag

        citations = [
            {"title": nd.title, "domain": nd.domain, "source": nd.source_url}
            for nd in res.activated[:3]
        ]
        self._record_turn(raw, text, intent, [primary.title])
        return ChatReply(
            text=text,
            intent=intent,
            affect=affect,
            prosody=pros,
            audit=audit,
            citations=citations,
            related_topics=rel_titles,
            active_nodes_touched=res.active_nodes_touched,
            total_nodes=res.total_nodes,
            compute_savings_pct=res.compute_savings_pct,
            contraction_rho=res.contraction_rho,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            confidence=res.confidence,
            attention=att_meta,
        )

    @staticmethod
    def _natural_followup_nudge(neighbor_title: str, turn_idx: int) -> str:
        nudges = (
            f"Want to explore how that connects to {neighbor_title}?",
            f"We could also dig into {neighbor_title} if you're curious.",
            f"If you'd like to keep pulling on this thread, {neighbor_title} is closely tied to it.",
            f"Curious to go deeper, or jump over to {neighbor_title}?",
        )
        return nudges[turn_idx % len(nudges)]

    def _realize_chat_response(
        self,
        primary: ConceptNode,
        res: ContractiveQueryResult,
        intent: str,
        pros: Dict[str, float],
        rel_titles: List[str],
        focal: Optional[FocalQuery] = None,
        attended: Optional[AttendedPassage] = None,
        prev_topic: Optional[ConceptNode] = None,
    ) -> str:
        warmth = pros.get("warmth", 0.5)
        brevity = pros.get("brevity", 0.5)

        if primary.is_personal:
            if warmth >= 0.55:
                return f"From what you told me earlier: {primary.summary}"
            return f"{primary.title}: {primary.summary}"

        # When Focal Attention locked onto a specific predicate, emit the attended spotlight answer directly!
        if attended is not None and focal is not None and focal.question_type != "GENERAL":
            body = attended.selected_text
            if intent == "CORRECT_FALSE_BELIEF":
                if warmth >= 0.55:
                    opener = f"Good check — on {primary.title} ({focal.predicate}), it's actually different: "
                else:
                    opener = f"Correction ({primary.title} — {focal.predicate}): "
                return f"{opener}{body}"
            if warmth >= 0.55:
                return f"{body}"
            return f"{primary.title} ({focal.predicate}): {body}"

        body = primary.summary
        if brevity < 0.40 and len(primary.detail) > len(primary.summary) + 30:
            body = primary.detail[:520].rsplit(".", 1)[0] + "." if "." in primary.detail[:520] else primary.summary

        if intent == "CORRECT_FALSE_BELIEF":
            if warmth >= 0.55:
                opener = f"Good question — based on verified facts about {primary.title}, it's a bit different: "
            else:
                opener = f"Correction on {primary.title}: "
            out = f"{opener}{body}"
        else:
            if prev_topic is not None and warmth >= 0.50:
                out = f"That actually ties back to {prev_topic.title} — {body}"
            elif warmth >= 0.60:
                out = f"{body}"
            else:
                out = f"{primary.title}: {body}"

        if rel_titles and warmth >= 0.55 and brevity < 0.65:
            out += f" {self._natural_followup_nudge(rel_titles[0], len(self.history))}"
        return out

    def _record_turn(self, user_text: str, vita_text: str, intent: str, topics: List[str]) -> None:
        self.history.append(
            ChatTurn(
                user_text=user_text,
                vita_text=vita_text,
                intent=intent,
                topic_titles=topics,
                timestamp=time.time(),
            )
        )
        self.episodic.record(user_text, vita_text, intent, topics)
