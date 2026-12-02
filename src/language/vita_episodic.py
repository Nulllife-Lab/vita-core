"""VITA Episodic Memory & Online StyleProsodyDNA Adaptation (Feature 6).

Provides two biological continuity mechanisms directly inside .vita_db:
  1. Cross-Session Persistent Episodic Memory (`episodes` table):
       Stores conversation turns & active topics across sessions so VITA can recall
       past discussions ("What were we talking about earlier?", "Did we discuss black holes?").
  2. Online NNLS `StyleProsodyDNA` Preference Adaptation (`user_profile` table):
       Observes subtle conversational prosody cues (terse/bullet prompts vs warm/exploratory
       vs urgent cues), infers optimal convex mixture weights over frozen StyleProsodyDNA
       cores with 0.0% forgetting, and persists the learned style profile across restarts.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.language.biological_text_engine import (
    AffectState,
    StyleProsodyDNA,
    _affect_intent_features,
    infer_style_weights_from_prosody_examples,
)
from src.language.vita_db import tokenize_clean

EPISODIC_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    user_text TEXT NOT NULL,
    vita_text TEXT NOT NULL,
    intent TEXT NOT NULL,
    topics TEXT NOT NULL,
    timestamp REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(timestamp DESC);

CREATE TABLE IF NOT EXISTS user_profile (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


@dataclass
class EpisodeRecord:
    id: int
    session_id: str
    user_text: str
    vita_text: str
    intent: str
    topics: List[str]
    timestamp: float


def infer_turn_prosody_observation(user_text: str) -> Optional[Tuple[AffectState, str, np.ndarray]]:
    """Estimate a soft 6-D prosody preference observation from user phrasing cues.

    Prosody dims: [brevity, directness, warmth, hedge_sensitivity, structure_density, citation_verbosity]
    """
    raw = user_text.strip()
    ql = raw.lower()
    words = raw.split()
    if len(words) == 0:
        return None

    # Default neutral observation (skip updating on totally neutral 1-word pings)
    aff = AffectState(urgency=0.20, certainty=0.85, valence=0.40, reader_urgency=0.20, has_false_belief_cue=False)

    # Strong terse / concise / bullet cues (matches concise_engineer: high brevity + high citations, calm urgency)
    if any(k in ql for k in ("tldr", "tl;dr", "brief", "short", "concise", "bullet", "just tell me", "quick")) or (
        len(words) <= 4 and not any(g in ql for g in ("hi", "hello", "hey", "thanks", "thank"))
    ):
        target = np.array([0.84, 0.78, 0.30, 0.14, 0.38, 0.66], dtype=np.float32)
        return aff, "INFORM_SYNTHESIZE", target

    # Urgent / high-stakes cues (matches urgent_ops: blunt, ultra-low warmth, low citations)
    if any(k in ql for k in ("urgent", "asap", "emergency", "immediately", "critical", "help!")) or "!!" in raw:
        aff_u = AffectState(urgency=0.85, certainty=0.80, valence=-0.30, reader_urgency=0.90, has_false_belief_cue=False)
        target = np.array([0.92, 0.96, 0.08, 0.12, 0.22, 0.30], dtype=np.float32)
        return aff_u, "WARN_AND_PROTECT", target

    # Warm / exploratory / mentoring cues (matches warm_mentor)
    if any(k in ql for k in ("please", "curious", "explain", "tell me more", "interesting", "wonder", "thanks", "thank you", "hey", "awesome")):
        target = np.array([0.30, 0.42, 0.84, 0.16, 0.78, 0.72], dtype=np.float32)
        return aff, "INFORM_SYNTHESIZE", target

    return None


class VitaEpisodicMemory:
    """Cross-session episodic dialogue store + online StyleProsodyDNA preference learner."""

    def __init__(self, con: sqlite3.Connection, readonly: bool = False):
        self.con = con
        self.readonly = readonly
        self.session_id = uuid.uuid4().hex[:10]
        self._prosody_obs: List[Tuple[AffectState, str, np.ndarray]] = []
        if not readonly:
            self.con.executescript(EPISODIC_SCHEMA_SQL)
            self.con.commit()

    def record(self, user_text: str, vita_text: str, intent: str, topics: Sequence[str]) -> None:
        if self.readonly:
            return
        self.con.execute(
            "INSERT INTO episodes(session_id, user_text, vita_text, intent, topics, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (self.session_id, user_text[:500], vita_text[:700], intent, ",".join(topics), time.time()),
        )
        self.con.commit()

    def recent_episodes(self, limit: int = 8) -> List[EpisodeRecord]:
        try:
            rows = self.con.execute(
                "SELECT id, session_id, user_text, vita_text, intent, topics, timestamp "
                "FROM episodes ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        out: List[EpisodeRecord] = []
        for r in rows:
            tops = [t for t in str(r[5]).split(",") if t]
            out.append(EpisodeRecord(int(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]), tops, float(r[6])))
        return out

    def search_episodes(self, query_topic: str, limit: int = 5) -> List[EpisodeRecord]:
        toks = tokenize_clean(query_topic)
        if not toks:
            return []
        try:
            rows = self.con.execute(
                "SELECT id, session_id, user_text, vita_text, intent, topics, timestamp "
                "FROM episodes ORDER BY id DESC LIMIT 200"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        tok_set = set(toks)
        hits: List[EpisodeRecord] = []
        for r in rows:
            blob = f"{r[2]} {r[5]}".lower()
            if any(t in blob for t in tok_set):
                tops = [t for t in str(r[5]).split(",") if t]
                hits.append(EpisodeRecord(int(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]), tops, float(r[6])))
                if len(hits) >= limit:
                    break
        return hits

    def load_profile_str(self, key: str) -> Optional[str]:
        try:
            row = self.con.execute("SELECT value FROM user_profile WHERE key = ?", (key,)).fetchone()
            return str(row[0]) if row is not None else None
        except sqlite3.OperationalError:
            return None

    def save_profile_str(self, key: str, value: str) -> None:
        if self.readonly:
            return
        self.con.execute(
            "INSERT OR REPLACE INTO user_profile(key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, time.time()),
        )
        self.con.commit()

    def load_style_weights(self) -> Optional[Dict[str, float]]:
        raw = self.load_profile_str("learned_style_weights")
        if not raw:
            return None
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and data:
                return {str(k): float(v) for k, v in data.items()}
        except Exception:
            pass
        return None

    def observe_and_adapt_style(
        self,
        user_text: str,
        style_library: Dict[str, StyleProsodyDNA],
        current_weights: Dict[str, float],
        min_obs: int = 3,
    ) -> Optional[Dict[str, float]]:
        """Collect prosody cue and adapt StyleProsodyDNA mixture via NNLS (0.0% forgetting)."""
        obs = infer_turn_prosody_observation(user_text)
        if obs is None:
            return None
        self._prosody_obs.append(obs)
        if len(self._prosody_obs) > 12:
            self._prosody_obs = self._prosody_obs[-12:]
        if len(self._prosody_obs) < min_obs:
            return None

        feats = np.stack([_affect_intent_features(a, it) for a, it, _ in self._prosody_obs], axis=0)
        targets = np.stack([t for _, _, t in self._prosody_obs], axis=0)
        inferred = infer_style_weights_from_prosody_examples(style_library, feats, targets)
        # Exponential moving blend (smooth, stable online adaptation)
        blended: Dict[str, float] = {}
        for k in style_library:
            blended[k] = 0.45 * float(current_weights.get(k, 0.0)) + 0.55 * float(inferred.get(k, 0.0))
        tot = sum(blended.values()) or 1.0
        blended = {k: round(v / tot, 4) for k, v in blended.items()}
        self.save_profile_str("learned_style_weights", json.dumps(blended))
        return blended
