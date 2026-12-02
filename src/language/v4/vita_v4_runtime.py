"""VITA v4 Neural Language Runtime: Integrates Trained Wernicke + Broca into VITA-Chat 1M.

Loads the Colab-trained Post-Transformer checkpoints from `data/models/vita_v4/`:
  - `vita_bpe_16k.json`     (16,384-vocab Rust-compatible BPE tokenizer)
  - `wernicke.safetensors`  (7.2M Tier-1 or 23.8M Tier-2 Contractive BiGRU/SSM encoder + polarity head)
  - `broca.safetensors`     (16.4M Tier-1 or 68.9M Tier-2 Contractive FiLM decoder + Fact Copy Gate)

Provides:
  1. `rerank_with_wernicke(query, candidates)` -> batched CPU neural semantic + polarity reranking
     (solves "what part of the body does the thinking" -> Brain, rejecting Eyelid's "without thinking")
  2. `verbalize_with_broca(topic, fact_body, affect, intent, prosody)` -> fluent biological speech
     generation conditioned on (Fact Atoms, Affect, Intent, 6-D Prosody), audited by Efference-Copy.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from src.language.biological_text_engine import PROSODY_DIMS, AffectState
from src.language.v4.vita_broca import BROCA_INTENTS, VitaBrocaMotorCore
from src.language.v4.vita_wernicke import POLARITY_LABELS, VitaWernickeEncoder


@dataclass
class WernickeScore:
    cosine: float
    p_supports: float
    p_contradicts: float
    p_neutral: float
    label: str
    combined: float


class VitaV4NeuralRuntime:
    """Lazy-loading runtime for VITA v4 trained Wernicke (7.2M/23.8M) & Broca (Mamba SSM or GRU)."""

    def __init__(
        self,
        ckpt_dir: Path = Path("data/models/vita_v4"),
        mamba_dir: Path = Path("data/models/vita_mamba_broca"),
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self.mamba_dir = Path(mamba_dir)
        self._loaded: bool = False
        self.available: bool = False
        self.tok = None
        self.wernicke: Optional[VitaWernickeEncoder] = None
        self.broca: Optional[VitaBrocaMotorCore] = None
        self.broca_mamba = None
        self.active_broca_backend: str = "none"
        self.pad_id: int = 0
        self.bos_id: int = 1
        self.eos_id: int = 2
        self._has_mamba_files: bool = (
            (self.mamba_dir / "mamba_broca_config.json").exists()
            and ((self.mamba_dir / "mamba_lora.safetensors").exists() or (self.mamba_dir / "mamba_lora.pt").exists())
        )
        self._has_files: bool = (
            (self.ckpt_dir / "vita_bpe_16k.json").exists()
            and ((self.ckpt_dir / "wernicke.safetensors").exists() or (self.ckpt_dir / "wernicke.pt").exists())
        ) or self._has_mamba_files

    @property
    def is_present(self) -> bool:
        return self._has_files

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return self.available
        self._loaded = True
        if not self._has_files:
            self.available = False
            return False
        try:
            if (self.ckpt_dir / "vita_bpe_16k.json").exists():
                from tokenizers import Tokenizer
                self.tok = Tokenizer.from_file(str(self.ckpt_dir / "vita_bpe_16k.json"))
                self.pad_id = int(self.tok.token_to_id("<pad>") or 0)
                self.bos_id = int(self.tok.token_to_id("<bos>") or 1)
                self.eos_id = int(self.tok.token_to_id("<eos>") or 2)
                if (self.ckpt_dir / "wernicke.safetensors").exists() or (self.ckpt_dir / "wernicke.pt").exists():
                    self.wernicke = VitaWernickeEncoder.load_checkpoint(self.ckpt_dir, map_location="cpu")
                if (self.ckpt_dir / "broca.safetensors").exists() or (self.ckpt_dir / "broca.pt").exists():
                    self.broca = VitaBrocaMotorCore.load_checkpoint(self.ckpt_dir, map_location="cpu")
                    self.active_broca_backend = "broca_gru_v4"

            # Prefer VITA v4.2 Broca-Mamba (130M or 1.4B Post-Transformer Selective SSM + LoRA) when present
            if self._has_mamba_files:
                try:
                    from src.language.v4.vita_mamba_broca import VitaMambaBroca
                    self.broca_mamba = VitaMambaBroca.load_adapter(self.mamba_dir)
                    self.active_broca_backend = f"broca_mamba:{self.broca_mamba.cfg.base_model}"
                except Exception:
                    self.broca_mamba = None

            self.available = (self.wernicke is not None) or (self.broca is not None) or (self.broca_mamba is not None)
        except Exception:
            self.available = False
        return self.available

    def _encode_batch(self, texts: Sequence[str], max_len: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding(pad_id=self.pad_id, pad_token="<pad>")
        encs = self.tok.encode_batch(list(texts))
        ids = torch.tensor([e.ids for e in encs], dtype=torch.long)
        mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long)
        return ids, mask

    @torch.no_grad()
    def score_candidates_wernicke(self, query: str, candidate_texts: Sequence[str]) -> List[WernickeScore]:
        """Score candidate passages against `query` in one batched CPU forward pass (~25-45 ms)."""
        if not candidate_texts or not self.ensure_loaded() or self.wernicke is None:
            return []
        n = len(candidate_texts)
        q_ids, q_m = self._encode_batch([query] * n, max_len=64)
        c_ids, c_m = self._encode_batch(candidate_texts, max_len=128)

        qv = self.wernicke.encode_vec(q_ids, q_m)
        cv = self.wernicke.encode_vec(c_ids, c_m)
        sims = (qv * cv).sum(dim=-1).tolist()

        pol_probs = torch.softmax(self.wernicke.classify_polarity(q_ids, q_m, c_ids, c_m), dim=-1).tolist()
        out: List[WernickeScore] = []
        for cos_val, pr in zip(sims, pol_probs):
            ps, pc, pn = float(pr[0]), float(pr[1]), float(pr[2])
            lbl = POLARITY_LABELS[int(max(range(3), key=lambda k: pr[k]))]
            # Reward learned SUPPORTS & semantic alignment; penalize learned CONTRADICTS
            comb = 1.65 * ps - 0.85 * pc + 1.15 * float(cos_val)
            out.append(WernickeScore(float(cos_val), ps, pc, pn, lbl, comb))
        return out

    @torch.no_grad()
    def verbalize_with_broca(
        self,
        topic: str,
        fact_body: str,
        affect: AffectState,
        intent: str,
        prosody: Dict[str, float],
        user_query: str = "",
        prev_turn: str = "",
        max_new_tokens: int = 96,
    ) -> Optional[str]:
        """Generate fluid biological speech conditioned on (History, User, Fact Atoms, Affect, Intent, Prosody)."""
        if not self.ensure_loaded():
            return None

        # Route 1 (Preferred): VITA v4.2 Broca-Mamba (Pretrained Post-Transformer Selective SSM + GRPO LoRA)
        if self.broca_mamba is not None:
            from src.language.v4.vita_mamba_broca import format_vita_mamba_prompt
            style_name = "concise_engineer" if prosody.get("brevity", 0.5) >= 0.55 else "warm_mentor"
            prompt = format_vita_mamba_prompt(
                user_query=user_query or f"Tell me about {topic}",
                topic=topic,
                fact_body=fact_body,
                affect=affect,
                intent=intent,
                style_name=style_name,
                prev_turn=prev_turn,
            )
            try:
                outs = self.broca_mamba.generate_replies(
                    [prompt],
                    max_new_tokens=min(max_new_tokens, 72),
                    temperature=0.58,
                    top_p=0.90,
                    repetition_penalty=1.15,
                    do_sample=True,
                )
                txt = (outs[0] if outs else "").strip()
                if len(txt) >= 12:
                    return txt
            except Exception:
                pass

        # Route 2 (Fallback): Tier-1/2 Contractive GRU Broca checkpoint
        if self.broca is None or self.tok is None:
            return None
        mapped_intent = intent if intent in BROCA_INTENTS else "INFORM_SYNTHESIZE"
        i_oh = [1.0 if k == mapped_intent else 0.0 for k in BROCA_INTENTS]
        aff_vec = [
            float(affect.urgency),
            float(affect.certainty),
            float(affect.valence),
            float(affect.reader_urgency),
        ]
        pros_vec = [float(prosody.get(d, 0.5)) for d in PROSODY_DIMS]
        cond = torch.tensor([aff_vec + i_oh + pros_vec], dtype=torch.float32)

        pfmt = getattr(self.broca.cfg, "prompt_format", "topic_fact")
        if pfmt == "dialogue_v2":
            prev_s = prev_turn[:140] if prev_turn else "None"
            user_s = user_query[:140] if user_query else f"Tell me about {topic}"
            fact_prompt = f"Prev: {prev_s} <sep> User: {user_s} <sep> Facts: {topic} — {fact_body[:380]}"
            f_ids, _ = self._encode_batch([fact_prompt], max_len=192)
            gen_ids = self.broca.generate(
                f_ids, cond, max_new_tokens=max_new_tokens, temperature=0.62, top_p=0.90, repetition_penalty=1.12
            )[0].tolist()
        else:
            # Backwards-compatible v1 Tier-1 checkpoint format
            fact_prompt = f"Topic: {topic} <sep> Fact: {fact_body[:380]}"
            f_ids, _ = self._encode_batch([fact_prompt], max_len=144)
            gen_ids = self.broca.generate(
                f_ids, cond, max_new_tokens=max_new_tokens, temperature=0.0, repetition_penalty=1.08
            )[0].tolist()

        clean_ids = [i for i in gen_ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        txt = self.tok.decode(clean_ids).strip()
        # Strip repetitive v1 synthetic opener so live chat never sounds like a broken record
        if pfmt == "topic_fact":
            txt = re.sub(r"^Here is what I know about [^:]{1,60}:\s*", "", txt, flags=re.I)
        # Clean minor BPE double-period artifacts & trim incomplete trailing fragment after last sentence end
        txt = re.sub(r"\.\.+", ".", txt).strip()
        if txt and txt[-1] not in ".!?":
            last_end = max(txt.rfind("."), txt.rfind("!"), txt.rfind("?"))
            if last_end >= 20:
                txt = txt[: last_end + 1].strip()
        return txt if len(txt) >= 12 else None
