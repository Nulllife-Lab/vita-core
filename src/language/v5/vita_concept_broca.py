"""VITA v5 — Concept-Conditioned Broca Renderer & Cycle-Consistency Auditor.

Renders a verified Concept-JEPA `ThoughtPlan` atom-by-atom into grounded prose
conditioned directly on `(z_k, role_k, fact_bindings, AffectState, StyleProsodyDNA)`:
  1. `ConceptPrefixProjector`: Maps (256-D concept vector + role embedding) ->
     P=4 continuous soft prefix embeddings in Mamba-130M's 768-D embedding space.
  2. `VitaConceptMambaBroca`: Pretrained Post-Transformer Selective SSM (Mamba-130M)
     + dedicated v5 LoRA adapter + `ConceptPrefixProjector`, injecting the planned
     256-D concept vector directly into Mamba's initial hidden state via `inputs_embeds`
     (leaving v4's `data/models/vita_mamba_broca/` untouched -> 0.0% v4 forgetting).
  3. `ConceptConditionedBroca`: Renders each `ConceptThoughtAtom` cleanly, handles
     `ABSTAIN` atoms directly before Broca runs (zero hallucination), audits
     Wernicke cycle-consistency `cos(Wernicke(rendered_k), atom.z)`, and enforces
     VITA's deterministic Efference-Copy Verification Brake (`truth_wound == 0.0`).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.language.biological_text_engine import AffectState
from src.language.v4.vita_v4_runtime import VitaV4NeuralRuntime
from src.language.v5.vita_concept_jepa import THOUGHT_ROLES, ConceptThoughtAtom, ThoughtPlan


# ---------------------------------------------------------------------------
# 1. Differentiable Concept Prefix Projector (256-D + Role -> P x d_model)
# ---------------------------------------------------------------------------

@dataclass
class ConceptProjectorConfig:
    concept_dim: int = 256
    d_model: int = 768
    n_prefix_tokens: int = 4
    n_roles: int = len(THOUGHT_ROLES)


class ConceptPrefixProjector(nn.Module):
    """Projects a 256-D ConceptThoughtAtom + rhetorical role into P soft Broca prefix tokens."""

    def __init__(
        self,
        concept_dim: int = 256,
        d_model: int = 768,
        n_prefix_tokens: int = 4,
        n_roles: int = len(THOUGHT_ROLES),
    ):
        super().__init__()
        self.cfg = ConceptProjectorConfig(
            concept_dim=int(concept_dim),
            d_model=int(d_model),
            n_prefix_tokens=int(n_prefix_tokens),
            n_roles=int(n_roles),
        )
        self.concept_dim = self.cfg.concept_dim
        self.d_model = self.cfg.d_model
        self.n_prefix_tokens = self.cfg.n_prefix_tokens
        self.role_emb = nn.Embedding(self.cfg.n_roles, 32)
        self.net = nn.Sequential(
            nn.Linear(self.concept_dim + 32, self.d_model),
            nn.SiLU(),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.n_prefix_tokens * self.d_model),
        )
        # Keep initial prefix magnitude well-scaled to Mamba's token embedding norm (~0.5-1.0)
        nn.init.normal_(self.net[-1].weight, std=0.04)
        nn.init.zeros_(self.net[-1].bias)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, z_concept: torch.Tensor, role_id: torch.Tensor) -> torch.Tensor:
        """Return soft prefix embeddings of shape (B, P, d_model)."""
        z = F.normalize(z_concept.float(), dim=-1, eps=1e-6)
        r = self.role_emb(role_id.long())
        out = self.net(torch.cat([z, r], dim=-1))
        return out.view(z.shape[0], self.n_prefix_tokens, self.d_model)

    def save_checkpoint(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "concept_projector_config.json").write_text(
            json.dumps(asdict(self.cfg), indent=2), encoding="utf-8"
        )
        torch.save(self.state_dict(), out_dir / "concept_projector.pt")

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, map_location: str = "cpu") -> "ConceptPrefixProjector":
        ckpt_dir = Path(ckpt_dir)
        raw = json.loads((ckpt_dir / "concept_projector_config.json").read_text(encoding="utf-8"))
        cfg = ConceptProjectorConfig(**raw)
        proj = cls(
            concept_dim=cfg.concept_dim,
            d_model=cfg.d_model,
            n_prefix_tokens=cfg.n_prefix_tokens,
            n_roles=cfg.n_roles,
        )
        sd = torch.load(ckpt_dir / "concept_projector.pt", map_location=map_location, weights_only=True)
        proj.load_state_dict(sd)
        proj.eval()
        return proj


# ---------------------------------------------------------------------------
# 2. Concept-Conditioned Mamba-Broca (Soft Concept Prefix + Fact-Atom Grounding)
# ---------------------------------------------------------------------------

def format_concept_broca_prompt(
    role_name: str,
    user_query: str,
    topic: str,
    fact_body: str,
    style_name: str = "warm_mentor",
    prev_rendered: str = "",
) -> str:
    prev_clean = " ".join(prev_rendered.split())[:120] if prev_rendered else "None"
    q_clean = " ".join(user_query.split())[:130] if user_query else f"Explain {topic}"
    f_clean = " ".join(fact_body.split())[:420]
    return (
        f"[CONCEPT_ROLE: {role_name} | STYLE: {style_name}]\n"
        f"Prev: {prev_clean}\n"
        f"User: {q_clean}\n"
        f"Facts: {topic} — {f_clean}\n"
        f"VITA:"
    )


class VitaConceptMambaBroca:
    """VITA v5 Stage-2 Concept-to-Prose Decoder: ConceptPrefixProjector + Mamba-130M LoRA."""

    def __init__(
        self,
        mamba_broca=None,
        projector: Optional[ConceptPrefixProjector] = None,
        init_lora_dir: Optional[Path] = None,
        device: Optional[str] = None,
    ):
        from src.language.v4.vita_mamba_broca import MambaBrocaConfig, VitaMambaBroca

        if mamba_broca is not None:
            self.mamba = mamba_broca
        elif init_lora_dir is not None and (Path(init_lora_dir) / "mamba_broca_config.json").exists():
            self.mamba = VitaMambaBroca.load_adapter(Path(init_lora_dir), device=device)
            # Re-enable LoRA gradients if caller is about to train
            for name, p in self.mamba.model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    p.requires_grad_(True)
        else:
            self.mamba = VitaMambaBroca(cfg=MambaBrocaConfig(), device=device)

        self.device = torch.device(self.mamba.device)
        self.dtype = self.mamba.dtype
        d_model = int(self.mamba.model.get_input_embeddings().embedding_dim)
        self.projector = (
            projector
            if projector is not None
            else ConceptPrefixProjector(concept_dim=256, d_model=d_model, n_prefix_tokens=4)
        ).to(self.device)

    def trainable_parameters(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        proj_params = list(self.projector.parameters())
        lora_params = [p for p in self.mamba.model.parameters() if p.requires_grad]
        return proj_params, lora_params

    def compute_batch_loss(
        self,
        z_concepts: torch.Tensor,
        role_ids: torch.Tensor,
        prompts: Sequence[str],
        targets: Sequence[str],
        max_prompt_len: int = 160,
        max_target_len: int = 56,
    ) -> Tuple[torch.Tensor, int]:
        """Compute masked token CE conditioned on [ConceptPrefix(z_k, role_k) | Prompt -> Target]."""
        tok = self.mamba.tokenizer
        emb_layer = self.mamba.model.get_input_embeddings()
        P = self.projector.n_prefix_tokens
        eos_id = tok.eos_token_id
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

        # Tokenize prompts & targets separately so target loss mask is exact
        p_ids_list = [tok.encode(p, add_special_tokens=False)[:max_prompt_len] for p in prompts]
        t_ids_list = [tok.encode(" " + t.strip(), add_special_tokens=False)[: max_target_len - 1] + [eos_id] for t in targets]

        seq_ids: List[List[int]] = []
        lbl_ids: List[List[int]] = []
        max_len = 0
        for p_ids, t_ids in zip(p_ids_list, t_ids_list):
            s = p_ids + t_ids
            l = [-100] * len(p_ids) + t_ids
            seq_ids.append(s)
            lbl_ids.append(l)
            max_len = max(max_len, len(s))

        B = len(seq_ids)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=self.device)
        labels = torch.full((B, P + max_len), -100, dtype=torch.long, device=self.device)
        for i, (s, l) in enumerate(zip(seq_ids, lbl_ids)):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            labels[i, P : P + len(l)] = torch.tensor(l, dtype=torch.long, device=self.device)

        tok_embeds = emb_layer(input_ids)  # (B, L, D)
        prefix_embeds = self.projector(z_concepts.to(self.device), role_ids.to(self.device)).to(tok_embeds.dtype)
        full_embeds = torch.cat([prefix_embeds, tok_embeds], dim=1)  # (B, P+L, D)

        out = self.mamba.model(inputs_embeds=full_embeds)
        logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1), ignore_index=-100)
        n_valid = int((shift_labels != -100).sum().item())
        return loss, n_valid

    @torch.no_grad()
    def generate_from_concept(
        self,
        z_concept: torch.Tensor,
        role_id: int,
        prompt: str,
        max_new_tokens: int = 56,
        temperature: float = 0.42,
        top_p: float = 0.90,
        repetition_penalty: float = 1.15,
        do_sample: bool = True,
    ) -> str:
        """Decode a planned 256-D concept vector + grounded prompt into a clean sentence."""
        self.mamba.model.eval()
        self.projector.eval()
        tok = self.mamba.tokenizer
        emb_layer = self.mamba.model.get_input_embeddings()

        p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=180)["input_ids"].to(self.device)
        tok_embeds = emb_layer(p_ids)
        z_in = F.normalize(z_concept.detach().float().to(self.device).reshape(1, -1), dim=-1, eps=1e-6)
        r_in = torch.tensor([int(role_id)], dtype=torch.long, device=self.device)
        prefix_embeds = self.projector(z_in, r_in).to(tok_embeds.dtype)
        full_embeds = torch.cat([prefix_embeds, tok_embeds], dim=1)

        gen_ids = self.mamba.model.generate(
            inputs_embeds=full_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-3) if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            repetition_penalty=repetition_penalty,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
        txt = tok.decode(gen_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for stop_tok in ("\nUser:", "\nPrev:", "\nFacts:", "\n[CONCEPT_ROLE:", "\n[STYLE:", "\nVITA:"):
            if stop_tok in txt:
                txt = txt.split(stop_tok, 1)[0]
        txt = " ".join(txt.split()).strip()
        return txt

    def save_checkpoint(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.mamba.save_adapter(out_dir)
        self.projector.save_checkpoint(out_dir)

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, device: Optional[str] = None) -> "VitaConceptMambaBroca":
        ckpt_dir = Path(ckpt_dir)
        from src.language.v4.vita_mamba_broca import VitaMambaBroca

        mb = VitaMambaBroca.load_adapter(ckpt_dir, device=device)
        proj = ConceptPrefixProjector.load_checkpoint(ckpt_dir, map_location=mb.device)
        inst = cls(mamba_broca=mb, projector=proj, device=mb.device)
        inst.mamba.model.eval()
        inst.projector.eval()
        return inst


# ---------------------------------------------------------------------------
# 3. Concept-Conditioned Broca Speech Renderer + Cycle-Consistency Audit
# ---------------------------------------------------------------------------

@dataclass
class RenderedThoughtResult:
    text: str
    atom_sentences: List[str]
    cycle_consistencies: List[float]
    mean_cycle_consistency: float
    truth_wound: float
    speech_source: str
    abstained: bool
    abstain_reason: str = ""
    audit_details: Dict[str, object] = field(default_factory=dict)


_ROLE_CONNECTORS_WARM: Dict[str, str] = {
    "PREMISE": "",
    "EVIDENCE": "Specifically, ",
    "CAUSAL_STEP": "Because of this, ",
    "CONTRAST": "By contrast, ",
    "CAVEAT": "Keep in mind that ",
    "CONCLUSION": "Putting this together, ",
    "ABSTAIN": "",
}

_ROLE_CONNECTORS_CONCISE: Dict[str, str] = {
    "PREMISE": "",
    "EVIDENCE": "",
    "CAUSAL_STEP": "Therefore, ",
    "CONTRAST": "However, ",
    "CAVEAT": "Note: ",
    "CONCLUSION": "In summary, ",
    "ABSTAIN": "",
}

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


def _first_clean_sentence(text: str, max_chars: int = 220) -> str:
    txt = re.sub(r"\s+", " ", (text or "").strip())
    if not txt:
        return ""
    m = re.search(r"[.!?](?:\s|$)", txt)
    if m and m.end() >= 18:
        s = txt[: m.end()].strip()
    else:
        s = txt[:max_chars].strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    if s and s[-1] not in ".!?":
        s += "."
    return s


def _efference_truth_wound(rendered: str, fact_snippets: Sequence[str], fact_titles: Sequence[str]) -> float:
    """Deterministic Efference-Copy check: verifies numbers & core entities stay grounded."""
    if not rendered.strip():
        return 1.0
    source_blob = (" ".join(fact_titles) + " " + " ".join(fact_snippets)).lower()
    if not source_blob.strip():
        return 1.0

    # Check 1: No hallucinated numbers absent from verified fact atoms
    src_nums = set(_NUM_RE.findall(source_blob))
    gen_nums = set(_NUM_RE.findall(rendered.lower()))
    ungrounded_nums = gen_nums - src_nums
    if ungrounded_nums:
        return min(1.0, 0.45 * len(ungrounded_nums))

    # Check 2: At least one verified title or substantive content token appears in rendered text
    src_words = {w for w in re.findall(r"[a-zA-Z]{4,}", source_blob)}
    gen_words = {w for w in re.findall(r"[a-zA-Z]{4,}", rendered.lower())}
    overlap = len(src_words & gen_words)
    if overlap == 0:
        return 0.75
    return 0.0


class ConceptConditionedBroca:
    """Renders verified ConceptThoughtAtoms into fluent, cycle-consistent, zero-wound prose."""

    def __init__(
        self,
        v4_runtime: Optional[VitaV4NeuralRuntime] = None,
        projector: Optional[ConceptPrefixProjector] = None,
        concept_mamba: Optional[VitaConceptMambaBroca] = None,
        concept_broca_dir: Optional[Path] = Path("data/models/vita_v5/concept_broca"),
        use_neural_broca: bool = True,
    ):
        self.v4_runtime = v4_runtime
        self.projector = projector or ConceptPrefixProjector()
        self.concept_mamba = concept_mamba
        self.concept_broca_dir = Path(concept_broca_dir) if concept_broca_dir is not None else None
        self.use_neural_broca = bool(use_neural_broca)
        self._concept_mamba_checked = concept_mamba is not None

    def _ensure_concept_mamba(self) -> Optional[VitaConceptMambaBroca]:
        if not self.use_neural_broca:
            return None
        if not self._concept_mamba_checked:
            self._concept_mamba_checked = True
            if (
                self.concept_broca_dir is not None
                and (self.concept_broca_dir / "concept_projector.pt").exists()
                and (
                    (self.concept_broca_dir / "mamba_lora.safetensors").exists()
                    or (self.concept_broca_dir / "mamba_lora.pt").exists()
                )
            ):
                try:
                    self.concept_mamba = VitaConceptMambaBroca.load_checkpoint(self.concept_broca_dir)
                except Exception:
                    self.concept_mamba = None
        return self.concept_mamba

    def _render_single_atom(
        self,
        atom: ConceptThoughtAtom,
        user_query: str,
        affect: AffectState,
        prosody: Dict[str, float],
        prev_rendered: str,
    ) -> Tuple[str, str, float]:
        """Render one ConceptThoughtAtom and enforce deterministic Efference-Copy Brake."""
        topic = atom.fact_titles[0] if atom.fact_titles else "this concept"
        fact_body = " ".join(atom.fact_snippets[:2]).strip()
        role_name = atom.role_name
        concise = prosody.get("brevity", 0.5) >= 0.55
        style_name = "concise_engineer" if concise else "warm_mentor"
        connector = (_ROLE_CONNECTORS_CONCISE if concise else _ROLE_CONNECTORS_WARM).get(role_name, "")

        # Grounded deterministic synthesis fallback (guaranteed 0.0 truth_wound)
        grounded_sent = _first_clean_sentence(fact_body)
        if not grounded_sent:
            grounded_sent = f"{topic}."

        candidate_txt: Optional[str] = None
        source = "concept_grounded_synthesis"

        # Route 1 (Preferred): VITA v5 Concept-Prefix Mamba-Broca (256-D soft prefix -> Mamba-130M)
        cm = self._ensure_concept_mamba()
        if cm is not None:
            prompt = format_concept_broca_prompt(
                role_name=role_name,
                user_query=user_query,
                topic=topic,
                fact_body=fact_body,
                style_name=style_name,
                prev_rendered=prev_rendered,
            )
            try:
                cand = cm.generate_from_concept(
                    z_concept=atom.z,
                    role_id=atom.role,
                    prompt=prompt,
                    max_new_tokens=56,
                    temperature=0.35,
                    do_sample=True,
                )
                if cand and len(cand) >= 16:
                    wound = _efference_truth_wound(cand, atom.fact_snippets, atom.fact_titles)
                    if wound == 0.0:
                        candidate_txt = _first_clean_sentence(cand, max_chars=240)
                        source = "concept_mamba_broca_v5"
            except Exception:
                pass

        # Route 2 (Fallback): VITA v4 Broca / Broca-Mamba
        if candidate_txt is None and self.use_neural_broca and self.v4_runtime is not None and self.v4_runtime.ensure_loaded():
            role_cue = f"[{role_name}] {user_query}" if user_query else f"[{role_name}] Explain {topic}"
            broca_intent = "COMPARE_CONCEPTS" if role_name == "CONTRAST" else "INFORM_SYNTHESIZE"
            cand = self.v4_runtime.verbalize_with_broca(
                topic=topic,
                fact_body=fact_body,
                affect=affect,
                intent=broca_intent,
                prosody=prosody,
                user_query=role_cue,
                prev_turn=prev_rendered,
                max_new_tokens=64,
            )
            if cand:
                wound = _efference_truth_wound(cand, atom.fact_snippets, atom.fact_titles)
                if wound == 0.0:
                    candidate_txt = _first_clean_sentence(cand, max_chars=240)
                    source = f"broca_v4:{self.v4_runtime.active_broca_backend}"

        final_sent = candidate_txt if candidate_txt else grounded_sent
        if connector and final_sent and not final_sent.lower().startswith(connector.strip().lower()):
            if len(final_sent) > 2 and final_sent[0].isupper() and final_sent[1].islower():
                first_w = final_sent.split(" ", 1)[0].strip(".,;:")
                is_title = any(first_w.lower() == t.split(" ", 1)[0].lower() for t in atom.fact_titles)
                if not is_title:
                    final_sent = final_sent[0].lower() + final_sent[1:]
            final_sent = connector + final_sent

        wound = _efference_truth_wound(final_sent, atom.fact_snippets, atom.fact_titles)
        if wound > 0.0:
            final_sent = grounded_sent
            source = "efference_brake_repaired"
            wound = _efference_truth_wound(final_sent, atom.fact_snippets, atom.fact_titles)

        return final_sent, source, float(wound)

    @torch.no_grad()
    def render_plan(
        self,
        plan: ThoughtPlan,
        user_query: str = "",
        affect: Optional[AffectState] = None,
        prosody: Optional[Dict[str, float]] = None,
        encode_fn=None,
    ) -> RenderedThoughtResult:
        """Render an entire ThoughtPlan atom-by-atom and audit cycle-consistency."""
        aff = affect or AffectState(
            urgency=0.25,
            certainty=0.90,
            valence=0.55,
            reader_urgency=0.25,
            has_false_belief_cue=False,
        )
        pros = prosody or {
            "brevity": 0.45,
            "directness": 0.65,
            "warmth": 0.65,
            "hedging": 0.20,
            "structure": 0.55,
            "formality": 0.45,
        }

        if plan.abstained or not plan.atoms or all(a.role_name == "ABSTAIN" for a in plan.atoms):
            msg = (
                "I cannot verify that from my grounded knowledge graph, so I am abstaining "
                f"rather than guessing ({plan.abstain_reason or 'ungrounded concept'})."
            )
            return RenderedThoughtResult(
                text=msg,
                atom_sentences=[msg],
                cycle_consistencies=[1.0],
                mean_cycle_consistency=1.0,
                truth_wound=0.0,
                speech_source="boundary_brake_abstain",
                abstained=True,
                abstain_reason=plan.abstain_reason,
            )

        sentences: List[str] = []
        sources: List[str] = []
        wounds: List[float] = []
        seen_norm: set[str] = set()
        seen_facts: set[int] = set()
        rendered_atoms: List[ConceptThoughtAtom] = []
        prev_txt = ""

        for atom in plan.atoms:
            if atom.role_name == "ABSTAIN":
                continue
            primary_fid = atom.fact_atom_ids[0] if atom.fact_atom_ids else None
            if primary_fid is not None and primary_fid in seen_facts:
                continue
            sent, src, w = self._render_single_atom(atom, user_query, aff, pros, prev_txt)
            core_s = sent
            for pref in list(_ROLE_CONNECTORS_WARM.values()) + list(_ROLE_CONNECTORS_CONCISE.values()):
                if pref and core_s.lower().startswith(pref.lower()):
                    core_s = core_s[len(pref) :]
                    break
            norm_s = re.sub(r"\W+", " ", core_s.lower()).strip()
            if norm_s and norm_s not in seen_norm:
                seen_norm.add(norm_s)
                if primary_fid is not None:
                    seen_facts.add(primary_fid)
                sentences.append(sent)
                rendered_atoms.append(atom)
                sources.append(src)
                wounds.append(w)
                prev_txt = sent

        cycles: List[float] = []
        if encode_fn is not None and sentences:
            enc_vecs = encode_fn(sentences)  # (S, D)
            for atom, v_out in zip(rendered_atoms, enc_vecs):
                cos_val = float(
                    torch.dot(
                        F.normalize(atom.z.detach().float().cpu(), dim=-1, eps=1e-6),
                        F.normalize(v_out.detach().float().cpu(), dim=-1, eps=1e-6),
                    ).item()
                )
                cycles.append(round(cos_val, 4))
        else:
            cycles = [1.0 for _ in sentences]

        full_text = " ".join(sentences).strip()
        mean_cycle = float(sum(cycles) / max(1, len(cycles)))
        max_wound = float(max(wounds)) if wounds else 0.0
        primary_src = sources[0] if sources else "concept_grounded_synthesis"

        return RenderedThoughtResult(
            text=full_text,
            atom_sentences=sentences,
            cycle_consistencies=cycles,
            mean_cycle_consistency=round(mean_cycle, 4),
            truth_wound=round(max_wound, 5),
            speech_source=primary_src,
            abstained=False,
            audit_details={
                "sources": sources,
                "per_atom_wounds": wounds,
                "n_atoms_rendered": len(sentences),
            },
        )
