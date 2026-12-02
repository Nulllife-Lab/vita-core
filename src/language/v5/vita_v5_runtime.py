"""VITA v5 — Unified Concept-JEPA Language Runtime (`VitaV5ConceptRuntime`).

Integrates:
  - VITA v4 Wernicke (`src/language/v4/vita_wernicke.py`) as the 256-D concept manifold
  - VITA v4 Broca / Broca-Mamba (`src/language/v4/vita_v4_runtime.py`) as the speech motor
  - `.vita_db` 1M-node contractive disk graph (`src/language/vita_db.py`) as grounded memory
  - VITA v5 `ConceptJEPABase` + `ScalableConceptDNARouter` (`vita_concept_jepa.py`)
  - VITA v5 `ConceptEnergyModule` + `ConceptSystem2Planner` (`vita_concept_planner.py`)
  - VITA v5 `ConceptConditionedBroca` (`vita_concept_broca.py`)

Supports both:
  1. End-to-end grounded Concept-JEPA question answering, multi-hop synthesis,
     mid-conversation sparse premise revision, and zero-hallucination abstention.
  2. Fast self-supervised Concept-JEPA pretraining (`pretrain_concept_jepa`) using
     Wernicke concept trajectories + VICReg/SIGReg anti-collapse loss.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.language.biological_text_engine import AffectState
from src.language.v4.vita_v4_runtime import VitaV4NeuralRuntime
from src.language.v5.vita_concept_broca import (
    ConceptConditionedBroca,
    ConceptPrefixProjector,
    RenderedThoughtResult,
)
from src.language.v5.vita_concept_jepa import (
    ROLE_TO_ID,
    ConceptJEPABase,
    ConceptJEPAConfig,
    ReasoningDNA,
    ScalableConceptDNARouter,
    ThoughtPlan,
    jepa_vicreg_loss,
)
from src.language.v5.vita_concept_planner import (
    ConceptEnergyConfig,
    ConceptEnergyModule,
    ConceptMemoryBank,
    ConceptSystem2Planner,
    FactAtomRecord,
)


@dataclass
class VitaV5Reply:
    query: str
    text: str
    plan: ThoughtPlan
    rendered: RenderedThoughtResult
    latency_ms: float


def _hash_fallback_encode(texts: Sequence[str], dim: int = 256) -> torch.Tensor:
    """Deterministic local n-gram vector encoder used only if v4 Wernicke weights are absent."""
    vecs = torch.zeros((len(texts), dim), dtype=torch.float32)
    for row, txt in enumerate(texts):
        toks = re.findall(r"[a-z0-9]+", (txt or "").lower())
        for tok in toks:
            h1 = hash(tok) % dim
            vecs[row, h1] += 1.0
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    h2 = hash(tok[i : i + 3]) % dim
                    vecs[row, h2] += 0.35
    return F.normalize(vecs, dim=-1, eps=1e-6)


class VitaV5ConceptRuntime:
    """End-to-end VITA v5 Concept-JEPA Language Engine."""

    def __init__(
        self,
        v4_ckpt_dir: Path = Path("data/models/vita_v4"),
        mamba_dir: Path = Path("data/models/vita_mamba_broca"),
        v5_ckpt_dir: Path = Path("data/models/vita_v5"),
        db_path: Optional[Path] = Path("data/vita_world_1m.vita_db"),
        jepa_cfg: Optional[ConceptJEPAConfig] = None,
        energy_cfg: Optional[ConceptEnergyConfig] = None,
        use_neural_broca: bool = True,
        device: Optional[str] = None,
    ):
        self.v4 = VitaV4NeuralRuntime(
            ckpt_dir=v4_ckpt_dir,
            mamba_dir=mamba_dir if use_neural_broca else Path("data/models/__mamba_disabled__"),
        )
        self.v5_ckpt_dir = Path(v5_ckpt_dir)
        self.db_path = Path(db_path) if db_path is not None else None
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Load pretrained ConceptJEPABase if present, else initialize fresh contractive core
        if (self.v5_ckpt_dir / "concept_jepa_base.pt").exists():
            self.jepa_base = ConceptJEPABase.load_checkpoint(self.v5_ckpt_dir, map_location=str(self.device))
        else:
            self.jepa_base = ConceptJEPABase(jepa_cfg or ConceptJEPAConfig.compact()).to(self.device)
            self.jepa_base.eval()

        self.router = ScalableConceptDNARouter(concept_dim=self.jepa_base.cfg.concept_dim)
        self.energy = ConceptEnergyModule(energy_cfg or ConceptEnergyConfig())
        self.planner = ConceptSystem2Planner(
            jepa_base=self.jepa_base,
            router=self.router,
            energy_module=self.energy,
        )
        self.broca_renderer = ConceptConditionedBroca(
            v4_runtime=self.v4,
            projector=ConceptPrefixProjector(concept_dim=self.jepa_base.cfg.concept_dim),
            concept_broca_dir=self.v5_ckpt_dir / "concept_broca",
            use_neural_broca=use_neural_broca,
        )
        self._db = None

    def _get_db(self):
        if self._db is None and self.db_path is not None and self.db_path.exists():
            from src.language.vita_db import VitaDiskGraph
            self._db = VitaDiskGraph(self.db_path)
            # Share this runtime's v4 Wernicke instance so DB doesn't load a duplicate copy
            self._db._v4_runtime = self.v4
            self._db._v4_checked = True
        return self._db

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    @torch.no_grad()
    def encode_concepts(self, texts: Sequence[str], max_len: int = 96) -> torch.Tensor:
        """Project texts into VITA's 256-D Wernicke concept manifold (returns CPU unit vectors)."""
        if not texts:
            return torch.zeros((0, self.jepa_base.cfg.concept_dim), dtype=torch.float32)
        if self.v4.ensure_loaded() and self.v4.wernicke is not None and self.v4.tok is not None:
            ids, mask = self.v4._encode_batch(list(texts), max_len=max_len)
            vecs = self.v4.wernicke.encode_vec(ids, mask)
            return F.normalize(vecs.detach().float().cpu(), dim=-1, eps=1e-6)
        return _hash_fallback_encode(texts, dim=self.jepa_base.cfg.concept_dim)

    @torch.no_grad()
    def score_polarity(self, query_text: str, fact_text: str) -> Tuple[float, float, float]:
        if self.v4.ensure_loaded() and self.v4.wernicke is not None and self.v4.tok is not None:
            scores = self.v4.score_candidates_wernicke(query_text, [fact_text])
            if scores:
                s = scores[0]
                return (s.p_supports, s.p_contradicts, s.p_neutral)
        return (0.70, 0.05, 0.25)

    @torch.no_grad()
    def annotate_memory_for_query(self, query: str, memory: ConceptMemoryBank) -> None:
        """One batched Wernicke polarity pass over all records in `memory` (<35 ms CPU)."""
        if len(memory) == 0:
            return
        if not (self.v4.ensure_loaded() and self.v4.wernicke is not None and self.v4.tok is not None):
            return
        recs = list(memory.records.values())
        texts = [f"{r.title}: {r.snippet[:260]}" for r in recs]
        scores = self.v4.score_candidates_wernicke(query, texts)
        for rec, sc in zip(recs, scores):
            rec.query_support = float(sc.p_supports)
            rec.query_contradict = float(sc.p_contradicts)
            rec.query_sim = float(sc.cosine)

    def build_memory_from_db(self, query: str, top_k: int = 8) -> ConceptMemoryBank:
        """Query `.vita_db` for grounded concepts + 1-hop neighbors and project into 256-D space."""
        db = self._get_db()
        if db is None:
            return ConceptMemoryBank(polarity_fn=self.score_polarity)

        res = db.query_contractive(query, top_k=top_k)
        node_map: Dict[int, object] = {}
        for n in list(res.seeds) + list(res.activated) + list(res.bridge_nodes):
            nid = int(n.id)
            if nid not in node_map:
                node_map[nid] = n
        if not node_map:
            return ConceptMemoryBank(polarity_fn=self.score_polarity)

        title_to_id = {str(n.title).lower(): int(n.id) for n in node_map.values()}
        nbr_links: Dict[int, List[int]] = {}
        for src_t, _rel, dst_t, _w in res.neighbors:
            u = title_to_id.get(str(src_t).lower())
            v = title_to_id.get(str(dst_t).lower())
            if u is not None and v is not None and u != v:
                nbr_links.setdefault(u, []).append(v)
                nbr_links.setdefault(v, []).append(u)

        all_nodes = list(node_map.values())
        texts = [f"{n.title}: {(n.summary or '')[:240]}".strip() for n in all_nodes]
        vecs = self.encode_concepts(texts, max_len=112)
        max_sc = max((float(getattr(n, "score", 0.0)) for n in all_nodes), default=1.0) or 1.0
        max_act = max((float(getattr(n, "activation", 0.0)) for n in all_nodes), default=1.0) or 1.0

        records: List[FactAtomRecord] = []
        for node, vec in zip(all_nodes, vecs):
            nid = int(node.id)
            sc_n = max(0.0, float(getattr(node, "score", 0.0))) / max_sc
            act_n = max(0.0, float(getattr(node, "activation", 0.0))) / max_act
            g_prior = 0.65 * sc_n + 0.35 * act_n
            snippet = (f"{(node.summary or '').strip()} {(getattr(node, 'detail', '') or '').strip()}").strip()[:320]
            records.append(
                FactAtomRecord(
                    atom_id=nid,
                    title=str(node.title),
                    snippet=snippet,
                    z=vec,
                    graph_prior=g_prior,
                    neighbors=tuple(sorted(set(nbr_links.get(nid, [])))),
                )
            )
        bank = ConceptMemoryBank(records=records, polarity_fn=self.score_polarity)
        self.annotate_memory_for_query(query, bank)
        return bank

    def pretrain_concept_jepa(
        self,
        concept_sequences: Sequence[Tuple[torch.Tensor, torch.Tensor, Sequence[int]]],
        epochs: int = 60,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Self-supervised Concept-JEPA training in 256-D Wernicke space (VICReg anti-collapse).

        Args:
            concept_sequences: list of `(z_goal (D,), z_steps (K, D), role_ids (K,))`
        """
        torch.manual_seed(seed)
        self.jepa_base.train()
        for p in self.jepa_base.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(self.jepa_base.parameters(), lr=lr, weight_decay=1e-4)

        dev = self.device
        init_loss = 0.0
        final_metrics: Dict[str, float] = {}

        for ep in range(epochs):
            opt.zero_grad()
            preds: List[torch.Tensor] = []
            targets: List[torch.Tensor] = []
            role_losses: List[torch.Tensor] = []

            for z_goal, z_steps, roles in concept_sequences:
                K = z_steps.shape[0]
                if K < 2:
                    continue
                zg = F.normalize(z_goal.to(dev).reshape(1, -1), dim=-1)
                zs = F.normalize(z_steps.to(dev), dim=-1)
                h = self.jepa_base.init_hidden(zg)
                z_cur = zs[0:1]
                for k in range(K - 1):
                    r_t = torch.tensor([int(roles[k])], dtype=torch.long, device=dev)
                    out = self.jepa_base.step_concept(z_cur, zg, r_t, h)
                    h = out["h_next"]
                    preds.append(out["z_next"])
                    targets.append(zs[k + 1 : k + 2])
                    next_r = torch.tensor([int(roles[k + 1])], dtype=torch.long, device=dev)
                    role_losses.append(F.cross_entropy(out["role_logits"], next_r))
                    # Teacher-forced next concept state (prevents early drift)
                    z_cur = zs[k + 1 : k + 2]

            if not preds:
                break
            p_mat = torch.cat(preds, dim=0)
            t_mat = torch.cat(targets, dim=0)
            jepa_loss, metrics = jepa_vicreg_loss(p_mat, t_mat)
            r_loss = torch.stack(role_losses).mean() if role_losses else torch.zeros((), device=dev)
            loss = jepa_loss + 0.15 * r_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.jepa_base.parameters(), 2.0)
            opt.step()

            if ep == 0:
                init_loss = float(loss.item())
            final_metrics = metrics
            final_metrics["role_ce"] = round(float(r_loss.item()), 4)

        self.jepa_base.eval()
        rho = self.jepa_base.empirical_contraction_ratio()
        return {
            "init_loss": round(init_loss, 5),
            "final_loss": round(float(final_metrics.get("total", 0.0)), 5),
            "final_cos": round(float(final_metrics.get("cos", 0.0)), 4),
            "final_var_loss": round(float(final_metrics.get("var", 0.0)), 5),
            "final_cov_loss": round(float(final_metrics.get("cov", 0.0)), 5),
            "empirical_rho": round(rho, 4),
        }

    def answer(
        self,
        query: str,
        memory: Optional[ConceptMemoryBank] = None,
        n_steps: int = 3,
        mode: str = "explain",
        hierarchical: bool = False,
        forced_dna_name: Optional[str] = None,
        affect: Optional[AffectState] = None,
        prosody: Optional[Dict[str, float]] = None,
    ) -> VitaV5Reply:
        """Full LeCun/VITA v5 pipeline: Encode -> Concept-JEPA S1/S2 Plan -> Broca Render."""
        t0 = time.perf_counter()
        z_goal = self.encode_concepts([query])[0]
        if memory is not None:
            mem = memory
            self.annotate_memory_for_query(query, mem)
        else:
            mem = self.build_memory_from_db(query, top_k=8)

        if hierarchical:
            plan = self.planner.plan_hierarchical(
                z_goal=z_goal,
                memory=mem,
                n_macro=2,
                micro_per_macro=max(2, n_steps // 2),
                mode=mode,
                query_text=query,
                forced_dna_name=forced_dna_name,
            )
        else:
            plan = self.planner.plan(
                z_goal=z_goal,
                memory=mem,
                n_steps=n_steps,
                mode=mode,
                query_text=query,
                forced_dna_name=forced_dna_name,
            )

        rendered = self.broca_renderer.render_plan(
            plan=plan,
            user_query=query,
            affect=affect,
            prosody=prosody,
            encode_fn=self.encode_concepts,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return VitaV5Reply(
            query=query,
            text=rendered.text,
            plan=plan,
            rendered=rendered,
            latency_ms=round(lat_ms, 2),
        )
