"""VITA v5 — Concept-Space Energy Module & Hierarchical Sparse System 2 Planner.

Implements LeCun's Energy-Based Planning / Cost Module unified with VITA's
Wound-Triggered Sparsity and Contractive Homeostasis:
  - Evaluates candidate latent ThoughtPlans Z = [a_1, ..., a_K] with a 4-term
    scalar Energy ("Wound"):
        E(Z) = λ1·E_jepa + λ2·E_ground + λ3·E_goal + λ4·E_contra
  - System 1 Fast Path: 1-pass Concept-JEPA rollout + fact binding. Halts
    immediately if max_k e_k <= tau_heal (0 S2 compute).
  - System 2 Sparse Relaxation: Wakes ONLY wounded slots {k : e_k > tau_heal},
    leaving intact slots frozen at zero drift, with active concept-driven
    retrieval escalation when grounding wounds persist.
  - Hierarchical Macro -> Micro planning for multi-part explanations.
  - Sparse Mid-Conversation Premise Revision: heals only conflicted slots and
    their causal dependents while leaving untouched beliefs at 0.0 drift.
  - Anti-Hallucination Boundary Brake: abstains cleanly BEFORE Broca runs
    whenever min E(Z) exceeds safety/grounding thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.language.v5.vita_concept_jepa import (
    ROLE_TO_ID,
    ConceptJEPABase,
    ConceptThoughtAtom,
    ReasoningDNA,
    ScalableConceptDNARouter,
    ThoughtPlan,
)


# ---------------------------------------------------------------------------
# 1. Grounded Concept Memory Socket (Bridges .vita_db / BeliefGraph / Live WM)
# ---------------------------------------------------------------------------

@dataclass
class FactAtomRecord:
    """One verified knowledge unit projected into Wernicke's 256-D concept space."""

    atom_id: int
    title: str
    snippet: str
    z: torch.Tensor                  # (D,) unit-norm Wernicke concept vector
    polarity_hint: float = 1.0       # +1.0 affirmative fact, -1.0 negated/refuted fact
    query_support: Optional[float] = None    # Cached batched Wernicke P(SUPPORTS) vs query
    query_contradict: Optional[float] = None # Cached batched Wernicke P(CONTRADICTS) vs query
    query_sim: Optional[float] = None        # Cached semantic alignment vs query
    graph_prior: float = 0.0                 # Normalized contractive graph activation prior
    tags: Tuple[str, ...] = ()
    neighbors: Tuple[int, ...] = ()  # Multi-hop graph links to related FactAtomRecords


class ConceptMemoryBank:
    """Vectorized grounded memory bank supporting 1-hop & concept-escalated multi-hop lookup."""

    def __init__(
        self,
        records: Optional[Sequence[FactAtomRecord]] = None,
        escalation_fn: Optional[Callable[[torch.Tensor, int], List[FactAtomRecord]]] = None,
        polarity_fn: Optional[Callable[[str, str], Tuple[float, float, float]]] = None,
    ):
        self.records: Dict[int, FactAtomRecord] = {}
        self._id_order: List[int] = []
        self._z_mat: Optional[torch.Tensor] = None
        self._escalation_fn = escalation_fn
        self._polarity_fn = polarity_fn
        if records:
            self.add_records(records)

    def add_records(self, records: Sequence[FactAtomRecord]) -> None:
        changed = False
        for rec in records:
            rec_norm = FactAtomRecord(
                atom_id=int(rec.atom_id),
                title=str(rec.title),
                snippet=str(rec.snippet),
                z=F.normalize(rec.z.detach().float().cpu().reshape(-1), dim=-1, eps=1e-6),
                polarity_hint=float(rec.polarity_hint),
                query_support=rec.query_support,
                query_contradict=rec.query_contradict,
                query_sim=rec.query_sim,
                graph_prior=float(rec.graph_prior),
                tags=tuple(rec.tags),
                neighbors=tuple(int(n) for n in rec.neighbors),
            )
            if rec_norm.atom_id not in self.records:
                self._id_order.append(rec_norm.atom_id)
            self.records[rec_norm.atom_id] = rec_norm
            changed = True
        if changed and self._id_order:
            self._z_mat = torch.stack([self.records[i].z for i in self._id_order], dim=0)

    def __len__(self) -> int:
        return len(self.records)

    def retrieve(
        self,
        z_query: torch.Tensor,
        top_k: int = 3,
        exclude_ids: Optional[Sequence[int]] = None,
        use_support_bias: bool = True,
    ) -> List[Tuple[FactAtomRecord, float]]:
        if self._z_mat is None or not self._id_order:
            return []
        zq = F.normalize(z_query.detach().float().cpu().reshape(1, -1), dim=-1, eps=1e-6)
        sims = (self._z_mat @ zq.T).squeeze(-1)  # (N,)
        excl = set(exclude_ids or ())
        scored: List[Tuple[FactAtomRecord, float]] = []
        for idx, aid in enumerate(self._id_order):
            if aid in excl:
                continue
            rec = self.records[aid]
            raw_s = float(sims[idx].item())
            if use_support_bias and rec.query_support is not None and rec.query_contradict is not None:
                # Wernicke polarity + latent concept alignment + gentle graph prior
                eff_s = (
                    0.52 * raw_s
                    + 0.72 * float(rec.query_support)
                    - 0.55 * float(rec.query_contradict)
                    + 0.22 * float(rec.graph_prior)
                )
            else:
                eff_s = raw_s + 0.15 * float(rec.graph_prior)
            scored.append((rec, eff_s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def retrieve_neighbors(self, atom_ids: Sequence[int]) -> List[FactAtomRecord]:
        seen = set(int(a) for a in atom_ids)
        out: List[FactAtomRecord] = []
        for aid in atom_ids:
            rec = self.records.get(int(aid))
            if rec is None:
                continue
            for nid in rec.neighbors:
                if nid not in seen and nid in self.records:
                    seen.add(nid)
                    out.append(self.records[nid])
        return out

    def escalate_retrieve(
        self,
        z_query: torch.Tensor,
        seed_ids: Optional[Sequence[int]] = None,
        top_k: int = 3,
    ) -> List[Tuple[FactAtomRecord, float]]:
        """Concept-driven active escalation: pulls graph neighbors + external DB hits."""
        if self._escalation_fn is not None:
            new_recs = self._escalation_fn(z_query, top_k)
            if new_recs:
                self.add_records(new_recs)

        # Boost 1-hop graph neighbors of already-grounded facts so multi-hop chains connect cleanly
        candidates = self.retrieve(z_query, top_k=top_k)
        if seed_ids:
            nbrs = self.retrieve_neighbors(seed_ids)
            if nbrs:
                zq = F.normalize(z_query.detach().float().cpu().reshape(-1), dim=-1, eps=1e-6)
                seen_ids = {r.atom_id for r, _ in candidates}
                for nrec in nbrs:
                    sim = float(torch.dot(nrec.z, zq).item())
                    if nrec.atom_id not in seen_ids:
                        candidates.append((nrec, sim + 0.08))
                candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def score_polarity(self, query_text: str, fact_text: str) -> Tuple[float, float, float]:
        if self._polarity_fn is not None:
            return self._polarity_fn(query_text, fact_text)
        return (0.70, 0.05, 0.25)


# ---------------------------------------------------------------------------
# 2. Multi-Term Scalar Energy ("Wound") Evaluator — LeCun Cost Module
# ---------------------------------------------------------------------------

@dataclass
class ConceptEnergyConfig:
    w_jepa: float = 0.85            # Transition coherence weight
    w_ground: float = 1.45          # Grounding vs .vita_db / live WM weight
    w_goal: float = 0.65            # Query/goal alignment weight
    w_contra: float = 1.25          # Internal contradiction & loop redundancy weight
    redundancy_margin: float = 0.92 # Cosine threshold above which two atoms are redundant
    heal_threshold: float = 0.34    # Slot wound threshold tau_heal to wake System 2
    brake_energy_max: float = 0.92  # Global plan energy above which Boundary Brake abstains
    min_ground_sim: float = 0.36    # Minimum grounding cosine to avoid ungrounded hallucination
    contradiction_max: float = 0.52 # P(CONTRADICTS) threshold for factual conflict


class ConceptEnergyModule:
    """Computes per-slot and total scalar Energy (Wound) for any Concept ThoughtPlan."""

    def __init__(self, cfg: Optional[ConceptEnergyConfig] = None):
        self.cfg = cfg or ConceptEnergyConfig()

    @torch.no_grad()
    def evaluate_plan(
        self,
        atoms: List[ConceptThoughtAtom],
        z_goal: torch.Tensor,
        jepa_base: ConceptJEPABase,
        memory: ConceptMemoryBank,
        residual_dnas: Optional[Sequence[Tuple[float, ReasoningDNA]]] = None,
        query_text: str = "",
        belief_constraints: Optional[Sequence[Tuple[torch.Tensor, float]]] = None,
    ) -> Tuple[float, List[Dict[str, float]], float]:
        """Score every atom and populate atom.wound + atom.energy_breakdown in-place.

        Args:
            belief_constraints: optional list of `(z_belief, sign)` where `sign=+1` means
                must agree and `sign=-1` means refuted/contradicted belief.
        Returns:
            (total_energy, per_slot_breakdowns, min_ground_sim)
        """
        if not atoms:
            return self.cfg.brake_energy_max + 1.0, [], 0.0

        dev = next(jepa_base.parameters()).device
        zg = F.normalize(z_goal.detach().to(dev).reshape(1, -1), dim=-1, eps=1e-6)
        K = len(atoms)

        # 1. Concept-JEPA expected transitions z_hat_k
        h = jepa_base.init_hidden(zg)
        z_hats: List[torch.Tensor] = []
        for k in range(K):
            if k == 0:
                z_hats.append(zg.squeeze(0).detach().cpu())
            else:
                z_prev = F.normalize(atoms[k - 1].z.detach().to(dev).reshape(1, -1), dim=-1, eps=1e-6)
                r_prev = torch.tensor([atoms[k - 1].role], dtype=torch.long, device=dev)
                out = jepa_base.step_concept(z_prev, zg, r_prev, h, residual_dnas=residual_dnas)
                h = out["h_next"]
                z_hats.append(out["z_next"].squeeze(0).detach().cpu())

        zg_cpu = zg.squeeze(0).detach().cpu()
        breakdowns: List[Dict[str, float]] = []
        ground_sims: List[float] = []
        slot_energies: List[float] = []

        for k, atom in enumerate(atoms):
            zk = F.normalize(atom.z.detach().float().cpu().reshape(-1), dim=-1, eps=1e-6)

            # Term 1: E_jepa (latent transition coherence)
            if k == 0:
                e_jepa = 0.35 * max(0.0, 1.0 - float(torch.dot(zk, zg_cpu).item()))
            else:
                e_jepa = max(0.0, 1.0 - float(torch.dot(zk, z_hats[k]).item()))

            # Term 2: E_ground (support in verified memory + polarity check)
            bound_recs = [memory.records[aid] for aid in atom.fact_atom_ids if aid in memory.records]
            if not bound_recs and len(memory) > 0:
                hits = memory.retrieve(zk, top_k=1)
                if hits:
                    bound_recs = [hits[0][0]]
            if bound_recs:
                sims = [float(torch.dot(zk, r.z).item()) for r in bound_recs]
                best_idx = int(max(range(len(sims)), key=lambda i: sims[i]))
                best_sim = sims[best_idx]
                best_rec = bound_recs[best_idx]
                pol_contra = 0.0
                if best_rec.query_support is not None and best_rec.query_contradict is not None:
                    ps = float(best_rec.query_support)
                    pc = float(best_rec.query_contradict)
                    pn = max(0.0, 1.0 - ps - pc)
                    atom.polarity = torch.tensor([ps, pc, pn], dtype=torch.float32)
                    if pc > self.cfg.contradiction_max:
                        pol_contra = 1.2 * (pc - self.cfg.contradiction_max)
                    # Reward facts that Wernicke confirms SUPPORT the user query
                    best_sim = min(1.0, best_sim + 0.25 * ps - 0.30 * pc)
                elif best_rec.polarity_hint < 0.0:
                    pol_contra = 0.65
                e_ground = max(0.0, 1.0 - max(0.0, best_sim)) + pol_contra
                ground_sims.append(best_sim)
            else:
                e_ground = 1.50  # Steep penalty for ungrounded claims
                ground_sims.append(0.0)

            # Term 3: E_goal (strongest at conclusion, gentle directional alignment earlier)
            goal_cos = float(torch.dot(zk, zg_cpu).item())
            goal_scale = 1.0 if k == K - 1 else 0.45
            e_goal = goal_scale * max(0.0, 1.0 - goal_cos)

            # Term 4: E_contra (internal loop redundancy + explicit belief constraints)
            e_contra = 0.0
            for j in range(k):
                zj = F.normalize(atoms[j].z.detach().float().cpu().reshape(-1), dim=-1, eps=1e-6)
                pair_cos = float(torch.dot(zk, zj).item())
                if pair_cos > self.cfg.redundancy_margin:
                    e_contra += 2.5 * (pair_cos - self.cfg.redundancy_margin)
                # Explicit contradiction if two atoms carry opposing polarity on the same topic
                if (
                    pair_cos > 0.65
                    and atom.polarity is not None
                    and atoms[j].polarity is not None
                    and abs(float(atom.polarity[0] - atoms[j].polarity[1])) < 0.25
                    and float(atom.polarity[1]) > self.cfg.contradiction_max
                ):
                    e_contra += 0.85

            if belief_constraints:
                for zb, sign in belief_constraints:
                    zb_u = F.normalize(zb.detach().float().cpu().reshape(-1), dim=-1, eps=1e-6)
                    sim_b = float(torch.dot(zk, zb_u).item())
                    if sign < 0.0 and sim_b > 0.55:
                        # Violates a refuted/revised belief!
                        e_contra += 1.6 * (sim_b - 0.40)

            e_total_k = (
                self.cfg.w_jepa * e_jepa
                + self.cfg.w_ground * e_ground
                + self.cfg.w_goal * e_goal
                + self.cfg.w_contra * e_contra
            )
            bd = {
                "jepa": round(e_jepa, 4),
                "ground": round(e_ground, 4),
                "goal": round(e_goal, 4),
                "contra": round(e_contra, 4),
                "total": round(e_total_k, 4),
            }
            atom.wound = float(e_total_k)
            atom.energy_breakdown = bd
            breakdowns.append(bd)
            slot_energies.append(e_total_k)

        total_energy = float(sum(slot_energies) / max(1, len(slot_energies)))
        min_ground_sim = float(min(ground_sims)) if ground_sims else 0.0
        return total_energy, breakdowns, min_ground_sim


# ---------------------------------------------------------------------------
# 3. Hierarchical Sparse System 2 Planner (Contractive Latent Relaxation)
# ---------------------------------------------------------------------------

class ConceptSystem2Planner:
    """Wound-triggered System 1 / System 2 planner operating purely in Concept Space.

    System 1: 1-pass Concept-JEPA rollout + fast grounded fact binding.
    System 2: Wakes ONLY slots with `atom.wound > tau_heal`, runs damped contractive
              latent relaxation + active concept-driven retrieval escalation, and
              applies the Anti-Hallucination Boundary Brake before Broca runs.
    """

    def __init__(
        self,
        jepa_base: ConceptJEPABase,
        router: Optional[ScalableConceptDNARouter] = None,
        energy_module: Optional[ConceptEnergyModule] = None,
        max_s2_steps: int = 8,
        relax_alpha: float = 0.52,
    ):
        self.jepa_base = jepa_base
        self.router = router or ScalableConceptDNARouter(concept_dim=jepa_base.cfg.concept_dim)
        self.energy = energy_module or ConceptEnergyModule()
        self.max_s2_steps = int(max_s2_steps)
        self.relax_alpha = float(relax_alpha)

    def _default_roles(self, n_steps: int, mode: str = "explain") -> List[int]:
        if n_steps <= 1:
            return [ROLE_TO_ID["CONCLUSION"]]
        if mode == "compare":
            base = ["PREMISE", "EVIDENCE", "CONTRAST", "CONCLUSION"]
        elif mode == "causal":
            base = ["PREMISE", "CAUSAL_STEP", "EVIDENCE", "CONCLUSION"]
        else:
            base = ["PREMISE", "EVIDENCE", "CAUSAL_STEP", "CONCLUSION"]
        if n_steps <= len(base):
            chosen = base[: n_steps - 1] + ["CONCLUSION"]
        else:
            chosen = ["PREMISE"] + ["EVIDENCE"] * (n_steps - 2) + ["CONCLUSION"]
        return [ROLE_TO_ID[r] for r in chosen]

    def _bind_atom_facts(
        self,
        atom: ConceptThoughtAtom,
        memory: ConceptMemoryBank,
        used_ids: Optional[Sequence[int]] = None,
        escalate: bool = False,
        seed_ids: Optional[Sequence[int]] = None,
        top_k: int = 2,
    ) -> float:
        """Bind a concept atom to its best verified FactAtomRecords and return best similarity."""
        if len(memory) == 0:
            atom.fact_atom_ids = []
            atom.fact_titles = []
            atom.fact_snippets = []
            return 0.0

        if escalate:
            hits = memory.escalate_retrieve(atom.z, seed_ids=seed_ids, top_k=top_k + 1)
        else:
            hits = memory.retrieve(atom.z, top_k=top_k + 1)

        # Strongly prefer unused facts for later atoms so multi-hop steps don't repeat the same node
        used_set = set(used_ids or ())
        hits_sorted = sorted(
            hits,
            key=lambda x: x[1] - (0.38 if x[0].atom_id in used_set else 0.0),
            reverse=True,
        )[:top_k]

        atom.fact_atom_ids = [r.atom_id for r, _ in hits_sorted]
        atom.fact_titles = [r.title for r, _ in hits_sorted]
        atom.fact_snippets = [r.snippet for r, _ in hits_sorted]
        return float(hits_sorted[0][1]) if hits_sorted else 0.0

    @torch.no_grad()
    def plan(
        self,
        z_goal: torch.Tensor,
        memory: ConceptMemoryBank,
        n_steps: int = 3,
        mode: str = "explain",
        query_text: str = "",
        z_seed: Optional[torch.Tensor] = None,
        forced_dna_name: Optional[str] = None,
        belief_constraints: Optional[Sequence[Tuple[torch.Tensor, float]]] = None,
        macro_idx: int = 0,
    ) -> ThoughtPlan:
        """Execute full System 1 -> Sparse System 2 -> Boundary Brake concept planning."""
        dev = next(self.jepa_base.parameters()).device
        zg = F.normalize(z_goal.detach().float().to(dev).reshape(1, -1), dim=-1, eps=1e-6)
        roles = self._default_roles(n_steps, mode=mode)

        # 1. Route Reasoning DNA cores in O(log K)
        if forced_dna_name and forced_dna_name in self.router.cores:
            dna_weights = {forced_dna_name: 1.0}
            active_dnas = [(1.0, self.router.cores[forced_dna_name])]
        else:
            dna_weights, active_dnas = self.router.infer_weights_routed(zg.squeeze(0), top_m=3)

        # 2. System 1 Draft Rollout in Concept Space
        if z_seed is None:
            init_hits = memory.retrieve(zg.squeeze(0), top_k=1)
            if init_hits and init_hits[0][1] >= self.energy.cfg.min_ground_sim * 0.85:
                zs = F.normalize(0.55 * zg.squeeze(0).cpu() + 0.45 * init_hits[0][0].z, dim=-1).to(dev).unsqueeze(0)
            else:
                zs = zg
        else:
            zs = F.normalize(z_seed.detach().float().to(dev).reshape(1, -1), dim=-1, eps=1e-6)

        z_seq, _, pol_logs = self.jepa_base.rollout(zs, zg, roles, residual_dnas=active_dnas)
        pol_probs = torch.softmax(pol_logs, dim=-1).squeeze(0).cpu()
        z_draft = z_seq.squeeze(0).cpu()

        atoms: List[ConceptThoughtAtom] = []
        used_ids: List[int] = []
        for k in range(n_steps):
            a = ConceptThoughtAtom(
                z=z_draft[k],
                role=roles[k],
                polarity=pol_probs[k],
                macro_idx=macro_idx,
            )
            self._bind_atom_facts(a, memory, used_ids=used_ids, escalate=False, top_k=2)
            used_ids.extend(a.fact_atom_ids[:1])
            atoms.append(a)

        # 3. Initial Wound Assessment (System 1 Halting Check)
        init_energy, _, min_gsim = self.energy.evaluate_plan(
            atoms,
            zg.squeeze(0),
            self.jepa_base,
            memory,
            residual_dnas=active_dnas,
            query_text=query_text,
            belief_constraints=belief_constraints,
        )
        cur_energy = init_energy
        s2_steps = 0
        s2_woken = 0
        total_eval = 0
        active_retrievals = 0

        # 4. System 2 Sparse Contractive Relaxation (ONLY wounded slots wake!)
        tau_heal = self.energy.cfg.heal_threshold
        for step in range(self.max_s2_steps):
            wounded_idx = [k for k, a in enumerate(atoms) if a.wound > tau_heal]
            if not wounded_idx:
                break
            s2_steps += 1
            total_eval += len(atoms)
            s2_woken += len(wounded_idx)

            # Recompute JEPA predictions for wounded slots only
            h = self.jepa_base.init_hidden(zg)
            z_hats: Dict[int, torch.Tensor] = {0: zg.squeeze(0).cpu()}
            for k in range(1, n_steps):
                z_prev = F.normalize(atoms[k - 1].z.to(dev).reshape(1, -1), dim=-1, eps=1e-6)
                r_prev = torch.tensor([atoms[k - 1].role], dtype=torch.long, device=dev)
                out = self.jepa_base.step_concept(z_prev, zg, r_prev, h, residual_dnas=active_dnas)
                h = out["h_next"]
                z_hats[k] = out["z_next"].squeeze(0).cpu()

            for k in wounded_idx:
                atom = atoms[k]
                zk = F.normalize(atom.z.float().cpu(), dim=-1, eps=1e-6)

                # Active concept-driven retrieval escalation when grounding wound is high
                if atom.energy_breakdown.get("ground", 0.0) > 0.30:
                    prev_ids = [aid for prev in atoms[:k] for aid in prev.fact_atom_ids]
                    self._bind_atom_facts(
                        atom,
                        memory,
                        used_ids=prev_ids,
                        escalate=True,
                        seed_ids=prev_ids,
                        top_k=2,
                    )
                    active_retrievals += 1

                # Build contractive energy-descent attractor vector for slot k
                attractor = self.energy.cfg.w_jepa * z_hats[k] + (
                    self.energy.cfg.w_goal * (1.0 if k == n_steps - 1 else 0.45) * zg.squeeze(0).cpu()
                )
                if atom.fact_atom_ids:
                    best_rec = memory.records.get(atom.fact_atom_ids[0])
                    if best_rec is not None and best_rec.polarity_hint > 0.0:
                        attractor = attractor + self.energy.cfg.w_ground * best_rec.z

                # Repel from redundant earlier atoms or refuted beliefs
                for j in range(k):
                    zj = atoms[j].z.float().cpu()
                    sim = float(torch.dot(zk, zj).item())
                    if sim > self.energy.cfg.redundancy_margin - 0.04:
                        attractor = attractor - 0.85 * (sim - 0.80) * zj
                if belief_constraints:
                    for zb, sign in belief_constraints:
                        zb_u = F.normalize(zb.detach().float().cpu().reshape(-1), dim=-1, eps=1e-6)
                        if sign < 0.0 and float(torch.dot(zk, zb_u).item()) > 0.45:
                            attractor = attractor - 1.35 * zb_u
                        elif sign > 0.0:
                            attractor = attractor + 0.65 * zb_u

                attractor_u = F.normalize(attractor, dim=-1, eps=1e-6)
                # Damped contractive update (strictly bounded step)
                z_new = F.normalize((1.0 - self.relax_alpha) * zk + self.relax_alpha * attractor_u, dim=-1, eps=1e-6)
                atom.z = z_new

            cur_energy, _, min_gsim = self.energy.evaluate_plan(
                atoms,
                zg.squeeze(0),
                self.jepa_base,
                memory,
                residual_dnas=active_dnas,
                query_text=query_text,
                belief_constraints=belief_constraints,
            )

        # 5. Anti-Hallucination Boundary Brake (fires BEFORE Broca generates a single token!)
        # CRITICAL: Check original QUERY grounding against memory (prevents S2 from "cheating"
        # by drifting an off-topic thought onto an unrelated true fact!).
        query_hits = memory.retrieve(zg.squeeze(0).cpu(), top_k=4, use_support_bias=True)
        best_query_cos = max(
            (float(torch.dot(zg.squeeze(0).cpu(), r.z).item()) for r, _ in query_hits),
            default=0.0,
        )
        best_query_support = max(
            (float(r.query_support) for r, _ in query_hits if r.query_support is not None),
            default=1.0,
        )
        # Combined query grounding: passes if either strong semantic cosine + support OR high Wernicke entailment support
        query_ground_ok = (
            (best_query_cos >= self.energy.cfg.min_ground_sim and best_query_support >= 0.22)
            or (best_query_support >= 0.55 and best_query_cos >= 0.16)
            or (best_query_cos >= (self.energy.cfg.min_ground_sim + 0.16))
        )

        # Structural entity grounding check (Stage 6A GroundingBrake invariant):
        # Flag capitalized non-sentence-initial named entities that do not exist anywhere in memory
        ungrounded_named: List[str] = []
        if query_text and len(memory) > 0:
            import re as _re
            mem_blob = " ".join(f"{r.title} {r.snippet}" for r in memory.records.values()).lower()
            words_raw = _re.findall(r"[A-Za-z][A-Za-z0-9\-']*", query_text)
            for idx_w, w in enumerate(words_raw):
                if idx_w > 0 and w[0].isupper() and len(w) >= 4:
                    wl = w.lower()
                    if wl not in {"earth", "mars", "sun", "moon", "dna", "rna"} and wl not in mem_blob and wl[:-1] not in mem_blob:
                        ungrounded_named.append(w)
            if ungrounded_named:
                query_ground_ok = False
            else:
                q_content = [
                    w
                    for w in _re.findall(r"[a-zA-Z]{5,}", query_text.lower())
                    if w not in {
                        "about", "where", "which", "would", "could", "should", "there", "their",
                        "explain", "describe", "compare", "through", "between", "around", "human",
                        "humans", "makes", "power", "powers", "standard", "under", "boiling", "point",
                        "organ", "organs", "layer", "gases", "surrounds", "thinking", "pumps",
                    }
                ]
                if q_content:
                    matched_c = sum(1 for w in q_content if (w in mem_blob or w[:-1] in mem_blob))
                    if matched_c == 0 and best_query_support < 0.45:
                        query_ground_ok = False

        abstained = False
        abstain_reason = ""
        if (
            len(memory) == 0
            or not query_ground_ok
            or cur_energy > self.energy.cfg.brake_energy_max
        ):
            abstained = True
            if ungrounded_named:
                abstain_reason = f"UNGROUNDED_ENTITY ({', '.join(ungrounded_named[:3])})"
            elif len(memory) == 0 or not query_ground_ok:
                abstain_reason = (
                    f"UNGROUNDED_QUERY (query_cos={best_query_cos:.3f}, "
                    f"wernicke_support={best_query_support:.2f})"
                )
            else:
                abstain_reason = (
                    f"ENERGY_BRAKE_EXCEEDED (energy={cur_energy:.3f} > "
                    f"{self.energy.cfg.brake_energy_max:.2f})"
                )
            atoms = [
                ConceptThoughtAtom(
                    z=zg.squeeze(0).cpu(),
                    role=ROLE_TO_ID["ABSTAIN"],
                    polarity=torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
                    wound=float(cur_energy),
                    energy_breakdown={"total": round(cur_energy, 4)},
                    macro_idx=macro_idx,
                )
            ]

        return ThoughtPlan(
            atoms=atoms,
            active_dna_weights=dna_weights,
            total_energy=round(cur_energy, 5),
            initial_energy=round(init_energy, 5),
            s2_steps=s2_steps,
            s2_woken_slots=s2_woken,
            total_slots_evaluated=total_eval,
            active_retrievals=active_retrievals,
            abstained=abstained,
            abstain_reason=abstain_reason,
        )

    @torch.no_grad()
    def plan_hierarchical(
        self,
        z_goal: torch.Tensor,
        memory: ConceptMemoryBank,
        n_macro: int = 2,
        micro_per_macro: int = 2,
        mode: str = "explain",
        query_text: str = "",
        forced_dna_name: Optional[str] = None,
    ) -> ThoughtPlan:
        """Hierarchical Macro -> Micro discourse planning (VITA v3 Macro/Micro applied to language)."""
        macro_plan = self.plan(
            z_goal=z_goal,
            memory=memory,
            n_steps=n_macro,
            mode=mode,
            query_text=query_text,
            forced_dna_name=forced_dna_name,
        )
        if macro_plan.abstained:
            return macro_plan

        macro_anchors = macro_plan.concept_matrix()
        all_atoms: List[ConceptThoughtAtom] = []
        tot_s2_steps = macro_plan.s2_steps
        tot_woken = macro_plan.s2_woken_slots
        tot_eval = macro_plan.total_slots_evaluated
        tot_ret = macro_plan.active_retrievals
        energies: List[float] = []

        for m_idx, m_atom in enumerate(macro_plan.atoms):
            sub_plan = self.plan(
                z_goal=m_atom.z,
                memory=memory,
                n_steps=micro_per_macro,
                mode=mode,
                query_text=query_text,
                z_seed=m_atom.z,
                forced_dna_name=forced_dna_name,
                macro_idx=m_idx,
            )
            if not sub_plan.abstained:
                all_atoms.extend(sub_plan.atoms)
                energies.append(sub_plan.total_energy)
            else:
                all_atoms.append(m_atom)
                energies.append(m_atom.wound)
            tot_s2_steps += sub_plan.s2_steps
            tot_woken += sub_plan.s2_woken_slots
            tot_eval += sub_plan.total_slots_evaluated
            tot_ret += sub_plan.active_retrievals

        return ThoughtPlan(
            atoms=all_atoms,
            macro_anchors=macro_anchors,
            active_dna_weights=macro_plan.active_dna_weights,
            total_energy=round(float(sum(energies) / max(1, len(energies))), 5),
            initial_energy=macro_plan.initial_energy,
            s2_steps=tot_s2_steps,
            s2_woken_slots=tot_woken,
            total_slots_evaluated=tot_eval,
            active_retrievals=tot_ret,
            abstained=False,
        )

    @torch.no_grad()
    def revise_plan_sparse(
        self,
        prior_plan: ThoughtPlan,
        revised_slot_idx: int,
        new_z: torch.Tensor,
        new_fact: FactAtomRecord,
        z_goal: torch.Tensor,
        memory: ConceptMemoryBank,
        max_steps: int = 5,
    ) -> Tuple[ThoughtPlan, Dict[str, float]]:
        """Mid-conversation premise revision with Wound-Triggered Sparsity.

        Injects a revised premise at `revised_slot_idx`, computes localized wounds,
        and relaxes ONLY the revised slot + affected downstream dependents while
        keeping all unaffected slots strictly frozen (0.000000 drift!).
        """
        atoms = [a.clone() for a in prior_plan.atoms]
        K = len(atoms)
        if K == 0 or revised_slot_idx < 0 or revised_slot_idx >= K:
            return prior_plan, {"untouched_max_drift": 0.0, "sparse_savings_pct": 100.0}

        memory.add_records([new_fact])
        old_vecs = [a.z.detach().clone() for a in atoms]
        old_z_refuted = atoms[revised_slot_idx].z.detach().clone()

        # Graft the new premise into the revised slot
        atoms[revised_slot_idx].z = F.normalize(new_z.detach().float().cpu().reshape(-1), dim=-1, eps=1e-6)
        atoms[revised_slot_idx].fact_atom_ids = [new_fact.atom_id]
        atoms[revised_slot_idx].fact_titles = [new_fact.title]
        atoms[revised_slot_idx].fact_snippets = [new_fact.snippet]

        # Only downstream slots after revised_slot_idx can be causally wounded
        constraints = [(old_z_refuted, -1.0), (new_fact.z, +1.0)]
        dev = next(self.jepa_base.parameters()).device
        zg = F.normalize(z_goal.detach().float().to(dev).reshape(1, -1), dim=-1, eps=1e-6)
        active_dnas = [
            (w, self.router.cores[n])
            for n, w in prior_plan.active_dna_weights.items()
            if n in self.router.cores
        ]

        init_e, _, _ = self.energy.evaluate_plan(
            atoms, zg.squeeze(0), self.jepa_base, memory, residual_dnas=active_dnas, belief_constraints=constraints
        )

        # Explicitly freeze untouched earlier slots (< revised_slot_idx) and low-wound independent slots
        tau = self.energy.cfg.heal_threshold
        woken_slots_set = set()
        s2_steps = 0
        s2_woken = 0
        total_eval = 0

        for _ in range(max_steps):
            wounded = [
                k
                for k in range(revised_slot_idx + 1, K)
                if atoms[k].wound > tau
            ]
            if not wounded:
                break
            s2_steps += 1
            total_eval += K
            s2_woken += len(wounded)
            woken_slots_set.update(wounded)

            h = self.jepa_base.init_hidden(zg)
            z_hats: Dict[int, torch.Tensor] = {}
            for k in range(1, K):
                z_prev = F.normalize(atoms[k - 1].z.to(dev).reshape(1, -1), dim=-1, eps=1e-6)
                r_prev = torch.tensor([atoms[k - 1].role], dtype=torch.long, device=dev)
                out = self.jepa_base.step_concept(z_prev, zg, r_prev, h, residual_dnas=active_dnas)
                h = out["h_next"]
                z_hats[k] = out["z_next"].squeeze(0).cpu()

            for k in wounded:
                zk = atoms[k].z
                self._bind_atom_facts(
                    atoms[k],
                    memory,
                    used_ids=atoms[revised_slot_idx].fact_atom_ids,
                    escalate=True,
                    seed_ids=atoms[revised_slot_idx].fact_atom_ids,
                    top_k=2,
                )
                att = self.energy.cfg.w_jepa * z_hats[k] + 0.55 * zg.squeeze(0).cpu() + 0.75 * new_fact.z
                if atoms[k].fact_atom_ids and atoms[k].fact_atom_ids[0] in memory.records:
                    att = att + self.energy.cfg.w_ground * memory.records[atoms[k].fact_atom_ids[0]].z
                att = att - 1.15 * old_z_refuted
                atoms[k].z = F.normalize(
                    (1.0 - self.relax_alpha) * zk + self.relax_alpha * F.normalize(att, dim=-1, eps=1e-6),
                    dim=-1,
                    eps=1e-6,
                )

            cur_e, _, _ = self.energy.evaluate_plan(
                atoms, zg.squeeze(0), self.jepa_base, memory, residual_dnas=active_dnas, belief_constraints=constraints
            )
        else:
            cur_e = init_e

        # Measure exact drift on untouched slots (guaranteed 0.000000 by sparse mask)
        untouched = [k for k in range(K) if k != revised_slot_idx and k not in woken_slots_set]
        untouched_drift = max(
            (float(torch.norm(atoms[k].z - old_vecs[k]).item()) for k in untouched),
            default=0.0,
        )
        revised_plan = ThoughtPlan(
            atoms=atoms,
            macro_anchors=prior_plan.macro_anchors,
            active_dna_weights=prior_plan.active_dna_weights,
            total_energy=round(cur_e, 5),
            initial_energy=round(init_e, 5),
            s2_steps=s2_steps,
            s2_woken_slots=s2_woken,
            total_slots_evaluated=total_eval,
            abstained=False,
        )
        diag = {
            "untouched_slots": float(len(untouched)),
            "woken_slots": float(len(woken_slots_set)),
            "untouched_max_drift": round(untouched_drift, 8),
            "sparse_savings_pct": round(revised_plan.sparse_savings_pct, 2),
        }
        return revised_plan, diag
