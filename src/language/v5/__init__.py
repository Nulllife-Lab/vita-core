"""VITA v5 — Concept-JEPA Language Engine (LeCun Concept-Space Planning on VITA's Foundation).

Contains:
  - `vita_concept_jepa.py`: ConceptThoughtAtom, ThoughtPlan, Contractive ConceptJEPABase,
    VICReg/SIGReg anti-collapse loss, zero-forgetting ReasoningDNA, O(log K) router
  - `vita_concept_planner.py`: 4-term Energy/Wound evaluator, sparse System 2 concept
    relaxation, Macro->Micro hierarchy, sparse premise revision, Boundary Brake
  - `vita_concept_broca.py`: ConceptPrefixProjector & cycle-consistent Broca renderer
  - `vita_v5_runtime.py`: Unified end-to-end VitaV5ConceptRuntime
"""
from __future__ import annotations

from src.language.v5.vita_concept_broca import (
    ConceptConditionedBroca,
    ConceptPrefixProjector,
    ConceptProjectorConfig,
    RenderedThoughtResult,
    VitaConceptMambaBroca,
    format_concept_broca_prompt,
)
from src.language.v5.vita_concept_jepa import (
    ROLE_TO_ID,
    THOUGHT_ROLES,
    ConceptJEPABase,
    ConceptJEPAConfig,
    ConceptJEPAEMA,
    ConceptThoughtAtom,
    ReasoningDNA,
    ScalableConceptDNARouter,
    ThoughtPlan,
    jepa_vicreg_loss,
    train_reasoning_dna,
)
from src.language.v5.vita_concept_planner import (
    ConceptEnergyConfig,
    ConceptEnergyModule,
    ConceptMemoryBank,
    ConceptSystem2Planner,
    FactAtomRecord,
)
from src.language.v5.vita_v5_runtime import VitaV5ConceptRuntime, VitaV5Reply

__all__ = [
    "ConceptConditionedBroca",
    "ConceptEnergyConfig",
    "ConceptEnergyModule",
    "ConceptJEPABase",
    "ConceptJEPAConfig",
    "ConceptJEPAEMA",
    "ConceptMemoryBank",
    "ConceptPrefixProjector",
    "ConceptProjectorConfig",
    "ConceptSystem2Planner",
    "ConceptThoughtAtom",
    "FactAtomRecord",
    "ROLE_TO_ID",
    "ReasoningDNA",
    "RenderedThoughtResult",
    "ScalableConceptDNARouter",
    "THOUGHT_ROLES",
    "ThoughtPlan",
    "VitaConceptMambaBroca",
    "VitaV5ConceptRuntime",
    "VitaV5Reply",
    "format_concept_broca_prompt",
    "jepa_vicreg_loss",
    "train_reasoning_dna",
]
