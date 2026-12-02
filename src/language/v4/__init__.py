"""VITA v4 — Learned Post-Transformer Biological Language Organs (Wernicke & Broca).

Contains:
  - `vita_wernicke.py`: Contractive BiGRU/SSM comprehension, 256-D concept embeddings, polarity head
  - `vita_broca.py`: Contractive GRU + FiLM + Fact-Atom Pointer/Copy Gate speech motor core
  - `vita_mamba_broca.py`: Pretrained Mamba SSM + LoRA adapter + parallel O(log L) scan
  - `vita_v4_runtime.py`: Lazy-loading runtime integrating v4 organs into VITA-Chat 1M
"""
from __future__ import annotations

from src.language.v4.vita_broca import BROCA_INTENTS, BrocaConfig, VitaBrocaMotorCore
from src.language.v4.vita_v4_runtime import VitaV4NeuralRuntime, WernickeScore
from src.language.v4.vita_wernicke import POLARITY_LABELS, VitaWernickeEncoder, WernickeConfig

__all__ = [
    "BROCA_INTENTS",
    "BrocaConfig",
    "POLARITY_LABELS",
    "VitaBrocaMotorCore",
    "VitaV4NeuralRuntime",
    "VitaWernickeEncoder",
    "WernickeConfig",
    "WernickeScore",
]
