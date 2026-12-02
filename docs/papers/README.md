# The VITA Research Series (Chronological 4-Paper Program)

**Author:** Francis Renzaho (`frank@nulllife.dev`)  
**Repository:** [https://github.com/Nulllife-Lab/vita-core](https://github.com/Nulllife-Lab/vita-core)

This directory organizes the **VITA** research program into its **exact chronological 4-paper lineage** — showing how mechanistically dissecting **Growing Neural Cellular Automata** uncovered three universal mathematical laws of growth and repair, which led to a new post-Transformer architecture (**VITA Core `v1–v5`** in native Rust + Vulkan), which in turn unlocked **Wolfram’s Open Problems (`W1–W5`)**, **zero-label effective physics discovery (`P1.1–P1.5`, `P2.3`)**, and **trillion-scale GPU ruliology & discrete 3+1D spacetime screening (`P2.4–P4.1D`)**.

---

## Intellectual Lineage & Core Credits

Every breakthrough in this series builds openly on prior foundational work:
- **Growing Neural Cellular Automata (Mordvintsev, Randazzo, Niklasson & Levin, *Distill*, 2020):** Made biological growth and self-repair transparent enough to reverse-engineer into exact mathematical laws (Paper 1).
- **JEPA & World Models (LeCun, 2022) + Selective State Spaces (Gu & Dao, *Mamba*, 2023):** Inspired VITA’s concept-space prediction, energy-based System-2 planning, and `O(1)` native Vulkan rendering (Paper 2).
- **A New Kind of Science, Ruliology & Observer Theory (Wolfram, 1985–2024) + Renormalization Group (Wilson, 1971):** Framed inverse-rule compilation, pockets of reducibility, bounded observers, and empirical universality classes (Papers 3 & 4).
- **Ollivier–Ricci Discrete Geometry (Ollivier, 2009) & Causal Dynamical Triangulations (Ambjørn, Jurkiewicz & Loll, 2005):** Provided exact discrete curvature rulers and the theoretical context for UV spectral dimensional reduction (Paper 4).

---

## The 4-Paper Series

| # | Markdown Source | Submission PDF | Title & Core Scope |
| :---: | :--- | :---: | :--- |
| **Paper 1** | [`PAPER_01_GROWING_NCA_FOUNDATIONS.md`](PAPER_01_GROWING_NCA_FOUNDATIONS.md) | [**`PDF` (11 pp.)**](pdf/VITA_Paper_01_Growing_NCA_Foundations.pdf) | **Reverse-Engineering Growth and Self-Repair: Ten Quantitative Laws from Growing Neural Cellular Automata and Three General Principles of Adaptive Computation** *(All 31 Distill NCAs → 10 Quantitative Laws → 3 General Principles → Training-Free DNA Compiler → S1/S2 & ARC-AGI → Continual RGB DNA Discovery)* |
| **Paper 2** | [`PAPER_02_VITA_CORE_V5_AND_ROBOTICS.md`](PAPER_02_VITA_CORE_V5_AND_ROBOTICS.md) | [**`PDF` (12 pp.)**](pdf/VITA_Paper_02_VITA_Core_v5_and_Robotics.pdf) | **VITA Core (`v1–v5`): A Post-Transformer Living World-Model Architecture for Zero-Forgetting Articulated Robotics and Pure Rust + Vulkan Concept-Space Language** *(5 MuJoCo Robots incl. 14-DOF `250 Hz` MicroDuck + `0.0%` Forgetting HyperDNA + Pure Rust/Vulkan Concept-JEPA & Native 24-Layer `Mamba-130M` + 1M `.vita_db`)* |
| **Paper 3** | [`PAPER_03_WOLFRAM_AND_EFFECTIVE_PHYSICS.md`](PAPER_03_WOLFRAM_AND_EFFECTIVE_PHYSICS.md) | [**`PDF` (11 pp.)**](pdf/VITA_Paper_03_Wolfram_and_Effective_Physics.pdf) | **Bounded Observers, Pockets of Computational Reducibility, and Effective Laws of Real Physics: Solving Wolfram Open Problems (`W1–W5`) and Mapping Many-to-One Renormalization Universality** *(W1–W5 + Gray–Scott, Navier–Stokes, Active Matter, KdV, Robotics + `12×12` Empirical RG Matrix)* |
| **Paper 4** | [`PAPER_04_VULKAN_RULIOLOGY_AND_3D_SPACETIME.md`](PAPER_04_VULKAN_RULIOLOGY_AND_3D_SPACETIME.md) | [**`PDF` (11 pp.)**](pdf/VITA_Paper_04_Vulkan_Ruliology_and_3D_Spacetime.pdf) | **Trillion-Scale Ruliology and Closed-Loop 3+1D Discrete Spacetime on Consumer Rust + Vulkan Hardware** *(Exhaustive `262,144` 2D at `2.31T/s` + $2^{53}$ 3D Evo + `1M` & `25.34T` Labeled Hypergraphs + Null-Controlled Known-Physics Lab + Leaf-Free `d_s → 2.90–3.04` Closure)* |

### Rebuilding the Submission PDFs Locally

```powershell
# One-time: cache KaTeX v0.16.11 CSS/JS/WOFF2 fonts offline in tools/_katex/
.venv\Scripts\python.exe tools\fetch_katex.py

# Render all four publication-grade submission PDFs into docs/papers/pdf/ (100% offline)
.venv\Scripts\python.exe tools\build_paper_pdfs.py
```

---

## Acknowledgments

The author acknowledges **Google AI models** for interactive research assistance, Rust/WGSL/Python engineering support, and manuscript preparation across the four-paper series. All research direction, experimental verification, and scientific responsibility remain solely with the author (**Francis Renzaho**).
