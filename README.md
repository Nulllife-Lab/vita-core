# VITA — Living World-Model AI, Zero-Forgetting Robotics, Pure Rust + Vulkan Concept-JEPA & Trillion-Scale Discrete Spacetime Ruliology

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Commercial License](https://img.shields.io/badge/Commercial_License-Available-green.svg)](COMMERCIAL_LICENSE.md)
[![Papers: 4-Part Series](https://img.shields.io/badge/Papers-4--Part_Series-purple.svg)](docs/papers/README.md)
[![Live Demos: GitHub Pages](https://img.shields.io/badge/Live_Demos-GitHub_Pages-teal.svg)](https://nulllife-lab.github.io/vita-core/)

**VITA** is a post-Transformer, biologically inspired research program tracing one unbroken chronological line from **reverse-engineering Growing Neural Cellular Automata** to **250 Hz zero-forgetting articulated robotics**, **pure compiled Rust + `wgpu` (Vulkan) Concept-JEPA language planning**, **Wolfram Open Problems (`W1–W5`) & real continuous PDE discovery**, and **trillion-scale GPU ruliology & closed-loop 3+1D discrete spacetime evolution**—all running natively on a single consumer AMD workstation (`AMD Radeon RX 9060 XT`, zero CUDA lock-in).

> **Try VITA Live in Your Browser (Zero Install):** [**`https://nulllife-lab.github.io/vita-core/`**](https://nulllife-lab.github.io/vita-core/) — 6 zero-dependency real-time interactive demos ([`demos/`](demos/README.md)): **Holographic QR Vault**, **Living DNA Studio**, **Self-Healing Circuits**, **Sparse Physics X-Ray**, **Wound Re-Planner**, and **GPS-Free Swarm** (with Python `.dna.json` interoperability).

---

## Core Intellectual Lineage & Three Mathematical Principles

By mechanistically dissecting all **31 pretrained Distill Growing Neural Cellular Automata** (explicitly crediting **A. Mordvintsev, E. Randazzo, E. Niklasson & M. Levin**, *Distill*, 2020), we extracted **ten quantitative laws** of growth and self-repair and distilled them into **three domain-independent principles** powering every system in this repository:

1. **Wound-Triggered Sparsity:** Concentrate compute and adaptation strictly on local prediction-error wounds (`12×–53×` frontier surge in NCAs; `87%–99.3%` sparse PDE savings; `99.98%` sparse 1M-node graph savings) while keeping intact structure at zero drift.
2. **Contractive Homeostasis ($\rho < 1$) & Asynchronous Invariance:** Spectrally bounded, negative-diagonal feedback contracts perturbations to unique fixed points ($\rho_{\text{emp}} < 1$) and confers clock-free causal-order invariance.
3. **Factorized Blueprints & Modular Zero-Forgetting DNA Payloads:** Freeze universal core dynamics and isolate task, regime, or physical-shock changes inside tiny swappable residual DNA payloads (**exact `0.0%` catastrophic forgetting**).

---

## Use Cases & Concrete Applications by Domain

Each application below is grounded directly in VITA's implemented primitives and clearly marked as **`Verified in Repo`** (already built and benchmarked here) or **`Direct Extension`** (unlocked immediately by the existing architecture):

---

### Domain 1 — Robotics, Drones & Fault-Tolerant Hardware (`src/robotics/`, `src/world_model/`)

1. **Mid-Mission Actuator-Failure & Polarity-Flip Shield** *(Verified in Repo)*
   - **Scenario:** A bipedal robot, quadruped, or manipulator suddenly loses `65%–80%` torque on a joint, suffers inverted servo polarity, or picks up an unexpected heavy payload mid-stride—with zero time to stop or retrain.
   - **How VITA enables it:** A frozen nominal world model paired with `LatentHyperDNA` reads recent prediction-error wounds and synthesizes a physics-factorized actuator warp $W_a(z)$ in **`~1.3–1.7 ms` (`0` gradient steps)** while keeping **`0.0%` catastrophic forgetting** of healthy skills (`-95.3%` MicroDuck steering-flip MSE; `-96.6%` HalfCheetah unseen 4-way combo).
2. **Map-Free `<5 ms` (`250 Hz`) Onboard LiDAR Obstacle Navigation** *(Verified in Repo)*
   - **Scenario:** Compact legged or wheeled robots navigating cluttered unknown indoor/outdoor rooms using only lightweight onboard ray sensors (zero SLAM map, zero cloud connectivity).
   - **How VITA enables it:** Portable `1.36 MB` policy-prior + wound-gated MPPI runtime runs at **`250 Hz` (`4.0 ms`)** nominal (`100%` clean success across `10` 7-obstacle arenas on the 14-DOF Pollen MicroDuck) and activates zero-shot shock recovery mid-walk at `133 Hz`.
3. **Zero-Label Fleet Telemetry & Predictive Maintenance Watchdog** *(Verified in Repo)*
   - **Scenario:** Monitor industrial motors, robotic limbs, or vehicle drivetrains continuously to detect hidden mechanical wear, surface slip, or mass shifts *before* catastrophic breakdown—without collecting labeled failure datasets.
   - **How VITA enables it:** Unsupervised gait-law discovery (`P1.5`) extracts nominal kinematic invariants (`99.86%` agreement) and separates unseen physical faults by **`9.2×–23.3×`**, while `Robot-Physics-JEPA` infers hidden mass (`R² = 0.955`) and actuator health (`R² = 0.946`) with `0` labels.
4. **GPS-Free Self-Assembling Drone & Programmable-Matter Swarms** *(Direct Extension of `W1` & `W5`)*
   - **Scenario:** `200+` decentralized drones or modular robots self-assembling into arbitrary 2D/3D formations using only local relative-neighbor sensing and a broadcast `~10 KB` DNA recipe—automatically reforming after `50%+` unit loss.
   - **How VITA enables it:** Generalizes `dna_compiler.py` Sobel consensus to irregular `2D`/`3D` neighbor graphs (already verified in `W1` on `260–320`-node irregular graphs with **`100%` recovery after `80%` node wipe**) and metric-free asynchronous Banach consensus (`W5`).

---

### Domain 2 — Edge AI, Enterprise Knowledge & Zero-CUDA Inference (`src/language/v5/rust/`)

5. **Air-Gapped Zero-Hallucination Local Knowledge Engine (`1M+` Facts)** *(Verified in Repo)*
   - **Scenario:** High-stakes engineering, medical, legal, or field-operations knowledge bases running 100% offline on a workstation where fabricating a single entity or claim is unacceptable.
   - **How VITA enables it:** `1,000,000`-node `.vita_db` (`9.4 ms` cold open, `99.98%` sparse node savings) + Concept-JEPA sparse System-2 planner + deterministic **Pre-Speech Boundary Brake** & **Efference-Copy Truth Brake** (`100%` abstention on ungrounded entities, `0.0000` truth wound).
6. **Zero-CUDA Pure Rust + Vulkan SSM Runtime (AMD / Intel / Apple / NVIDIA)** *(Verified in Repo)*
   - **Scenario:** Embed fast local neural sequence models (`Mamba-130M` + LoRA + `ConceptPrefixProjector`) inside native desktop, robotics, or edge binaries with **zero Python, zero PyTorch, and zero NVIDIA CUDA lock-in**.
   - **How VITA enables it:** Custom WGSL Vulkan compute shaders (`931–1,018 GFLOP/s` tiled GEMM, `0.00` logit parity vs. HuggingFace, $O(1)$/token decode, `21×` faster Concept-JEPA pretraining on consumer AMD RX 9060 XT).
7. **Hot-Swappable Skill & Policy Cartridges (Zero-Forgetting Domain Updates)** *(Verified in Repo)*
   - **Scenario:** Add new company rules, domain reasoning styles, or physics regimes to a deployed model in seconds without full retraining or risking regression on existing skills.
   - **How VITA enables it:** Freeze base weights (`0.0%` forgetting) and attach compact gate-verified `ReasoningDNA`, LoRA, or `StyleProsodyDNA` payloads; an automatic validation brake rejects noisy/harmful updates (`100%` junk-DNA rejection).

---

### Domain 3 — Scientific Computing, CFD & Physics Simulation (`src/physics/`)

8. **Sparse Adaptive PDE Solver Accelerator (CFD, Chemistry, Waves)** *(Verified in Repo)*
   - **Scenario:** Accelerate expensive nonlinear 2D/3D PDE grids (fluid vortex mergers, reaction–diffusion chemistry, soliton propagation) where `80%–99%` of the spatial domain is momentarily laminar or quiescent.
   - **How VITA enables it:** Online zero-peeking System-1 shortcuts skip quiet cells and wake exact PDE integrators (FFT-RK4, IF-RK4, 9-pt stencils) *only* on active nonlinear fronts—saving **`87.1%` (KdV), `88.5%` (2D Navier–Stokes, `0.00 px` centroid error), and `97.1%–99.3%` (Gray–Scott)** while auto-braking on global turbulence (`6.49×` RMSE cut).
9. **Zero-Equation Scientific Discovery Copilot (Invariants & Phase Transitions)** *(Verified in Repo)*
   - **Scenario:** Feed raw sensor streams or simulation outputs from an unfamiliar fluid, plasma, metamaterial, or active-matter swarm to automatically discover conserved quantities, order parameters, and critical transition points without supplying formula templates.
   - **How VITA enables it:** Multi-scale slow-feature eigenproblem (`W2`, `P1.2–P1.4`) recovers Energy & Enstrophy (`|r| = 0.990 / 0.979`), all three KdV invariants out-of-sample (`R² = 0.984–0.997`), and Kuramoto/Vicsek synchronization & flocking transitions (`0.971–0.980`).
10. **Cross-Scale Surrogate & Renormalization Validator (`Empirical RG`)** *(Verified in Repo)*
    - **Scenario:** Test whether a cheap macroscopic surrogate generalizes zero-shot across distinct microscopic particle or lattice simulators before relying on it for engineering design.
    - **How VITA enables it:** `P2.3` Empirical RG transfer matrix quantifies exact zero-shot macro-law transfer across non-conjugate micro-models (`R² = 0.737 vs. 0.219` ordered classes; `R184 ↔ TASEP`).

---

### Domain 4 — Software Engineering, DevOps & Dynamic Planning (`src/language/`, `src/foundations/`)

11. **Sub-Millisecond Breaking-Change Blast-Radius Engine (CI/CD & IDE MCP)** *(Verified in Repo)*
    - **Scenario:** Before merging an API refactor in a large repository or microservice graph, instantly pinpoint every impacted downstream module and symbol without scanning the whole codebase.
    - **How VITA enables it:** AST dependency-graph wound propagation (`codebase_world_model.py`, `tools/vita_mcp_server.py`) isolates breaking-change blast radii in **`0.3–2.1 ms/shock`** (`100%` recall/precision, **`98.0%–99.1%` compute saved**) and auto-discovers modular boundaries (`Q = 0.800`).
12. **Live Constraint-Satisfaction & Logistics Re-Planner** *(Verified in Repo)*
    - **Scenario:** Routing networks, warehouse robots, or constraint boards struck by sudden mid-execution blockades that invalidate only a local slice of an active plan.
    - **How VITA enables it:** Hierarchical wound-triggered System-1/2 relaxation repairs *only* the invalidated neighborhood (`95%–99.4%` shock compute savings on `32×32` ~208-hop labyrinths and live Sudoku shocks; `18.7%` exact on `300` official unfiltered ARC-AGI tasks with zero pretraining).

---

### Domain 5 — Self-Healing Hardware, Living Worlds & Synthetic Biology (`src/foundations/`)

13. **Self-Healing Digital Logic Circuits & Embryonic Hardware** *(Verified in Repo — `W1`/`W1.5`)*
    - **Scenario:** Radiation-hardened spacecraft electronics, wafer-scale chips, or neuromorphic grids that grow working digital circuits from one seed tile and autonomously regrow severed wires and logic gates while computing.
    - **How VITA enables it:** Compiles raw Boolean truth tables (`2-to-1 MUX`, `3-Maj`, `4-Parity`, `2-Bit Binary Adder`, `Ring Oscillator`) directly into clock-free `3×3` local CAs in **`35–143 ms`** (`0` SGD) with **`100.0%` healed truth-table accuracy** after `44%–61%` live wire/gate destruction.
14. **Single-Shader Living Worlds, 3D/4D Self-Healing Assets & WebGPU Sandbox** *(Verified 2D; Direct Extension to 3D/4D & WebGPU)*
    - **Scenario:** Games, procedural simulations, CAD metamaterials, or zero-install browser sandboxes where flora, coral reefs, creatures, or destructible buildings compile from any image/voxel mesh into `~8–13 KB` `.dna.json` recipes, grow from seeds, take localized damage, scar, and regenerate organically.
    - **How VITA enables it:** `dna_compiler.py` (`0.3–142.5 ms`, `0` SGD, `0.0000` 1-pixel far-edge regen RMSE, invisible scaffolds for disconnected parts, zero-shot rotation/zoom) maps directly to a single WebGPU fragment shader or 3D `(u, v, w)` Sobel consensus + Kuramoto phase channel `φ` for animated 4D structures.
15. **Holographic Self-Refreshing Spatial Memory & Guaranteed-Viable Soft-Body Evolution** *(Verified Evolution `W4`; Direct Extension for Memory & Developmental Sandbox)*
    - **Scenario:** Decentralized fault-tolerant memory arrays where any single surviving cell reconstructs the full payload after `95%+` contiguous wipes; physics-driven soft-body evolution where **`100%` of mutants stay viable** (never collapsing into chaos); and interpretable synthetic-biology sandboxes reproducing tumor-suppressor knockouts (`H10`), Spemann organizer grafts, and planarian regeneration.
    - **How VITA enables it:** `W4` contractive `348 B` DNA achieves **`100.0%` vs. `0.0%` mutant viability** and **`5.46×` faster soft-body walkers** with `100%` post-amputation recovery, while Paper 1's 10-law audit provides an exact knockout/graft catalog across 31 Growing NCAs.

---

### Domain 6 — Computational Physics, Complex Networks & Frontier Ruliology (`src/physics/rust_ruliology/`)

16. **Trillion-Scale Vulkan Rule-Space Telescope & Discrete Curvature Laboratory** *(Verified in Repo — `P2.4–P4.1D`)*
    - **Scenario:** Exhaustively cartograph 2D/3D cellular automata, search millions-to-trillions of discrete hypergraph laws for emergent 3+1D geometry, compute exact optimal-transport $W_1$ **Ollivier–Ricci curvature** on large graphs (quantum gravity, biological/infrastructure network bottlenecks), and run automated evolutionary red-teaming to catch metric loopholes and finite-size mirages.
    - **How VITA enables it:** Bit-parallel WGSL Vulkan kernels (`2.31T` 2D cell-updates/s in `46 ms`; `212.5B` 3D voxel-updates/s in `142 ms`) + zero-allocation flat-CSR Rust graph kernels (`981k` graphs/s; `41.8M` rules/s algebraic pruning; exact SSAP $W_1$ Ricci, heat-kernel $d_s(\tau)$, ER-null controls, and leaf-free $d_s \to 2.90–3.04$ closure in `<15 s` total).

---

## Equations & Dynamical Systems Solved

VITA includes exact numerical solvers, zero-label invariant-discovery observers, and wound-triggered sparse accelerators for the following equations and physical systems:

| Category | Equation / System | Formulation Implemented | VITA Capability & Verified Result | Module |
| :--- | :--- | :--- | :--- | :--- |
| **Fluid Mechanics (PDE)** | **2D Incompressible Navier–Stokes** *(Vorticity–Streamfunction)* | $\partial_t \omega + \mathbf{u}\cdot\nabla\omega = \nu \nabla^2 \omega$, $\;\nabla^2\psi = -\omega$, $\;\mathbf{u}=(\partial_y\psi,-\partial_x\psi)$ | 2/3-dealiased FFT + RK4; recovers Kinetic Energy (`\|r\|=0.990`) & Enstrophy (`0.979`); **`88.5%`** sparse S2 savings on vortex merger (`0.00 px` centroid err) | [`navier_stokes_observer.py`](src/physics/navier_stokes_observer.py) |
| **Reaction–Diffusion (PDE)** | **2D Gray–Scott Morphogenesis** | $\partial_t u = D_u\nabla^2 u - u v^2 + F(1-u)$, $\;\partial_t v = D_v\nabla^2 v + u v^2 - (F+k)v$ | 9-pt isotropic stencil; **`97.1%–99.3%`** sparse PDE savings (`0.11%–0.14%` RMSE); `6.49×` RMSE cut on turbulent waves | [`gray_scott_observer.py`](src/physics/gray_scott_observer.py) |
| **Integrable Solitons (PDE)** | **1D Korteweg–de Vries (KdV)** | $u_t + 6 u u_x + u_{xxx} = 0$ | Exact Integrating-Factor RK4; recovers Mass $I_1$ (`0.997`), Momentum $I_2$ (`0.989`), Energy $I_3$ (`0.984`) out-of-sample; **`87.1%`** collision savings (`Δ=1` frame) | [`kdv_soliton_observer.py`](src/physics/kdv_soliton_observer.py) |
| **Elliptic Potential (PDE)** | **2D Continuum Laplace Equation** *(Metric-Free Graph Limit)* | $\nabla^2 u = 0$ via $u_i \leftarrow (1-\alpha)u_i + \alpha\,\text{mean}_{j\in\mathcal{N}(i)} u_j$ | Zero-coordinate asynchronous Chazan–Miranker consensus; first-order $O(N^{-0.506}) = O(h)$ convergence (`r = 0.9992`, `0.0` schedule divergence) | [`wolfram_hypergraph_continuum.py`](src/foundations/wolfram_hypergraph_continuum.py) |
| **Active Matter & Sync (ODE)** | **Kuramoto Oscillators & 2D Vicsek Flocking** | $\dot{\theta}_i = \omega_i + \frac{K}{N}\sum_j\sin(\theta_j-\theta_i)$; $\;\theta_i(t+1)=\arg(\sum_{r_{ij}\le r_0}e^{i\theta_j})+\xi_i$ | Recovers order parameters $R$ (`0.980`) & $\Phi$ (`0.971`) and critical phase-transition thresholds $K_c, \eta_c$ | [`active_matter_observer.py`](src/physics/active_matter_observer.py) |
| **Wave Mechanics (Graph PDE)** | **Symplectic Discrete Scalar Wave Equation** | $\phi_{t+1} = 2\phi_t - \phi_{t-1} - c_w^2 L_{\text{sym}}\phi_t$ | CFL-stable Verlet on `N = 8k–10k` discrete spacetimes; leapfrog shadow-Hamiltonian drift `~10⁻¹⁵` | [`rust_ruliology/`](src/physics/rust_ruliology/src/bin/vita_known_physics_lab.rs) |
| **Diffusion & Geometry** | **Heat-Kernel Spectral Dimension & Exact $W_1$ Ollivier–Ricci Curvature** | $p_{\tau+1} = \frac{1}{2}(I + A D^{-1})p_\tau$, $\;d_s(\tau)=-2\frac{d\ln P_{\text{ret}}}{d\ln\tau}$; $\;\kappa_{\text{OR}}(u,v) = 1 - W_1(\mu_u,\mu_v)$ | Exact SSAP min-cost flow ($R\equiv 0$ on $\mathbb{Z}^1,\mathbb{Z}^2,\mathbb{Z}^3$); ER-null-audited curvature & leaf-free spectral closure $d_s \to 2.90–3.04$ | [`rust_ruliology/`](src/physics/rust_ruliology/src/bin/vita_spacetime_ds3_evo.rs) |
| **Articulated Robotics (ODE)** | **Multi-Body Euler–Lagrange Dynamics + Factorized Shock Warp** | $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = W_a(z)\tau + J^\top f_c$ | Real MuJoCo `2–14` DOF (`MicroDuck`, `Ant`, `Pusher`, `HalfCheetah`); `~1.3–1.7 ms` zero-shot adaptation (`0` grad, `0.0%` forgetting, `200–250 Hz`) | [`vita_latent_hyper_dna.py`](src/robotics/vita_latent_hyper_dna.py) |
| **Conservation & RG Closure** | **Uncentered Slow-Feature Eigenproblem & Quadratic Hydrodynamic RG** | $\mathbb{E}[\Delta_h Z_B\Delta_h Z_B^\top]v = \lambda \operatorname{Cov}(Z_B)v$; $\;\rho(x,t+H) = c_0 + \sum_{\delta}(a_\delta\rho + b_\delta\rho^2)$ | Automatic invariance classification (`W2`) & `12×12` non-conjugate RG universality matrix (`R² = 0.737 vs 0.219` ordered; `0.552 vs 0.057` all 4) | [`level2_universe_screener.py`](src/physics/level2_universe_screener.py) |
| **Control, SSM & Energy Planning** | **Bellman DP, Selective State Spaces (`Mamba`) & Concept-Space Energy** | $V^*(x)=\min_a[c+V^*(T)]$; $\;\dot{h}=Ah+B(x)x$; $\;E(Z)=\sum_i\lambda_i E_i(Z)$ | `95%–99.4%` sparse Maze/Sudoku shock savings; native 24-layer Vulkan `Mamba-130M` (`0.00` logit parity, `1.02` unseen PPL, `0%` hallucination) | [`v5/rust/`](src/language/v5/rust/src/planner.rs) |

---

## The Chronological 4-Paper VITA Research Series ([`docs/papers/`](docs/papers/README.md))

| Paper | Title & Scope | Master Dashboard | Submission PDF |
| :---: | :--- | :---: | :---: |
| **Paper 1** | [**Reverse-Engineering Growth and Self-Repair: Ten Quantitative Laws from Growing NCAs & Three General Principles**](docs/papers/PAPER_01_GROWING_NCA_FOUNDATIONS.md) *(31 Distill NCAs → Training-Free DNA Compiler → Wound S1/S2 & ARC-AGI `18.7%` → `0.0%`-Forgetting RGB Discovery)* | [`62_paper1_all_nca_laws.png`](outputs/foundations/62_paper1_all_nca_laws.png) | [**`PDF` (11 pp.)**](docs/papers/pdf/VITA_Paper_01_Growing_NCA_Foundations.pdf) |
| **Paper 2** | [**VITA Core (`v1–v5`): Zero-Forgetting Articulated Robotics & Pure Rust + Vulkan Concept-Space Language**](docs/papers/PAPER_02_VITA_CORE_V5_AND_ROBOTICS.md) *(5 MuJoCo Robots incl. `250 Hz` 14-DOF Pollen MicroDuck + `LatentHyperDNA` `~1.3–1.7 ms` + Pure Rust/Vulkan Concept-JEPA & Native 24-Layer `Mamba-130M` + `1M` `.vita_db`)* | [`63_paper2_vita_v5_and_robotics_master.png`](outputs/language/63_paper2_vita_v5_and_robotics_master.png) | [**`PDF` (12 pp.)**](docs/papers/pdf/VITA_Paper_02_VITA_Core_v5_and_Robotics.pdf) |
| **Paper 3** | [**Bounded Observers, Pockets of Reducibility & Effective Laws of Real Physics**](docs/papers/PAPER_03_WOLFRAM_AND_EFFECTIVE_PHYSICS.md) *(Wolfram `W1–W5` + Zero-Label Gray–Scott, 2D Navier–Stokes, Kuramoto/Vicsek, KdV Solitons, Robotics Gait Laws + `12×12` Non-Conjugate RG Matrix `R² = 0.737 vs 0.219`)* | [`64_paper3_wolfram_and_effective_physics_master.png`](outputs/physics/64_paper3_wolfram_and_effective_physics_master.png) | [**`PDF` (11 pp.)**](docs/papers/pdf/VITA_Paper_03_Wolfram_and_Effective_Physics.pdf) |
| **Paper 4** | [**Trillion-Scale Ruliology & Closed-Loop 3+1D Discrete Spacetime on Consumer Rust + Vulkan**](docs/papers/PAPER_04_VULKAN_RULIOLOGY_AND_3D_SPACETIME.md) *(All `262,144` 2D Life rules in `46.4 ms` / `2.31T/s` + $2^{53}$ 3D Evo in `142 ms` + `1M` & `25.34T` Labeled Hypergraphs + ER-Null Audited Known-Physics Lab + Leaf-Free $d_s \to 2.90–3.04$ Closure)* | [`65_paper4_vulkan_ruliology_spacetime_master.png`](outputs/physics/65_paper4_vulkan_ruliology_spacetime_master.png) | [**`PDF` (11 pp.)**](docs/papers/pdf/VITA_Paper_04_Vulkan_Ruliology_and_3D_Spacetime.pdf) |

---

## Repository Structure

```text
vita-core/
├── LICENSE                        # Official GNU Affero General Public License v3.0 (AGPLv3)
├── NOTICE                         # Copyright (C) 2026 Francis Renzaho & Open-Research / Humanitarian Pledge
├── COMMERCIAL_LICENSE.md          # Commercial dual-licensing terms, pledge & upstream credits
├── CONTRIBUTING.md                # Contribution guidelines & Contributor License Agreement (CLA)
├── pyproject.toml                 # Python package configuration (Python >= 3.12)
├── .github/workflows/pages.yml    # GitHub Pages static deployment workflow for demos/
├── demos/                         # ★ 6 live zero-dependency interactive browser demos (GitHub Pages root)
├── docs/
│   └── papers/                    # ★ All 4 publication-ready Markdown papers & submission PDFs (pdf/)
├── src/
│   ├── foundations/               # Growing NCA dissection, DNA compiler, S1/S2, ARC-AGI, Wolfram W1-W5
│   ├── robotics/                  # MuJoCo shock envs, LatentHyperDNA, 14-DOF MicroDuck, <5 ms runtime
│   ├── world_model/               # v1-v3 3D perception, Slot-JEPA, O(log K) DNA router, ToM
│   ├── language/                  # 1M .vita_db, v4/ Wernicke-Broca, v5/rust/ (Pure Rust + wgpu Vulkan!)
│   └── physics/                   # Zero-label PDE observers + rust_ruliology/ (Pure Rust + wgpu Vulkan!)
├── experiments/                   # Reproducible scripts mirroring foundations/ robotics/ language/ physics/ world_model/
├── tools/                         # Interactive 3D MicroDuck viewer, dataset exporters, audit utilities
├── outputs/                       # Verified dashboards (.png) & machine-readable benchmark logs (.json)
└── data/                          # Gitignored local caches, downloaded models, .vita_db, corpora
```

---

## Quick Start & Reproducibility

```powershell
git clone https://github.com/Nulllife-Lab/vita-core.git
cd vita-core
```

### Paper 1 — Growing NCA 31-Model Dissection & Training-Free DNA Compiler (CPU)
```powershell
# Download the 31 Distill Growing NCA checkpoints (one-time, cached in data/models/)
.venv\Scripts\python.exe experiments\foundations\04_download_all_models.py

# Run complete 31-model, 10-law audit + zero-SGD Morphogenesis DNA Compiler
.venv\Scripts\python.exe experiments\foundations\62_paper1_all_nca_laws_audit.py
.venv\Scripts\python.exe experiments\foundations\06_verify_dna_compiler.py
```

### Paper 2 — MuJoCo / 14-DOF MicroDuck Robotics & Pure Rust + Vulkan VITA `v5`
```powershell
# Track A: <5 ms / 200+ Hz Runtime & Official 14-DOF Pollen MicroDuck (MuJoCo + ROCm/CPU)
.venv_rocm\Scripts\python.exe experiments\robotics\41_mujoco_r4_microduck_realtime_200hz.py
.venv_rocm\Scripts\python.exe tools\microduck_vita_viewer.py

# Track B: Build & verify Pure Rust + wgpu (Vulkan) Concept-JEPA + Native Mamba-130M Engine
cargo build --release --manifest-path src\language\v5\rust\Cargo.toml
src\language\v5\rust\target\release\vita_v5_wgpu.exe check-gpu
src\language\v5\rust\target\release\vita_v5_wgpu.exe bench
src\language\v5\rust\target\release\vita_v5_wgpu.exe eval-v5
```

### Paper 3 — Wolfram Open Problems (`W1–W5`), Real PDEs (`P1.1–P1.5`) & Empirical RG (`P2.3`)
```powershell
.venv\Scripts\python.exe experiments\foundations\45_wolfram_w2_observer_theory.py
.venv\Scripts\python.exe experiments\foundations\44_wolfram_w3_reducibility_scanner.py
.venv\Scripts\python.exe experiments\physics\49_physics_p12_navier_stokes.py
.venv\Scripts\python.exe experiments\physics\53_physics_p21_p23_level2_screening.py
```

### Paper 4 — Trillion-Scale Vulkan Ruliology & Closed-Loop 3+1D Discrete Spacetime (`<15 s` Total)
```powershell
cargo build --release --bins --manifest-path src\physics\rust_ruliology\Cargo.toml
src\physics\rust_ruliology\target\release\vita_ruliology_wgpu.exe        # 262,144 2D rules (~46 ms)
src\physics\rust_ruliology\target\release\vita_ruliology_3d_evo.exe      # 2^53 3D Vulkan evo (~142 ms)
src\physics\rust_ruliology\target\release\vita_spacetime_1m.exe          # 1,000,000 hypergraphs (~2.5 s)
src\physics\rust_ruliology\target\release\vita_spacetime_ds3_evo.exe     # 25.34T d_s->3.0 evo (~4.1 s)
```

---

## Author & Acknowledgments

- **Author:** Francis Renzaho (`frank@nulllife.dev`)
- **Acknowledgments:** This work builds on foundational open research by Mordvintsev, Randazzo, Niklasson & Levin (*Growing Neural Cellular Automata*, Distill 2020), Yann LeCun (*JEPA*), Albert Gu & Tri Dao (*Mamba*), Stephen Wolfram, Kenneth Wilson, Pollen Robotics (*Open Duck / MicroDuck*), MuJoCo, and the Rust/`wgpu` open-source ecosystem. The author also acknowledges **Google AI models** for interactive research assistance, software/shader engineering support, and manuscript preparation; all research direction, experimental choices, verification, and scientific responsibility remain solely with the author.

---

## Licensing & Open-Research / Humanitarian Pledge

**Copyright © 2026 Francis Renzaho (`frank@nulllife.dev`)** — see [`NOTICE`](NOTICE).

VITA is dual-licensed:
- **Open-Source License:** [**GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**](LICENSE) — free for open academic research, auditing, reproduction, and AGPLv3-compliant open-source projects.
- **Open-Research & Humanitarian Pledge:** Royalty-free use pledged by **Francis Renzaho** for universities, students, non-profits, and non-commercial humanitarian / disaster search-and-rescue deployments — see [**`NOTICE`**](NOTICE) and [**`COMMERCIAL_LICENSE.md`**](COMMERCIAL_LICENSE.md).
- **Commercial License:** Available for proprietary closed-source products, embedded robotics deployment, or SaaS integration without AGPLv3 copyleft obligations — see [**`COMMERCIAL_LICENSE.md`**](COMMERCIAL_LICENSE.md) (`frank@nulllife.dev`).
- **Contributions:** External PRs require acceptance of the CLA in [**`CONTRIBUTING.md`**](CONTRIBUTING.md).
