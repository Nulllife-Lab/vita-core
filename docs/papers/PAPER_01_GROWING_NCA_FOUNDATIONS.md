# Reverse-Engineering Growth and Self-Repair: Ten Quantitative Laws from Growing Neural Cellular Automata and Three General Principles of Adaptive Computation

**Series Position:** VITA Paper 1 of 4 *(Foundations — Reverse-Engineering Morphogenesis into General Adaptive Principles)*  
**Author:** Francis Renzaho (`frank@nulllife.dev`)  
**Code & Reproducibility:** [https://github.com/Nulllife-Lab/vita-core](https://github.com/Nulllife-Lab/vita-core)  
**Primary Intellectual Credit:** Alexander Mordvintsev, Ettore Randazzo, Eyvind Niklasson, and Michael Levin, *"Growing Neural Cellular Automata,"* Distill (2020); Michael Levin (bioelectric morphogenesis, anatomical homeostasis, and goal-directed self-repair).  
**Keywords:** Growing Neural Cellular Automata, Mechanistic Interpretability, Contractive Homeostasis, Wound-Triggered Sparsity, Morphogenesis, Zero-Forgetting Continual Learning.

---

## Abstract

*Growing Neural Cellular Automata* (Mordvintsev, Randazzo, Niklasson & Levin, Distill 2020) demonstrated that tiny, strictly local `8,336`-parameter (`~8k`) update rules can grow intricate target morphologies from a single seed cell, persist indefinitely under asynchronous updates, and regenerate seamlessly after severe amputation. Because these models are small, spatially local, and directly inspectable, they serve as an ideal *Drosophila* (model organism) for discovering the mathematical laws of self-repairing computation—laws that are obscured inside billion-parameter monolithic networks.

In this paper, we perform a complete mechanistic and causal dissection across **all `31` pretrained Distill Growing NCA models** (`10` Growing `ex1`, `10` Persistent `ex2`, and `11` Regenerating `ex3` organisms), pairing analytic local and spatial Fourier-symbol Jacobian spectra with Common-Random-Number empirical contraction tests, asynchronous clock sweeps, single-channel knockouts, boundary-taper surgery, and random-controlled selective neuron ablations. We uncover **ten quantitative laws** governing self-organizing growth, homeostasis, and repair, including several previously unquantified dynamical phenomena:

1. **Spatial-Derivative Frame & Architectural $C_4$ Rotation Equivariance:** Across all `31/31` models, **`75.65%`** (`73.7%–79.5%`) of first-layer weight energy sits in the `32` Sobel derivative channels vs. `24.35%` in the `16` identity channels—a **`1.56×`** per-channel squared-weight enrichment above the `66.7%` (`2:1`) uniform baseline—with `96.6%` x/y isotropy. Rotating the Sobel perception kernels by $+90^\circ$ exploits the exact $C_4$ lattice symmetry of the isotropic single-pixel seed and `1×1` update rule, holding to within asynchronous RNG noise (`center-aligned RMSE = 0.020`) across **`11/11` (`100%`)** `ex3` models.
2. **Hidden-Blueprint vs. Visible-Readout Asymmetry & Manifold Linearization:** Persistence and regeneration training unfold the 12 hidden morphogen channels into an increasingly linear body-frame coordinate map (5-fold CV Linear `(x, y)` $R^2$: `0.161 → 0.435 → 0.515`, paired Wilcoxon $p = 0.0020$, BH-FDR $q = 0.0127$; 5-fold CV 5-NN $R^2$: `0.645 → 0.820 → 0.855` vs. **`0.083`** from RGBA alone—a `10.3×` advantage!), enabling clean RGB regeneration (`RMSE = 0.033`) after complete visible color erasure.
3. **Negative-Diagonal Contractive Homeostasis & Full Spatial Fourier-Symbol Stability:** Persistence training (`ex1 → ex2`) cuts long-horizon drift **`8.8×`** (`0.168 → 0.019`, $p = 0.0020, q = 0.0127$) and area drift **`39×`** (`55.2% → 1.4%`, $p = 0.0039, q = 0.0152$) by deepening both the self-reaction Jacobian spectral margin (per-pixel mean $\max\operatorname{Re}\lambda(J_{\text{id}}): -0.022 \to -0.072$, $p = 0.0039, q = 0.0152$; `98.8%` of alive cells strictly inside the discrete stability disk $|1 + \lambda(J_{\text{id}})| < 1$) and the full spatial Fourier-symbol margin $\max_\omega \operatorname{Re}\lambda(\hat{J}(\omega)): -0.047 \to -0.108$ ($p = 0.0137, q = 0.0355$), driving the 40-step finite-time CRN contraction factor below unity in **`100%` of `ex2` (`10/10`, $\rho_{\text{emp}} = 0.979$) and `ex3` (`11/11`, $\rho_{\text{emp}} = 0.984$)** models.
4. **Clock-Free Asynchronous Invariance & Spatial-Coupling Synchronous Instability:** Across asynchronous fire rates $p \in \{0.25, 0.50, 0.75\}$ and independent RNG schedules, organisms converge to the same fixed point (`RMSE = 0.022–0.027`). Conversely, forcing **synchronous updates ($p = 1.0$)** causes a **`7.3×` error explosion in `ex3` (`0.027 → 0.198`, $p = 0.0020, q = 0.0305$ vs. `ex2`)**. Evaluating the full spatial Fourier symbol $\hat{J}(\omega_x, \omega_y)$ explains why: although self-cell $J_{\text{id}}$ alone stays stable at $\alpha = 1$ (`97.5%` of pixels satisfy $|1 + \lambda(J_{\text{id}})| < 1$), high-gain Sobel spatial coupling ($J_{dx}, J_{dy}$) pushes `ex3`'s synchronous spatial spectral radius above unity in **`10/11` models ($\rho_{\text{Fourier}}(\alpha=1) = 1.083 > 1$, $p = 0.0059, q = 0.0381$ vs. `ex2`)**, whereas asynchronous neighbor desynchronization (or deterministic half-stepping, $\rho_{\text{Fourier}}(\alpha=0.5) = 0.951 < 1$) restores stability.
5. **Wound = Exposed Interior Morphogen & `30×` Wound-Triggered Spatial Sparsity:** Interior cells carry `2.53×` higher morphogen norms than tapered natural boundaries; artificially tapering $\|H\|$ at a fresh cut suppresses 30-step regrowth across **`11/11` (`100%`) `ex3` models** (mean `-21.0%`). Post-amputation, local update compute $\|\Delta s\|$ concentrates spontaneously at the wound frontier by **`12.0×–52.7×`** (mean **`30.1×`**, spatial Gini `0.753`), while **`100.0%`** of intact interior cells sit below `25%` of frontier activity.
6. **Homeostasis-Sparing Wound-Alarm Circuits & Activator–Inhibitor Growth Brakes:** Ablating only the top-10 wound-alarm ReLU neurons (`7.8%` of hidden units) across all `11` `ex3` models impairs 120-step healing (`0.049 → 0.099`, `2.04×`) while sparing intact 80-step maintenance (`0.014 → 0.030`, `4.0×` less disruption than ablating 10 random neurons, which destroys maintenance to `0.121` and healing to `0.179`), confirming specialized wound-active circuitry that stays quiescent during homeostasis. Single-channel knockouts expose universal **tumor-suppressor growth-brake channels** (`>1.5×` runaway cancer growth on knockout) in **`9/10` `ex2`** and **`10/11` `ex3`** models (up to `4.79×`), alongside interior stem-cell totipotency enriched `20×` over terminally differentiated edge cells ($p = 0.0312$).

Distilling these ten empirical laws yields **three general mathematical principles of adaptive computation**—**(I) Wound-Triggered Sparsity**, **(II) Contractive Homeostasis ($\rho < 1$) & Asynchronous Invariance**, and **(III) Factorized Blueprints & Modular Zero-Forgetting DNA Payloads**—which we validate constructively across four domains: a **training-free Morphogenesis DNA Compiler** (`0.3–142.5 ms`, `0.0000` regeneration RMSE from a single surviving far-edge pixel), a **Wound-Triggered System 1/2 engine** (`95%–98%` shock compute savings on Maze/Sudoku; `56/300 = 18.7%` exact accuracy on official unfiltered ARC-AGI with zero pretraining), **open-ended continual physics discovery from raw `224×224` RGB video** (`0.0%` catastrophic forgetting; `3.8×` MPC miss-distance reduction), and **real codebase AST dependency repair** (`98.0%` compute saved, `0.0%` hallucination).

---

## 1. Introduction: Why Growing NCAs Unlocked a New Paradigm

Modern deep learning excels at offline statistical compression inside large, globally synchronized feed-forward networks, yet remains notoriously brittle under online shocks: intact regions re-compute redundantly on every forward pass, fine-tuning on a local distribution shift triggers catastrophic global forgetting, and recurrent rollouts drift or diverge without external clock synchronization.

In 2020, **Mordvintsev, Randazzo, Niklasson, and Levin** introduced *Growing Neural Cellular Automata* (*Distill*, 2020), drawing directly on Michael Levin's work on biological morphogenesis and anatomical homeostasis. Each cell on a 2D grid runs an identical `8,336`-parameter 2-layer `1×1` convolutional rule over a `3×3` Sobel neighborhood with stochastic asynchronous firing (`fire_rate = 0.5`). Trained simply to grow an emoji from a single pixel (`ex1`), persist over long horizons via a replay pool (`ex2`), and survive circular/half-cut damage (`ex3`), these miniature cellular collectives exhibited lifelike self-organization, indefinite zero-drift homeostasis, and near-exact regeneration from severe amputation.

**Why Growing NCAs were uniquely decisive for discovering general laws:** Standard frontier models bury their error-correction mechanisms across billions of globally coupled weights. By contrast, a Distill Growing NCA has only `16` state channels (`4` visible RGBA + `12` hidden morphogens), `128` ReLU neurons, and `3×3` local perception—small enough that we can compute **exact per-pixel reaction Jacobians**, knock out **every single morphogen channel**, perform **micro-surgery on wound margins**, and sweep **every pretrained organism across all three training regimes (`ex1`, `ex2`, `ex3`)**. Just as *Drosophila melanogaster* allowed biologists to uncover universal laws of genetics and developmental patterning, Growing NCAs served as the computational model organism that allowed us to reverse-engineer the exact mathematical laws of growth, homeostasis, and self-repair.

This paper is the **first in the four-paper VITA series**, tracing the chronological arc of our work:
- **Paper 1 (this work):** Mechanistic dissection of all `31` pretrained Distill Growing NCAs → **10 Quantitative Laws** → **3 General Principles** → constructive verification across training-free morphogenesis, ARC-AGI reasoning, continual RGB physics discovery, and code-graph repair.
- **Paper 2:** Lifting these three principles into **VITA Core (`v1–v5`)** — a post-Transformer Concept-JEPA & pure **Rust + `wgpu` (Vulkan)** architecture achieving `<5 ms / 200+ Hz` MuJoCo & 14-DOF MicroDuck shock adaptation.
- **Paper 3:** Applying VITA's bounded wound-triggered observers to Wolfram's Open Problems (`W1–W5`), real continuous PDEs, and an Empirical Renormalization Group proving many-to-one coarse-graining.
- **Paper 4:** Repurposing VITA `v5`'s Rust + Vulkan engine into a millisecond-to-second ruliology and closed-loop 3+1D discrete spacetime telescope across $10^{13}$–$10^{16}$ rule spaces.

---

## 2. Experimental Setup & Exact Mathematical Observables

### 2.1 Pretrained Corpus & Exact Growing NCA Dynamics
We audit all **`31` pretrained Distill Growing NCA models** cached in `data/models/` (`data/models/manifest.json`):
- **`ex1` (Growing only, `N = 10`):** `butterfly`, `explosion`, `eye`, `fish`, `ladybug`, `lizard`, `pretzel`, `smiley`, `tree`, `web`.
- **`ex2` (Growing + Replay-Pool Persistence, `N = 10`):** exact same 10 shapes.
- **`ex3` (Growing + Persistence + Damage Regeneration, `N = 11`):** exact same 10 shapes plus `planarian`.

Each cell $(y, x)$ holds a state $s_{y,x} \in \mathbb{R}^{16}$ partitioned into visible premultiplied RGBA ($c \in \{0..3\}$) and hidden morphogen channels $H_{y,x} \in \mathbb{R}^{12}$ ($c \in \{4..15\}$). On each discrete tick:
1. **Local Sobel Perception:** $z_{y,x} = [s_{y,x},\; (K_x * s)_{y,x},\; (K_y * s)_{y,x}] \in \mathbb{R}^{48}$ using `3×3` wrap-padded Sobel correlation filters normalized by $1/8$ (optionally rotated by perception angle $\theta$).
2. **2-Layer `1×1` Update Rule (`8,336` parameters = $48\cdot 128 + 128 + 128\cdot 16 + 16$):**
   $$\Delta s_{y,x} = W_2^\top \operatorname{ReLU}(W_1^\top z_{y,x} + b_1) + b_2, \quad W_1 \in \mathbb{R}^{48 \times 128},\; W_2 \in \mathbb{R}^{128 \times 16}.$$
3. **Asynchronous Stochastic Update & Alive Masking:** Each cell fires independently with probability $p$ (`fire_rate = 0.5`), updating $s'_{y,x} = s_{y,x} + m_{y,x}\Delta s_{y,x}$, followed by living-neighborhood gating (`max_3x3(alpha) > 0.1` pre- and post-step) and clipping to $[-10, 10]$.

For high-throughput multi-intervention sweeps across all 31 models (`experiments/foundations/62_paper1_all_nca_laws_audit.py`), we implemented a fully vectorized NumPy step (`fast_step`) verified against the reference `NCAModel.step` (`src/foundations/nca.py`) over 40 stochastic steps with maximum absolute deviation **`9.54 × 10⁻⁷`** (exact `float32` equivalence).

### 2.2 Exact Analytic & Causal Observables
For every organism grown from the canonical Distill seed (`72×72` grid, center cell `[0,0,0,1,1,…,1]`) to $t = 150$, we measure:
- **Analytic Local Reaction Jacobian $J_{\text{id}}$ & Full Spatial Fourier Symbol $\hat{J}(\omega)$:** At any alive pixel $(y, x)$ with active ReLU indicator $a_{y,x} = \mathbf{1}[W_1^\top z_{y,x} + b_1 > 0]$, the local reaction block with respect to the cell's own state is
  $$J_{\text{id}}(y, x) = W_2^\top \operatorname{diag}(a_{y,x}) W_{1,\text{id}}^\top \in \mathbb{R}^{16 \times 16}.$$
  Because $J_{\text{id}}$ omits the `75.7%` Sobel spatial-coupling blocks $J_{dx}, J_{dy}$ and eigenvalues are nonlinear in matrix entries, we evaluate: (a) per-pixel discrete stability $|1 + \lambda(J_{\text{id}}(y,x))| < 1$ and per-pixel mean $\max\operatorname{Re}\lambda(J_{\text{id}}(y,x))$ across 80 sampled alive cells, and (b) the full linearized **2D spatial Fourier symbol** over $(\omega_x, \omega_y) \in [-\pi, \pi]^2$ using mean-field Jacobians $(\bar{J}_{\text{id}}, \bar{J}_{dx}, \bar{J}_{dy})$:
  $$\hat{J}(\omega_x, \omega_y) = \bar{J}_{\text{id}} + \frac{i}{2}\sin\omega_x(1+\cos\omega_y)\,\bar{J}_{dx} + \frac{i}{2}\sin\omega_y(1+\cos\omega_x)\,\bar{J}_{dy},$$
  checking its discrete spectral radius $\rho_{\text{Fourier}}(\alpha) = \max_{\omega} \max_k |1 + \alpha\lambda_k(\hat{J}(\omega))|$.
- **Finite-Time CRN Empirical Contraction Factor ($\rho_{\text{emp}}$):** At $t = 150$, we inject an isotropic Gaussian perturbation $\epsilon \sim \mathcal{N}(0, 0.05^2)$ into the 12 hidden channels of all alive cells, then evolve **both** unperturbed $s(t)$ and perturbed $\tilde{s}(t)$ for $T = 40$ steps under **identical Common Random Number (CRN) stochastic fire masks**. We extract the finite-time per-step contraction factor:
  $$\rho_{\text{emp}} = \left(\frac{\|\tilde{s}(T) - s(T)\|_2}{\|\epsilon\|_2}\right)^{1/T}.$$
  Note that $\rho_{\text{emp}}$ is a finite-time ($T=40$), finite-amplitude perturbation contraction ratio rather than an asymptotic infinite-horizon Lyapunov exponent (transient non-normality can make $\rho_{\text{emp}}$ differ from the asymptotic spectral radius).
- **Out-of-Sample Coordinate Decoding & Statistical Testing:** All `Ridge` and `5-NN` coordinate-decoding $R^2$ scores use strict **5-fold cross-validation** (`KFold(n_splits=5, shuffle=True)`) to prevent in-sample self-neighbor leakage. All `ex1 → ex2` and `ex2 → ex3` regime transitions are evaluated on the **10 exact paired shapes** via two-sided **paired Wilcoxon signed-rank tests** together with **Benjamini–Hochberg FDR-adjusted $q$-values** across all table metrics.

---

## 3. Complete Mechanistic Dissection: Ten Quantitative Laws Across All 31 Pretrained Growing NCAs

Running the original dissection suite (`01_verify_lizard.py`, `02_dissect_lizard.py`, `03_causal_experiments_lizard.py`, `05_compare_all_models.py`) together with our unified 10-law audit (`62_paper1_all_nca_laws_audit.py`) across all `31` pretrained Distill models yields a remarkably coherent physical picture (Figure 1: [`62_paper1_all_nca_laws.png`](../../outputs/foundations/62_paper1_all_nca_laws.png)).

![Paper 1 Complete 31-Model 10-Law Mechanistic Audit](../../outputs/foundations/62_paper1_all_nca_laws.png)

### 3.1 Master Paired Regime Table (`ex1` vs. `ex2` vs. `ex3` Across 10 Shared Shapes)

| Mechanistic Observable | `ex1` (Grow) | `ex2` (Persist) | `ex3` (Regen) | Wilcoxon $p$ / BH $q$ (`1v2`) | Wilcoxon $p$ / BH $q$ (`2v3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Persist RMSE ($t: 150 \to 300$)** | `0.168 ± 0.116` | **`0.019 ± 0.015`** | **`0.019 ± 0.008`** | **`0.0020 / 0.0127`** | `0.2754 / 0.5653` |
| **Area Drift Ratio ($t: 150 \to 300$)** | `0.552 ± 0.473` | **`0.014 ± 0.016`** | **`0.015 ± 0.019`** | **`0.0039 / 0.0152`** | `0.4922 / 0.6290` |
| **Half-Cut Heal RMSE (`+150` steps)** | `0.158 ± 0.096` | `0.106 ± 0.049` | **`0.050 ± 0.035`** | `0.0840 / 0.1558` | **`0.0039 / 0.0305`** |
| **Law 1: $W_1$ Sobel Energy Frac (`66.7%` unif.)** | `0.759 ± 0.016` | `0.749 ± 0.008` | **`0.762 ± 0.007`** | `0.1934 / 0.2793` | **`0.0039 / 0.0305`** |
| **Law 1: Sobel / Id Per-Channel Ratio** | `1.583 ± 0.150` | `1.493 ± 0.066` | **`1.598 ± 0.062`** | `0.1934 / 0.2793` | **`0.0039 / 0.0305`** |
| **Law 1: Directional Isotropy ($\lVert W_{dx}\rVert/\lVert W_{dy}\rVert$)** | `0.960 ± 0.028` | `0.970 ± 0.027` | `0.966 ± 0.023` | `0.5566 / 0.6203` | `0.4316 / 0.6012` |
| **Law 1: Hidden/RGBA Sobel Read Ratio** | `1.319 ± 0.067` | `1.184 ± 0.079` | `1.113 ± 0.076` | **`0.0020 / 0.0127`** | **`0.0039 / 0.0305`** |
| **Law 1: Center-Aligned `+90°` Rot RMSE** | `0.033 ± 0.035` | `0.021 ± 0.011` | **`0.020 ± 0.007`** | `0.5566 / 0.6203` | `0.9219 / 0.9219` |
| **Law 2: Wipe-RGB Recovery RMSE** | `0.155 ± 0.093` | `0.059 ± 0.043` | **`0.033 ± 0.032`** | **`0.0195 / 0.0476`** | `0.0645 / 0.1934` |
| **Law 2: Wipe-$H$ Damage RMSE** | `0.197 ± 0.038` | `0.179 ± 0.043` | `0.168 ± 0.070` | `0.1934 / 0.2793` | `0.5566 / 0.6578` |
| **Law 2: 5-Fold CV Linear $(x,y)$ $R^2$ from $H$** | `0.161 ± 0.082` | **`0.435 ± 0.143`** | **`0.515 ± 0.173`** | **`0.0020 / 0.0127`** | `0.0273 / 0.1066` |
| **Law 2: 5-Fold CV 5-NN $(x,y)$ $R^2$ from $H$** | `0.645 ± 0.199` | **`0.820 ± 0.106`** | **`0.855 ± 0.102`** | **`0.0020 / 0.0127`** | `0.0195 / 0.0846` |
| **Law 2: 5-Fold CV 5-NN $(x,y)$ $R^2$ from RGBA** | `0.091 ± 0.159` | `0.099 ± 0.153` | `0.083 ± 0.157` | `0.9219 / 0.9717` | `0.3223 / 0.5985` |
| **Law 2: Hidden State PCA 90% Dims** | `6.40 ± 1.36` | `5.60 ± 0.92` | `5.80 ± 0.60` | `0.3281 / 0.4266` | `0.6250 / 0.6964` |
| **Law 3: $J_{\text{id}}$ Median Diagonal** | `-0.325 ± 0.072` | `-0.280 ± 0.045` | `-0.277 ± 0.031` | `0.0645 / 0.1257` | `0.8457 / 0.8680` |
| **Law 3: Per-Pixel Mean $\max\operatorname{Re}\lambda(J_{\text{id}})$** | `-0.022 ± 0.030` | **`-0.072 ± 0.018`** | **`-0.069 ± 0.010`** | **`0.0039 / 0.0152`** | `0.4316 / 0.6012` |
| **Law 3: Frac. Pixels $\lvert 1 + \lambda(J_{\text{id}})\rvert < 1$** | `0.800 ± 0.160` | **`0.988 ± 0.015`** | **`0.975 ± 0.024`** | **`0.0078 / 0.0218`** | `0.2656 / 0.5653` |
| **Law 3: Full Fourier $\max_\omega \operatorname{Re}\lambda(\hat{J})$** | `-0.047 ± 0.051` | **`-0.108 ± 0.022`** | **`-0.107 ± 0.019`** | **`0.0137 / 0.0355`** | `0.7695 / 0.8111` |
| **Law 3: Full Fourier $\rho_{\text{Fourier}}(\alpha=1.0)$** | `0.974 ± 0.054` | `1.013 ± 0.064` | **`1.083 ± 0.062`** | `0.3223 / 0.4266` | **`0.0059 / 0.0381`** |
| **Law 3: Full Fourier $\rho_{\text{Fourier}}(\alpha=0.5)$** | `0.976 ± 0.026` | **`0.952 ± 0.011`** | **`0.951 ± 0.009`** | `0.0645 / 0.1257` | `0.4922 / 0.6290` |
| **Law 3: Finite-Time Contraction $\rho_{\text{emp}}$ (`40`-step)** | `0.996 ± 0.012` | **`0.979 ± 0.003`** | **`0.984 ± 0.006`** | **`0.0039 / 0.0152`** | `0.0195 / 0.0846` |
| **Law 3: 40-Step Perturbation Decay Ratio** | `0.962 ± 0.499` | **`0.435 ± 0.051`** | **`0.535 ± 0.142`** | **`0.0039 / 0.0152`** | `0.0195 / 0.0846` |
| **Law 4: Async Schedule Invariance RMSE** | `0.028 ± 0.024` | **`0.022 ± 0.013`** | `0.027 ± 0.011` | `0.3750 / 0.4570` | `0.1602 / 0.3904` |
| **Law 4: Sync ($p=1.0$) vs. Async RMSE** | `0.083 ± 0.039` | `0.101 ± 0.046` | **`0.198 ± 0.065`** | `0.4316 / 0.5101` | **`0.0020 / 0.0305`** |
| **Law 5: Interior / Natural-Boundary $\lVert H\rVert$** | `3.29 ± 1.15` | `2.89 ± 1.24` | `2.53 ± 1.03` | `0.3750 / 0.4570` | `0.5566 / 0.6578` |
| **Law 5: Taper-Ablation Regrowth Suppression** | `-25.4% ± 6.5%` | `-25.4% ± 8.2%` | **`-21.0% ± 11.7%`** | `1.0000 / 1.0000` | `0.3750 / 0.6012` |
| **Law 6: Wound / Intact $\lVert\Delta s\rVert$ Surge Ratio** | `55.8× ± 80.4×` | `35.4× ± 23.6×` | **`28.6× ± 10.6×`** | `1.0000 / 1.0000` | `0.4316 / 0.6012` |
| **Law 6: Spatial $\lVert\Delta s\rVert$ Gini (Post-Wound)** | `0.748 ± 0.140` | `0.748 ± 0.064` | **`0.753 ± 0.045`** | `0.7695 / 0.8337` | `0.7695 / 0.8111` |
| **Law 6: Quiet Intact Cell Fraction (`<25%`)** | `0.838 ± 0.246` | **`0.999 ± 0.002`** | **`1.000 ± 0.000`** | `0.0625 / 0.1257` | `0.5000 / 0.6290` |
| **Law 7: Wound-Alarm Neurons (`>2×` surge)** | `41.5 ± 18.7` | `30.2 ± 6.1` | `33.0 ± 9.4` | `0.0879 / 0.1558` | `0.2422 / 0.5556` |
| **Law 9: 1-Core Cell Regrow Area Ratio** | `0.354 ± 0.368` | `0.183 ± 0.366` | **`0.486 ± 0.510`** | `0.3008 / 0.4189` | `0.0645 / 0.1934` |
| **Law 9: 1-Edge Cell Regrow Area Ratio** | `0.105 ± 0.179` | **`0.000 ± 0.000`** | **`0.024 ± 0.053`** | `0.0625 / 0.1257` | `0.0312 / 0.1108` |
| **Law 10: $W_1$ Spectral Effective Rank** | `42.52 ± 0.54` | **`43.20 ± 0.20`** | **`43.10 ± 0.20`** | **`0.0020 / 0.0127`** | `0.1602 / 0.3904` |
| **Law 10: $W_2$ Spectral Effective Rank** | `14.11 ± 0.52` | **`14.76 ± 0.24`** | **`14.81 ± 0.22`** | **`0.0020 / 0.0127`** | `0.1309 / 0.3645` |

---

### 3.2 Detailed Analysis of the Ten Discovered Laws

#### Law 1 — Spatial-Derivative Enrichment & Architectural $C_4$ Rotation Equivariance (`31/31` Universal)
Across all `31` models, **`75.65%`** of first-layer squared weight energy (`min = 73.7%`, `max = 79.5%`) resides in the `32` Sobel derivative channels (`Sobel-X` + `Sobel-Y`) versus `24.35%` in the `16` identity channels. Normalizing for the `2:1` channel count (`66.67%` uniform random baseline), each Sobel input channel carries **`1.56×`** more squared weight energy than an identity channel (partially compensating for the $1/8$ Sobel filter normalization), with near-perfect directional isotropy (`min(||W_dx||, ||W_dy||) / max = 0.966`), and `ex3` further increases Sobel reliance (`74.9% → 76.2%`, $p = 0.0039, q = 0.0305$). Note that exact $+90^\circ$ rotation equivariance from a single radially symmetric seed pixel is an **architectural $C_4$ lattice identity** of rotated Sobel perception + `1×1` convolutions (it holds for arbitrary weights $W_1, W_2$, not as a consequence of learned weight isotropy); correcting the 1-pixel even-grid center offset on `72×72` confirms that `+90°` rotated growth matches the rotated steady state to within asynchronous RNG noise (`RMSE = 0.020 ± 0.007` across **`11/11` `ex3` models**, matching baseline async invariance `0.027`).

#### Law 2 — Hidden-Blueprint vs. Visible-Readout Asymmetry & Out-of-Sample Morphogen Unfolding
Growing NCAs cleanly factorize **internal positional blueprint ($H$)** from **visible color readout (RGBA)**:
- **Causal Asymmetry:** Completely zeroing RGB (`R=G=B=0`, keeping `A+H`) in `ex3` triggers faithful color regeneration (`RMSE = 0.033 ± 0.032`, a `4.7×` improvement over `ex1 = 0.155`, $p = 0.0195, q = 0.0476$). Conversely, zeroing $H = 0$ while keeping intact `RGBA` triggers severe collapse or monstrous distortion (`RMSE = 0.168–0.197`; in `ex3_lizard`, alive area collapses `678 → 35 px`, while resetting $H = 1$ causes `3,006 px` cancerous runaway).
- **Out-of-Sample Manifold Linearization Ladder:** Evaluated strictly via **5-fold cross-validation** (eliminating in-sample self-neighbor leakage), moving from `ex1 → ex2 → ex3` systematically unfolds the 12D hidden state into a smoother, more linear spatial coordinate frame: 5-fold CV Linear $(x,y)$ $R^2$ rises **`3.2×`** (`0.161 → 0.435 → 0.515`; $p = 0.0020, q = 0.0127$ for `1v2`), while 5-fold CV 5-NN $(x,y)$ $R^2$ climbs to **`0.855 ± 0.102`** (`0.864` across all 11 `ex3`, peaking at `0.96` on `smiley` and `eye`, `0.95` on `planarian`)—**`10.3×` higher** than out-of-sample 5-NN decoding from visible RGBA alone (`0.083 ± 0.157`). Yet `90%` of hidden variance sits on a compact **`5.6–5.8`D PCA manifold**.

#### Law 3 — Negative-Diagonal Contractive Homeostasis & Full Spatial Fourier-Symbol Stability (`100%` of `ex2`/`ex3`)
Persistence training (`ex1 → ex2`) induces a sharp dynamical phase transition: long-horizon drift drops **`8.8×`** (`0.168 → 0.019`, $p = 0.0020, q = 0.0127$) and area drift drops **`39×`** (`55.2% → 1.4%`, $p = 0.0039, q = 0.0152$). Mechanistically, this deepens stability in **both** the self-reaction block and the full spatially coupled operator:
- Per-pixel mean $\max \operatorname{Re}\lambda(J_{\text{id}}(y,x))$ shifts `3.3×` deeper from `-0.022` in `ex1` to **`-0.072` (`ex2`, $p = 0.0039, q = 0.0152$)** and **`-0.069` (`ex3`)**, raising the fraction of alive pixels strictly inside the **discrete-time stability disk $|1 + \lambda(J_{\text{id}})| < 1$** from `80.0%` to **`98.8%` (`ex2`)** and **`97.5%` (`ex3`)**. Including the `75.7%` Sobel spatial-coupling blocks $J_{dx}, J_{dy}$ via the 2D Fourier symbol $\hat{J}(\omega_x, \omega_y)$ confirms that the continuous-time spatial spectral margin $\max_\omega \operatorname{Re}\lambda(\hat{J}(\omega))$ also deepens `2.3×` (`-0.047 → -0.108`, $p = 0.0137, q = 0.0355$).
- Directly perturbing steady-state hidden channels under Common Random Numbers confirms **finite-time exponential contraction ($\rho_{\text{emp}} < 1$) in `10/10` (`100%`) `ex2` and `11/11` (`100%`) `ex3` models**, whereas `3/10` `ex1` models amplify perturbations over 40 steps ($\rho_{\text{emp}} > 1$: `fish = 1.0126`, `smiley = 1.0079`, `pretzel = 1.0172`).
- **Stability–Plasticity Trend (`ex2` vs. `ex3`):** `ex3` shows a slight relaxation of finite-time bulk contraction relative to `ex2` ($\rho_{\text{emp}} = 0.984$ vs. `0.979`, 40-step decay `0.535` vs. `0.435`, raw $p = 0.0195$, BH-FDR $q = 0.0846$) alongside markedly sharper healing (`0.106 → 0.050`, $p = 0.0039, q = 0.0305$).

#### Law 4 — Clock-Free Asynchronous Invariance & Spatial-Coupling Synchronous Instability (Corrected Mechanism)
Across asynchronous firing schedules—independent RNG seeds (`p = 0.50`), slow (`p = 0.25`, `300` steps), and fast (`p = 0.75`, `100` steps)—Growing NCAs exhibit tight **clock-free causal-order invariance** (`RMSE = 0.022` in `ex2`, `0.027` in `ex3`).

Crucially, removing stochasticity and running **synchronous updates ($p = 1.00$, `75` steps)** triggers a **`7.3×` breakdown in `ex3` (`0.027 → 0.198 ± 0.065`, $p = 0.0020, q = 0.0305$ vs. `ex2 = 0.101`)**. Why? It is important **not** to attribute this to a naive scalar mean-field step-size rule:
- For a **scalar** stochastic Bernoulli($p$) update $x_{t+1} = (1 + m_t \lambda)x_t$ ($m_t \sim \operatorname{Bernoulli}(p)$), the exact mean-square growth factor is $\mathbb{E}[(1 + m_t\lambda)^2] = 1 + p(2\lambda + \lambda^2)$ and the exact almost-sure Lyapunov exponent is $\gamma_{\text{a.s.}} = p \ln|1 + \lambda|$. **Both require $|1 + \lambda| < 1$ (i.e., $\operatorname{Re}(\lambda) < -\frac{1}{2}|\lambda|^2$, or $-2 < \lambda < 0$ for real $\lambda$) independent of $p \in (0, 1]$!** Thus stochastic Bernoulli($p=0.5$) firing does *not* double the single-cell forward-Euler stability disk radius from `2` to `4` (unlike deterministic step-halving $\Delta s \leftarrow 0.5\Delta s$, whose disk is $\operatorname{Re}(\lambda) < -\frac{\alpha}{2}|\lambda|^2$).
- Instead, our **full 2D spatial Fourier-symbol spectrum $\hat{J}(\omega_x, \omega_y)$** exposes the true multi-cell mechanism: while self-cell $J_{\text{id}}$ alone is discrete-stable at $\alpha = 1$ in `97.5%` of `ex3` pixels, adding the **off-diagonal Sobel spatial-coupling blocks $J_{dx}, J_{dy}$** at nonzero wavenumbers $\omega \neq 0$ pushes `ex3`'s synchronous spatial spectral radius strictly **above unity in `10/11` models (`ρ_Fourier(α=1) = 1.083 ± 0.062`, $p = 0.0059, q = 0.0381$ vs. `ex2 = 1.013`)**—a spatial checkerboard/advective overshoot mode! Asynchronous stochastic firing (`p = 0.5`) desynchronizes adjacent cells so neighbors rarely fire simultaneously along the unstable Fourier mode, while deterministic half-stepping ($\alpha = 0.5$) shrinks the Fourier spectral radius safely below unity (`ρ_Fourier(α=0.5) = 0.951 ± 0.009 < 1`).

#### Law 5 — Wound = Exposed Interior Morphogen & Universal Causal Taper Suppression (`11/11` `ex3`)
Natural tissue boundaries terminate smoothly because hidden morphogen magnitude tapers toward the outer rim (`Interior / Natural-Boundary ||H|| = 2.53×` in `ex3`; `2.076` vs. `1.027` in `ex3_lizard`). A sharp cut suddenly juxtaposes high-norm interior cells (`2.156` in `ex3_lizard`, `2.30×` natural boundary across `ex3`) directly against empty zero-space, generating a massive abnormal Sobel gradient that signals *"wound here."*
- **Universal Causal Proof (`11/11` `ex3`):** Artificially tapering $H$ along the 3-pixel margin of a fresh half-cut (`0.25× / 0.45× / 0.70×`) so it mimics a natural boundary suppresses 30-step regrowth across **every single one of the `11` `ex3` organisms** (`-5%` to `-42%`, mean **`-21.0%`**). Conversely, grafting high-norm interior $H$ onto the intact outer edge of `ex3_lizard` (`03_causal_experiments_lizard.py`) induces ectopic outgrowth (`678 → 1,185 px`).

#### Law 6 — Wound-Triggered Spatial Sparsity (`12×–53×` Compute Concentration, `11/11` `ex3`)
Without ever being trained with a sparsity loss, Growing NCAs spontaneously discover **surprise-gated spatial sparsity**:
- Five steps after a half-cut, update energy $\|\Delta s\|$ at the wound frontier surges **`12.0×` to `52.7×`** above intact tissue $\ge 8\text{ px}$ away across all `11/11` `ex3` models (mean **`30.1×`** across all 11; **`28.6×`** across 10 shared shapes, peaking at `52.7×` in `web`, `45.2×` in `planarian`, and `39.8×` in `lizard`).
- Spatial update inequality reaches **Gini = `0.753 ± 0.045`**, and **`100.0%` (`1.000 ± 0.000`)** of intact interior cells in `ex3` (`99.9%` in `ex2`) operate at `< 25%` of wound-frontier compute. This is the direct empirical origin of VITA's **Principle I (Wound-Triggered Sparsity)**.

#### Law 7 — Homeostasis-Sparing Wound-Alarm ReLU Circuits (Random-Controlled Ablation, `11/11` `ex3`)
Of the `128` hidden ReLU units, `~33.0 ± 9.4` (`26%`) in `ex3` act as **Wound-Alarm neurons** whose firing surges `> 2×` at wound margins (in `ex3_lizard`, top neuron `#15` surges `12.2×` and `#67` surges `9.7×`). Evaluating ablation on **horizon-matched rollouts** (`80`-step intact maintenance and `120`-step half-cut healing) against a **Random-10-neuron ablation control** (3 draws per model) reveals a nuanced functional specialization:
- **Top-10 Wound-Alarm ablation (`7.8%` of units):** intact maintenance `0.0136 → 0.0303` (`2.24×`, $\Delta = +0.017$); 120-step healing `0.0487 → 0.0994` (`2.04×`, $\Delta = +0.051$).
- **Random-10 ablation control:** intact maintenance `0.0136 → 0.1214` (`8.96×`, $\Delta = +0.108$); 120-step healing `0.0487 → 0.1785` (`3.67×`, $\Delta = +0.130$).
- Thus, wound-alarm neurons are **homeostasis-sparing specialists**: because they remain nearly quiescent in intact tissue, ablating them disrupts maintenance **`4.0×` less** (`0.030` vs. `0.121`) than ablating 10 random neurons, yielding a **`3.28×`** heal-to-maintenance error ratio vs. `1.47×` for random ablations (note that in relative terms vs. unablated baselines, Top-10 ablation scales both maintenance `2.24×` and healing `2.04×` comparably, and healing still relies heavily on bulk morphogenetic neurons).

#### Law 8 — Activator–Inhibitor Growth-Brake Universality (`9/10` `ex2` & `10/11` `ex3`)
Single-channel knockouts (`clamp ch = 0` for each $H_4..H_{15}$ during 120-step growth) reveal that **tumor-suppressor growth-brake channels** (whose knockout causes `>1.5×` runaway cancerous proliferation) are **not unique to regeneration**: they already emerge in **`9/10` (`90%`) `ex2` persistence models** (`1.47×–4.19×`) and intensify in **`10/11` (`91%`) `ex3` models** (`1.48×–4.79×`, led by `tree H9 = 4.79×`, `lizard H10 = 4.09×`, `web H5 = 3.96×`, `eye H8 = 3.95×`, `explosion H5 = 3.52×`, `pretzel H15 = 3.42×`). Essential growth-promoter channels (knockout collapse `< 0.5×`) appear in `4/10` `ex2` and `2/11` `ex3` models (e.g., `eye H14 = 0.18×`, `lizard H5 = 0.24×`).

#### Law 9 — Interior Stem-Cell Totipotency vs. Boundary Terminal Differentiation (Honest Universality Audit)
Isolating a single cell on an empty `72×72` grid exposes sharp spatial differentiation between interior and boundary states, while also correcting any over-generalization from a single mascot organism:
- **Terminally Differentiated Edge Cells:** Isolated median natural-boundary cells die outright in **`10/10` `ex2`** (`0.000×` regrowth) and fail almost universally in `ex3` (`0.024×` mean area ratio; `5/11` die to `0 px`).
- **Interior Core Cells (`20×` Richer, Yet Non-Universal):** Deep-interior cells regrow `20×` more tissue than edge cells in `ex3` (`0.486×` vs. `0.024×`, $p = 0.0312$; `ex3_web = 1.05×`, `ex3_eye = 0.86×`, `ex3_pretzel = 1.64×`; and `ex3_lizard` center seed regrows `667/678 = 98.4%` in `03_causal_experiments_lizard.py`), yet only `3/11` `ex3` models exceed `0.70×` from an arbitrary deep-interior pixel—because Distill trained `ex3` on half-cut/circle damage rather than 1-pixel survival. Guaranteeing **exact `100%` 1-pixel totipotency** therefore requires explicit coordinate-consensus construction (Section 5.1).

#### Law 10 — Weight-Space Full-Rank Expansion (`p = 0.0020`) & The `ex1 → ex2 → ex3` Phase Ladder
Counterintuitively, while the **spatial state manifold** compresses slightly (`PCA90: 6.4 → 5.6` dims), the **operator weight matrices significantly EXPAND in spectral effective rank** from `ex1 → ex2/ex3`: $W_1$ effective rank rises `42.52 → 43.20` ($p = 0.0020$) and $W_2$ rises `14.11 → 14.76 → 14.81` ($p = 0.0020$, near full rank `16`). Maintaining contractive damping across all 16 coupled channels simultaneously prevents rank collapse in the transition operator.

---

### 3.3 Complete 11-Organism `ex3` Structural Atlas

| `ex3` Organism | Alive px | Persist RMSE | Heal RMSE | Sobel % | `+90°` Rot RMSE | 5-CV Lin / 5-NN $R^2$ | $\rho_{\text{emp}}$ ($\rho_{\text{F},1}$) | Async / Sync RMSE | Wound Surge (Gini) | Taper Supp. | Brake Ch (`KO×`) | Prom Ch (`KO×`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tree`** | `704` | `0.015` | `0.077` | `75.4%` | `0.014` | `0.55 / 0.79` | `0.9800 (1.140)` | `0.018 / 0.167` | `21.6× (0.66)` | `-12%` | `H9 (4.79×)` | `H8 (0.87×)` |
| **`ladybug`** | `676` | `0.015` | `0.031` | `75.3%` | `0.015` | `0.27 / 0.65` | `0.9795 (1.171)` | `0.017 / 0.178` | `25.4× (0.73)` | `-31%` | `H4 (3.31×)` | `H6 (0.90×)` |
| **`fish`** | `938` | `0.025` | `0.077` | `76.5%` | `0.023` | `0.72 / 0.93` | `0.9839 (1.068)` | `0.041 / 0.150` | `12.0× (0.72)` | `-23%` | `H15 (1.48×)` | `H5 (0.69×)` |
| **`eye`** | `717` | `0.014` | `0.018` | `76.0%` | `0.013` | `0.68 / 0.96` | `0.9800 (1.154)` | `0.021 / 0.240` | `20.6× (0.74)` | `-5%` | `H8 (3.95×)` | `H14 (0.18×)` |
| **`explosion`** | `826` | `0.038` | `0.111` | `75.7%` | `0.035` | `0.59 / 0.87` | `0.9849 (1.054)` | `0.033 / 0.112` | `29.4× (0.73)` | `-10%` | `H5 (3.52×)` | `H4 (0.68×)` |
| **`web`** | `674` | `0.016` | `0.020` | `75.6%` | `0.016` | `0.27 / 0.79` | `0.9794 (0.970)` | `0.015 / 0.108` | `52.7× (0.82)` | `-26%` | `H5 (3.96×)` | `H11 (0.73×)` |
| **`smiley`** | `1,137` | `0.024` | `0.098` | `76.3%` | `0.025` | `0.74 / 0.96` | `0.9754 (1.056)` | `0.050 / 0.305` | `28.3× (0.77)` | `-42%` | `H7 (2.25×)` | `H13 (0.50×)` |
| **`pretzel`** | `871` | `0.014` | `0.021` | `76.2%` | `0.013` | `0.42 / 0.92` | `0.9956 (1.036)` | `0.021 / 0.223` | `26.3× (0.76)` | `-7%` | `H15 (3.42×)` | `H11 (0.98×)` |
| **`butterfly`** | `700` | `0.018` | `0.037` | `76.8%` | `0.013` | `0.59 / 0.93` | `0.9859 (1.044)` | `0.026 / 0.204` | `30.3× (0.79)` | `-32%` | `H10 (2.15×)` | `H14 (0.81×)` |
| **`lizard`** | `678` | `0.010` | `0.012` | `77.7%` | `0.029` | `0.32 / 0.73` | `0.9926 (1.142)` | `0.023 / 0.294` | `39.8× (0.81)` | `-20%` | `H10 (4.09×)` | `H5 (0.24×)` |
| **`planarian`** | `553` | `0.011` | `0.018` | `76.0%` | `0.018` | `0.69 / 0.95` | `0.9811 (1.131)` | `0.026 / 0.186` | `45.2× (0.79)` | `-18%` | `H12 (2.80×)` | `H11 (0.89×)` |

---

## 4. Distillation into Three General Principles of Self-Repairing Computation

Although the ten laws above were extracted inside 2D emoji-growing cellular automata, none of their underlying mathematics is specific to pixels. Grouping Laws 1–10 yields **three domain-independent principles** that form the architectural foundation of VITA:

1. **Principle I — Wound-Triggered Sparsity (from Laws 5, 6, 7):**  
   *Allocate compute and adaptation strictly where local prediction error or boundary mismatch ("wounds") exceeds threshold; keep intact regions at zero drift and near-zero compute.* Just as `ex3` NCAs automatically focus `30×` compute at cut margins via dedicated wound-alarm neurons while `100%` of intact interior cells stay quiet, general adaptive systems should run cheap System-1 consensus at rest and wake localized System-2 repair only on surprise spikes.
2. **Principle II — Contractive Homeostasis ($\rho < 1$) & Asynchronous Invariance (from Laws 3, 4, 10):**  
   *Guarantee infinite persistence and clock-free causal-order invariance via spectrally bounded, negative-diagonal contractive updates ($\rho < 1$) with spatially desynchronized asynchronous updates or damped step scaling ($\alpha < 1$).* Without $\rho < 1$, recurrent state drifts (`ex1`); without asynchronous desynchronization or step damping, high-gain Sobel coupling suffers synchronous spatial overshoot ($\rho_{\text{Fourier}}(\alpha=1) > 1$ at $p = 1.0$).
3. **Principle III — Factorized Blueprints & Modular Zero-Forgetting DNA Cores (from Laws 1, 2, 8, 9):**  
   *Separate universal local transport/coordinate consensus from compact, swappable target/physics payloads ("DNA").* Rather than entangling spatial propagation and task knowledge inside one monolithic weight matrix that forgets when updated, factorizing the universal contractive engine from compact rule payloads enables instant zero-training compilation and `0.0%`-forgetting continual expansion.

---

## 5. Constructive Verification Across Four Escalating Domains

To prove that these three principles are **sufficient**—not merely descriptive—we engineered four progressively broader systems directly from them.

### 5.1 Verification I — Training-Free Morphogenesis DNA Compiler (`src/foundations/dna_compiler.py`)
Implementing Principle I–III explicitly in an 8-channel local `3×3` cellular engine—where `ch 4` is living body/scaffold presence, `(ch 5, ch 6)` obey an exact Sobel harmonic coordinate consensus law, `ch 7` tracks wound-frontier activity, and `ch 0..3` damp contractively toward a swappable `.dna.json` genome—eliminates backpropagation entirely (`0` SGD steps). Verified live via `experiments/foundations/06_verify_dna_compiler.py`:

| Target Pattern | DNA Mode (`0` SGD) | Compile Time | Params / Size | Grow RMSE | Persist RMSE | Half-Cut Heal | **1-Pixel Far-Edge Heal** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Distill Lizard** | Neural-Fourier (closed-form Ridge) | `142.5 ms` | `4,805 / 12.8 KB` | `0.0364` | **`0.00000`** | **`0.0000`** | **`0.0000`** |
| **Holed Mandala** | Neural-Fourier (closed-form Ridge) | `85.8 ms` | `4,805 / 12.8 KB` | `0.0559` | **`0.00000`** | **`0.0000`** | **`0.0000`** |
| **Disconnected "VITA"** | Neural-Fourier (invisible scaffold) | `63.7 ms` | `4,805 / 12.8 KB` | `0.0572` | **`0.00000`** | **`0.0000`** | **`0.0000`** |
| **Shaded Planet** | Neural-Fourier (closed-form Ridge) | `70.9 ms` | `4,805 / 12.8 KB` | `0.0350` | **`0.00000`** | **`0.0000`** | **`0.0000`** |
| **Distill Lizard** | Exact Spline Genome | **`0.4 ms`** | `9,240 / 12.2 KB` | **`0.0004`** | **`0.00000`** | **`0.0000`** | **`0.0000`** |
| **Holed Mandala** | Exact Spline Genome | **`0.3 ms`** | `9,660 / 12.7 KB` | **`0.0004`** | **`0.00000`** | **`0.0000`** | **`0.0000`** |
| **Disconnected "VITA"** | Exact Spline Genome | **`1.2 ms`** | `6,270 / 8.3 KB` | **`0.0000`** | **`0.00000`** | **`0.0000`** | **`0.0000`** |
| **Shaded Planet** | Exact Spline Genome | **`0.3 ms`** | `5,720 / 7.6 KB` | **`0.0003`** | **`0.00000`** | **`0.0000`** | **`0.0000`** |

Because the RGBA readout damps contractively (`color_damping = 0.45`) and the local Sobel harmonic coordinate consensus contracts spatial gradient discrepancies (orthogonal to the constant zero-mode $\mathbf{1}$; note that as an unanchored row-stochastic Markov/Poisson average, the $(u, v)$ operator has $\lambda_{\max} = 1$, so it preserves any uniform coordinate offset rather than damping mean coordinate perturbations), **every surviving pixel carrying its body-frame coordinate $(u, v)$ is `100%` totipotent** (`0.0000` regeneration RMSE even from a single far-edge pixel), disconnected multi-island text (`V I T A`) grows via invisible alpha-zero morphogen scaffolds, and arbitrary continuous rotations and zooms execute zero-shot without recompilation. (Note that `exact_spline` mode stores a quantized `uint8` bilinear-interpolated RGBA+mask tissue field directly rather than fitting neural weights, whereas `neural_fourier` solves a closed-form 1-shot Ridge system.)

### 5.2 Verification II — Wound-Triggered System 1/2, Hierarchy & Official Unfiltered ARC-AGI
Lifting Principles I–II from image grids to constraint-satisfaction and symbolic-program reasoning (`src/foundations/cognitive_engine.py`, `experiments/foundations/07–13`):
- **Analytic & Learned Contractive System 2:** On dynamic Maze and Sudoku shocks, wound-triggered propagation achieves **`100%` optimal recovery** while saving **`95%–98%` compute** versus dense recomputation. A fully learned S2 (`0` hand-coded rules) spontaneously rediscovers `-1.91` negative-diagonal peer inhibition and achieves **`>180×` lower long-horizon drift** than unconstrained `ex1`-style rollouts.
- **Hierarchical Multi-Scale Contractive World Models:** On `32×32` ~208-hop mega-labyrinths, multi-scale consensus solves **`3.71×` faster** (`81.0%` fewer updates; `99.4%` savings on minor shocks) and lifts fully learned zero-Bellman 55-hop accuracy from **`0% → 100%`** (`3,184` params).
- **Official Unfiltered ARC-AGI (`300` Tasks, Zero Pretraining, Zero LLM Calls):** Combining wound-triggered program repair with Reptile meta-priors (`+65.3%` 0-shot, `+7.8%` in 5 steps / `2.4 ms`) achieves **`56 / 300` (`18.7%` exact grid match: `26.0%` training, `11.3%` evaluation)** purely from local test-time cellular/program adaptation.

### 5.3 Verification III — Zero-Forgetting Continual Physics Discovery from Raw `224×224` RGB Video
Applying Principle III (factorized frozen cores + wound-spawned compact Residual DNA payloads) to sequential visual physics (`T1 Gravity+Wind → T2 Vortex → T3 Drag`, `Stages 3–5B`):
- **Zero-Forgetting Continual Learning:** Standard monolithic fine-tuning catastrophically forgets Task 1 (`3.13 → 14.04 → 12.10 px`) and Task 2 (`3.23 → 12.75 px`). VITA detects prediction-error wounds, freezes prior cores, and spawns fresh `1,380`-parameter Residual DNA cores in **`0.12–0.16 s` CPU**, maintaining **`0.0%` catastrophic forgetting** (`Task 1: 2.83 → 3.17 → 3.14 px`).
- **Open-World `224×224` Creature Video (`DINOv2 + ResNet18`, Zero Visual Fine-Tuning):** Achieves `0.71 px` average tracking (`16.4×` better than a circular-ball CNN), `98%–100%` zero-shot unknown-occluder detection, and autonomous discovery of a novel `auto_vortex` force field in `0.15 s`—cutting real-physics MPC miss distance **`3.8×`** (`17.25 px / 0%` hit rate → **`4.52 px / 70%`** hit rate).

### 5.4 Verification IV — Non-Visual Grounded Extension: Real Codebase AST Dependency Repair
Applying the exact same wound-triggered propagation law to the live Python AST graph of the `vita` repository itself (`39` modules, `395` symbols, `Stage 6`): across `6` injected breaking-change shocks, local wound propagation achieves **`100%` recall and `100%` precision** while saving **`98.0%` compute** (`0.31–2.13 ms/shock`), with **`0.0%` hallucination** across `24` dual-domain grounding prompts.

---

## 6. Honest Limitations & Boundary Conditions

1. **Pretrained Corpus Scope:** Our mechanistic audit examines all `31` publicly released Distill Growing NCA checkpoints (`48 → 128 → 16` architecture on 2D emoji targets). Alternative NCA architectures (e.g., attention-augmented, 3D volumetric, or continuous-time Neural ODE NCAs) may shift quantitative constants such as the `75.7%` Sobel ratio or `5.6`D PCA dimension.
2. **Non-Universal Single-Cell Totipotency in Trained NCAs:** As Law 9 demonstrates honestly, while isolated core cells outperform edge cells by `20×` in `ex3`, single-pixel totipotency succeeds (`>0.70×` area) in only `3/11` `ex3` models from an arbitrary deep-interior cell—confirming that trained NCAs learn the exact damage distribution they were exposed to rather than unconstrained infinite self-reconstruction.
3. **Synchronous vs. Asynchronous Stabilization Mechanism:** Our Law 4 breakdown at $p = 1.0$ arises from spatial Sobel-coupling overshoot ($\rho_{\text{Fourier}}(\alpha=1) = 1.083 > 1$ in `10/11` `ex3` models). Both asynchronous neighbor desynchronization (`p = 0.5`) and deterministic step-halving ($\Delta s \leftarrow 0.5\Delta s$, giving $\rho_{\text{Fourier}}(\alpha=0.5) = 0.951 < 1$) stabilize the dynamics, though via distinct mathematical mechanisms (spatial desynchronization vs. halving the deterministic step size).
4. **DNA Compiler Expressivity & Coordinate Zero-Mode:** The training-free Morphogenesis DNA Compiler achieves exact `0.0000` regeneration and `100%` 1-pixel totipotency by storing a compact coordinate-indexed tissue field (`7.6–12.8 KB`; `exact_spline` is a quantized bilinear grid lookup) and assuming surviving cells retain noiseless body-frame coordinates $(u, v)$ (since unanchored harmonic coordinate consensus has $\lambda_{\max} = 1$ for constant shifts); unlike end-to-end learned NCAs, it does not learn emergent multi-agent behaviors beyond the compiled blueprint unless paired with learned residual DNA cores (Section 5.3 and Paper 2).

---

## 7. Reproducibility & Bridge to Paper 2

All experiments in this paper execute deterministically on a single CPU in minutes with zero external API calls ([github.com/Nulllife-Lab/vita-core](https://github.com/Nulllife-Lab/vita-core)):

```powershell
# 1. Single-organism verification, deep dissection & causal surgery (ex3_lizard)
.venv\Scripts\python.exe experiments\foundations\01_verify_lizard.py
.venv\Scripts\python.exe experiments\foundations\02_dissect_lizard.py
.venv\Scripts\python.exe experiments\foundations\03_causal_experiments_lizard.py

# 2. Original 31-model cross-regime comparison & training-free DNA Compiler
.venv\Scripts\python.exe experiments\foundations\05_compare_all_models.py
.venv\Scripts\python.exe experiments\foundations\06_verify_dna_compiler.py

# 3. Complete 31-model, 10-law unified audit (generates Table 3.1, 3.3 & Fig. 1)
.venv\Scripts\python.exe experiments\foundations\62_paper1_all_nca_laws_audit.py
```

**Primary Artifacts:** [`62_paper1_all_nca_laws.png`](../../outputs/foundations/62_paper1_all_nca_laws.png) | [`62_paper1_all_nca_laws_summary.json`](../../outputs/foundations/62_paper1_all_nca_laws_summary.json) | [`02_lizard_dissection.png`](../../outputs/foundations/02_lizard_dissection.png) | [`03_lizard_causal_panels.png`](../../outputs/foundations/03_lizard_causal_panels.png) | [`05_regime_comparison.png`](../../outputs/foundations/05_regime_comparison.png) | [`06_dna_exact_showcase.png`](../../outputs/foundations/06_dna_exact_showcase.png).

**Bridge to Paper 2:** Having reverse-engineered **ten quantitative laws** from Growing NCAs and distilled them into **three general principles**—*Wound-Triggered Sparsity*, *Contractive Homeostasis ($\rho < 1$)*, and *Modular Zero-Forgetting DNA Cores*—**Paper 2** lifts these principles into a full post-Transformer cognitive and embodied architecture: **VITA Core (`v1–v5`)**, featuring Concept-JEPA language planning in pure **Rust + `wgpu` (Vulkan)** and `<5 ms / 200+ Hz` real-time **MuJoCo & 14-DOF MicroDuck** shock adaptation.

---

## Acknowledgments

The author acknowledges Google AI models for interactive research assistance, mathematical analysis, implementation support, and manuscript preparation throughout the VITA research program. All research direction, experimental choices, verification, and scientific responsibility remain solely with the author.

---

## References

1. Mordvintsev, A., Randazzo, E., Niklasson, E., & Levin, M. (2020). *Growing Neural Cellular Automata.* Distill, 5(2), e23. https://distill.pub/2020/growing-ca/
2. Levin, M. (2019). *The Computational Boundary of a "Self": Developmental Bioelectricity Drives Multicellularity and Scale-Free Cognition.* Frontiers in Psychology, 10, 2688.
3. Levin, M. (2022). *Technological Approach to Mind Everywhere: An Experimentally-Grounded Framework for Understanding Diverse Bodies and Minds.* Frontiers in Systems Neuroscience, 16, 768201.
4. Turing, A. M. (1952). *The Chemical Basis of Morphogenesis.* Philosophical Transactions of the Royal Society of London B, 237(641), 37–72.
5. Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality.* 15th European Signal Processing Conference (EUSIPCO), 606–610.
6. Chollet, F. (2019). *On the Measure of Intelligence (ARC-AGI).* arXiv:1911.01547.
7. Nichol, A., Achiam, J., & Schulman, J. (2018). *On First-Order Meta-Learning Algorithms (Reptile).* arXiv:1803.02999.
