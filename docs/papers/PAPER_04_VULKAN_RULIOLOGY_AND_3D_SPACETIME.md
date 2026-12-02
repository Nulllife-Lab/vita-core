# Trillion-Scale Ruliology and Closed-Loop 3+1D Discrete Spacetime on Consumer Rust + Vulkan Hardware

**Series Position:** VITA Paper 4 of 4 *(High-Throughput GPU Ruliology, Discrete Curvature & Closed-Loop Spacetime Evolution)*  
**Author:** Francis Renzaho (`frank@nulllife.dev`)  
**Code & Reproducibility:** [https://github.com/Nulllife-Lab/vita-core](https://github.com/Nulllife-Lab/vita-core)  
**Lineage:** Built on the Three Laws of Growth & Repair extracted from **Growing Neural Cellular Automata** (Paper 1; Mordvintsev et al., 2020), **VITA Core `v5`’s pure Rust + `wgpu` Vulkan compute engine** (Paper 2), and **VITA’s Bounded Observer & Empirical Renormalization framework** (Paper 3).  
**Keywords:** Computational Ruliology, Rust + Vulkan (`wgpu`), 2D/3D Cellular Automata, Wolfram Hypergraphs, Exact Ollivier–Ricci Curvature, Spectral Dimension, Emergent Discrete Spacetime.

---

## Abstract

Because coarse-graining microscopic dynamics is empirically many-to-one (Paper 3, `P2.3`), macroscopic observations alone cannot uniquely invert back to a single fundamental micro-rule. Computational ruliology instead requires **high-throughput forward screening and closed-loop evolutionary search** across vast spaces of discrete rules. Repurposing VITA `v5`’s vendor-neutral **Rust + `wgpu` (Vulkan)** compute engine and multi-threaded zero-allocation Rust graph kernels on a single consumer workstation (`AMD Radeon RX 9060 XT` + 28-thread CPU), we present an end-to-end telescope across four discrete rule frontiers:

1. **Exhaustive 2D Cellular Automata (`P2.4`):** A bit-parallel WGSL full-adder kernel simulates **all `262,144` 2D outer-totalistic Life-like universes (`B0..8 / S0..8`)** for `200` generations × `2` soups (`107.37 Billion` cell updates) in **`46.4 ms`** (**`2.31 Trillion` cell-updates/sec**, **`144,693×`** faster than Python NumPy CPU), producing an exact 4-class taxonomy (`77.4%` chaos/strobe, `15.1%` frozen/periodic, `2.1%` dead, `5.5%` localized particles) and blindly rediscovering **Conway’s Game of Life (`B3/S23`) in the Top `1.10%`**.
2. **Evolutionary 3D Cellular Automata (`P3.1`):** A workgroup-cooperative LDS WGSL 26-neighbor Moore kernel evaluates `102,400` 3D `16³` universes (`30.20 Billion` voxel updates) in **`142.1 ms`** (`212.5B` voxel-updates/s, **`4,167×`** vs. CPU), achieving an **`88.7×`** evolutionary lift inside the $2^{53} \approx 9.01 \times 10^{15}$ vacuum-conserving 3D Life space and surfacing novel 3D particle rules (`pscore = 0.696`) that outperform Carter Bays’ iconic 3D Life `4555` (`0.574`) on held-out 3D soups.
3. **1,000,000-Universe 2-Edge & 25.34-Trillion Labeled 3-Edge Discrete Spacetime (`P3.2–P4.1B`):** A zero-allocation flat-CSR Rust engine screens **`1,000,000`** 2-edge Wolfram hypergraph rules in **`1.02 s`** (`981,488` rules/sec), runs **50× asymptotic continuum scaling to `N = 16,000`**, and computes exact $\alpha = 0.5$ $W_1$ **Ollivier–Ricci curvature** (verified $R \equiv 0.000$ on flat $\mathbb{Z}^1, \mathbb{Z}^2, \mathbb{Z}^3$) plus 4D causal light cones and controlled two-defect geodesic interactions — isolating **`330 / 1,000,000` (`0.033%`) Ricci-flat 3D vacua**, highlighted by `HG_712519` ($d = 3.00 \pm 0.03$, `max_deg = 17`, $R_{\text{bulk}} = +0.003$, $R_{\text{core}} = -0.345$, $c_{\text{eff}} = 1.82$, $\Delta d_{\text{grav}} = -4.6\%$). Extending to a **`2.26 Trillion`** labeled ($3 \sum_{k=5}^{12}\binom{56}{k} = 2.256 \times 10^{12}$, before unlabeled-vertex isomorphism quotients) 3-edge grammar with exact measure-weighted $O(1)$ undirected-degree algebraic pruning (`62.34%` = `1.41 Trillion` pruned at `41.8M` rules/s) evolves leaf-free 3D rules (`Evo #1`: $d = 2.95 \pm 0.04$, `inv = 0.97`, $R_{\text{bulk}} = +0.025$, $c = 2.29$, $R^2 = 0.86$, $\Delta d = -2.8\%$; `Evo #2`: $d = 2.93 \pm 0.10$, `max_deg = 10`, `inv = 1.00`, $R_{\text{bulk}} = -0.017$, $c = 2.79$, $R^2 = 0.91$, $\Delta d = -9.9\%$) in **`3.69 s`**.
4. **Known-Physics Falsification with Null Controls & Closed-Loop Spectral Closure (`P4.1C–P4.1D`):** Auditing top discovered 3+1D rules directly against **three controls**—a flat `20³` Euclidean lattice ($\mathbb{Z}^3$), `Wolfram_2D_Sheet`, and a matched **`Random_ER_Null` Erdős–Rényi random graph**—rigorously separates genuine rule-specific geometry from generic graph-theoretic tautologies: (a) negative Ollivier–Ricci vs. degree correlation (`r = -0.47` to `-0.66`), leapfrog shadow-Hamiltonian drift (`10⁻¹⁵`), and static 1-hop degree-volume walk trapping (`79%–88%`) all appear **equally or more strongly on `Random_ER_Null`** (`r = -0.739`, `2.2e-15`, `78%` trap) because they are built-in sparse-graph/integrator identities (and the Ricci-vs-degree sign is opposite to General Relativity's spatial Hamiltonian constraint ${}^{(3)}R = +16\pi G\rho > 0$); (b) meanwhile, diffusion spectroscopy exposes spontaneous **UV spectral dimensional reduction ($d_H \approx 3.0 \to d_s \approx 1.61–2.11$)** and steeper dispersive impulse attenuation ($\gamma = 4.18–4.90$ vs. `3.24` on flat $\mathbb{Z}^3$). Feeding exact heat-kernel $d_s(\tau)$, undirected-degree-2 leaf filtering, and anti-drift `N = 6,000` evaluation back into evolution across a **`25.34 Trillion`** labeled cross-linked 3-edge space (`4.10 s`) **closes the spectral-dimension gap** (`DS3_Evo #1` @ `N = 10,002`: **$d_H = 3.15, d_s = 2.90$, `inv = 1.000`, $c = 1.57$ ($R^2 = 0.85$)**; `DS3_Evo #2`: **$d_H = 3.29, d_s = 3.04$, $c = 1.23$ ($R^2 = 0.86$), $\Delta d = -2.0\%$**; `DS3_Evo #3`: **$d_H = 3.40, d_s = 3.02$, $R_{\text{bulk}} = +0.011$, $c = 0.71$ ($R^2 = 0.94$)**), while transparently mapping remaining trade-offs in bulk curvature, finite-radius dimension bias, and dispersive wave scattering.

Throughout all four stages, **adversarial evolutionary loopholes and null controls directly surfaced missing physical axioms and measurement tautologies** — empty-vacuum conservation (`B0 = 0`), discrete manifold locality (`max_deg` and diameter bounds), 50× asymptotic continuum stability, undirected degree-2 leaf prevention, and Erdős–Rényi null benchmarking — demonstrating automated high-throughput screening as a fast, falsifiable red-teaming instrument.

---

## 1. Introduction

Modern discrete approaches to complex systems and emergent spacetime — from cellular automata (Conway, 1970; Wolfram, 1985, 2002; Bays, 1987) to Wolfram hypergraph rewriting (Wolfram, 2020) and Causal Dynamical Triangulations (Ambjørn, Jurkiewicz & Loll, 2005) — confront two severe barriers:

1. **Astronomical Rule Spaces:** While 1D Elementary Cellular Automata contain only $2^8 = 256$ rules and 2D outer-totalistic Life-like rules contain $2^{18} = 262,144$ rules, 3D Moore-neighborhood cellular automata span $2^{54} \approx 1.80 \times 10^{16}$ rules, and 3-edge multi-arity Wolfram hypergraph grammars span $10^{12}$–$10^{14}$ rules. Naive CPU exploration evaluates tens of rules per second, rendering systematic cartography infeasible.
2. **Metric Spoofing & Finite-Size Mirages:** Automated scorers evaluating candidate rules without human supervision frequently select mathematical artifacts — vacuum-strobing rules, diameter-2 small-world star hubs, or finite-size hyperbolic graphs that mimic 3D scaling at `N = 300` before blowing up at `N = 10,000`.

This paper is the fourth in the chronological **VITA** research series. Paper 1 extracted three general laws of growth and repair from **Growing Neural Cellular Automata** (Mordvintsev et al., 2020) — *Wound-Triggered Sparsity*, *Contractive Homeostasis*, and *Modular Zero-Forgetting DNA Cores*. Paper 2 translated those laws into **VITA Core `v1–v5`**, building a vendor-neutral **pure Rust + `wgpu` (Vulkan)** compute engine on consumer AMD hardware. Paper 3 applied VITA’s bounded observers to Wolfram’s Open Problems (`W1–W5`), real continuous PDEs (`P1.1–P1.5`), and an **Empirical Renormalization Group transfer matrix (`P2.3`)** proving many-to-one universality across distinct micro-rules.

Here, **Paper 4** repurposes VITA `v5`’s Rust + Vulkan compute architecture into a **millisecond-to-second ruliology and discrete spacetime telescope** (`P2.4`, `P3.1–P3.3`, `P4.1–P4.1D`). Rather than claiming analytic continuum proofs of real-world quantum gravity, our contribution is a **fast, reproducible, falsifiable computational framework** that: (a) exhaustively maps 2D rule space and searches $10^{13}$–$10^{16}$ 3D/hypergraph spaces in seconds, (b) systematically benchmarks discovered discrete universes against **five exact laws of known physics** and Euclidean controls, and (c) closes the loop by feeding diagnosed physical gaps directly back into evolutionary synthesis.

---

## 2. Methods & Native Rust / Vulkan Architecture

All benchmarks were executed on a single consumer workstation: **AMD Radeon RX 9060 XT (Vulkan via `wgpu v24`)** and a **28-thread x86-64 CPU**, using zero external network services and zero proprietary CUDA dependencies (`src/physics/rust_ruliology/`).

### 2.1 Unsupervised Wound-Sparsity Observables (Zero Rule-Bit Peeking)
Extending VITA’s wound-triggered sparsity (Paper 1) and W3 reducibility scanner (Paper 3), every 2D and 3D cellular automaton is scored strictly from post-transient spatiotemporal fields (never inspecting rule bits):
- **1-step flip activity (`act1`):** $\langle s(t) \oplus s(t-1) \rangle$. Purely physical non-strobing vacuum condition (`act1 < 0.45` in 2D, `< 0.35` in 3D) rejects full-vacuum strobe rules.
- **2-step moving wound activity (`act2`):** $\langle s(t) \oplus s(t-2) \rangle$, implicitly filtering period-2 static blinkers.
- **Quiet-ether spatial fraction (`ether`):** Fraction of spatial blocks (`16` `8×8` quadrants in 2D; `64` `4×4×4` subcubes in 3D) containing zero `act2` activity.
- **Localized track continuity (`cont`):** Fraction of `act2(t-1)` active sites persisting inside the 1-hop dilated neighborhood of `act2(t)`.
- **Unsupervised Class-4 Particle Richness (`pscore`):** Product of `ether`, `cont`, a log-Gaussian activity band centered in the sparse moving regime, and a mild low-density preference.

### 2.2 Hardware Compute Kernels
- **2D Bit-Parallel WGSL Engine (`scan_262k_lifelike.wgsl`, `P2.4`):** Each GPU thread holds an entire `32×32` periodic torus in `32` `u32` bitboards (`128 B/universe`) and computes exact 8-neighbor Moore sums across 32 cells simultaneously via bitwise carry-save full adders. Dispatched in 4 Windows-TDR-safe chunks of `65,536` rules (`1,024` workgroups × `64` threads).
- **3D Workgroup-Cooperative LDS WGSL Engine (`scan_3d_lifelike.wgsl`, `P3.1`):** One workgroup of `64` threads simulates one `16×16×16` (`4,096`-voxel) periodic 3D torus in `5.25 KB` of workgroup shared memory (`var<workgroup>`). Each thread owns four 16-bit X-rows (`64` voxels) and computes exact 26-neighbor Moore sums via a bit-parallel `add9_bits` + 5-bit ripple-carry tree. Because all 64 threads in a wavefront share one 53-bit rule, neighbor-count masking executes with **100% branch uniformity** across AMD RDNA wavefronts.
- **Zero-Allocation Flat-CSR Rust Hypergraph Engine (`P3.2–P4.1D`):** Rules are represented as `Copy` stack structs; outgoing incidence lists use flat pre-allocated `head`/`next` arrays (`0` inner-loop heap allocations), achieving **`981,488` hypergraphs/sec** across 28 CPU threads.

### 2.3 Exact Geometric, Curvature & 4D Causal Observables
For any evolved spatial hypergraph $G = (V, E)$ (converted to simple undirected adjacency):
1. **Combinatorial Hausdorff Dimension $d_H(r)$:** Multi-source geodesic ball scaling $d_H(r) = \ln(|B(r+1)| / |B(r)|) / \ln((r+1)/r)$ evaluated strictly below finite-size saturation ($|B(r)| < 0.65 |V|$).
2. **Dual-Schedule Causal-Order Invariance (`inv`):** Consistency of vertex count, edge count, and $d_H$ across FIFO canonical matching (Schedule A) vs. reversed LIFO matching (Schedule B).
3. **Exact $\alpha = 0.5$ $W_1$ Ollivier–Ricci Curvature (`P3.3–P4.1D`):** For each edge $(u, v)$, lazy random-walk measures $\mu_u(u) = 0.5, \mu_u(w) = 0.5/\deg(u)$ have pairwise graph distances $d(x, y) \in \{0, 1, 2, 3\}$ computable via sorted binary search and intersection. After canceling identical-vertex mass ($d = 0$), exact 1-Wasserstein distance $W_1(\mu_u, \mu_v)$ is solved to integer precision ($10^{-6}$) via Successive Shortest Augmenting Path min-cost flow, giving $\kappa_{OR}(u, v) = 1 - W_1(\mu_u, \mu_v)$ and scalar curvature $R(v) = \deg(v)^{-1} \sum_{w \sim v} \kappa_{OR}(v, w)$. Mathematically, $R \equiv 0.000$ on all flat Euclidean lattices $\mathbb{Z}^1, \mathbb{Z}^2, \mathbb{Z}^3$.
4. **4D Twin-Universe Causal Light Cones & Two-Defect Interaction (`P4.1–P4.1D`):**
   - *Light Cone:* Evolve identical base graph $G_0$ (`N ≈ 1,200–1,400`) vs. a locally poked twin $G_0'$ for $t = 1..6$ generations, comparing strictly **ID-shift-invariant** local degrees and persistent-vertex incidence (`u, v < N_0`) to extract perturbation front radius $r_{\text{front}}(t) \approx c_{\text{eff}} \cdot t$ and linearity $R^2_{\text{cone}}$.
   - *Controlled Two-Defect Interaction:* Across independent bulk vertex pairs $(A, B)$ at exact initial distance $r_0$, compare final geodesic distance $d_{\text{mass}}(A, B)$ after injecting localized topological defect clusters at $A$ and $B$ against $d_{\text{vac}}(A, B)$ on the exact same unperturbed vacuum pair: $\Delta d_{\text{grav}} = (d_{\text{mass}} - d_{\text{vac}}) / d_{\text{vac}}$ (`< 0` = attractive contraction, `> 0` = repulsive expansion).
5. **Known-Physics & Null-Control Lab (`P4.1C–P4.1D`):**
   - *Heat-Kernel Spectral Dimension:* Exact probability-conserving lazy random walk $p_{\tau+1} = \frac{1}{2} p_\tau + \frac{1}{2} A D^{-1} p_\tau$ (note: $A D^{-1}$ acts on probability column vectors, conserving $\mathbf{1}^\top p_\tau = 1$ on non-regular graphs), yielding $d_s(\tau) = -2 \, d\ln P_{\text{ret}}(\tau) / d\ln \tau$ and walk dimension $d_w$ from $\langle r^2(\tau) \rangle \propto \tau^{2/d_w}$.
   - *Symplectic Scalar Wave Impulse:* CFL-stable Verlet integration $\phi_{t+1} = 2\phi_t - \phi_{t-1} - c_w^2 L_{\text{sym}} \phi_t$ ($c_w^2 = 0.20$) from a single-site delta impulse $\phi_0 = \delta_{v_0}$, verifying the exact leapfrog shadow-Hamiltonian $H_t = \frac{1}{2}\|\phi_t - \phi_{t-1}\|^2 + \frac{1}{2}c_w^2\langle\phi_t, L_{\text{sym}}\phi_{t-1}\rangle$ (which is algebraically conserved to machine precision on *any* symmetric $L_{\text{sym}}$) and measuring dispersive shell-peak decay $I_{\text{peak}}(r) \propto r^{-\gamma}$ benchmarked directly against the flat $\mathbb{Z}^3$ control (`γ = 3.24`, distinct from a continuous steady-state $1/r^2$ point source).
   - *Static Local-Volume Walk Trapping Control:* Relative 12-step lazy random-walk escape probability $P_{\text{esc}}(M) / P_{\text{esc}}(0)$ past $r \ge 3$ when $M \in \{0, 2, 5, 10, 18\}$ interconnected vertices are statically attached to the 1-hop ball of $v_0$ (benchmarked against both $\mathbb{Z}^3$ and `Random_ER_Null` to separate rule-specific geometry from generic Markov degree-volume trapping).

---

## 3. Results — Exhaustive 2D & Evolutionary 3D Cellular Automata (`P2.4`, `P3.1`)

Figure 1 ([`65_paper4_vulkan_ruliology_spacetime_master.png`](../../outputs/physics/65_paper4_vulkan_ruliology_spacetime_master.png)) presents the unified 6-panel overview across all four discrete rule frontiers, generated directly from the verified JSON logs (`54`–`61`).

![Paper 4 Master Dashboard: Trillion-Scale Vulkan Ruliology and Closed-Loop 3+1D Discrete Spacetime](../../outputs/physics/65_paper4_vulkan_ruliology_spacetime_master.png)

### 3.1 Exhaustive Scan of All `262,144` 2D Life-Like Universes (`P2.4`)
Running `vita_ruliology_wgpu` on the AMD RX 9060 XT completed **all `262,144` 2D rules × `32×32` × `200` steps × `2` trials (`107.37 Billion` cell updates)** in **`0.0464 s`** (`5,650,276` universes/sec; **`2,314.35 Billion` cell-updates/sec**), a measured **`144,693×` speedup** over Python NumPy CPU (`39.1` univ/s, `111.9 min` estimated). See [`54_physics_p24_262k_vulkan_scanner.png`](../../outputs/physics/54_physics_p24_262k_vulkan_scanner.png).

| Exact 262,144-Universe 2D Taxonomy | Count | Fraction |
| :--- | ---: | ---: |
| **Class 3 (Chaos / Vacuum Strobe)** | `202,892` | `77.4%` |
| **Class 2 (Frozen / Periodic)** | `39,502` | `15.1%` |
| **Class 4 (Localized Particles / Gliders)** | `14,363` | `5.5%` |
| **Class 1 (Dead / Uniform)** | `5,387` | `2.1%` |
| **Total (Exact Exhaustion)** | **`262,144`** | **`100.0%`** |

Completely blind to rule notation, VITA rediscovered **Conway’s Game of Life (`B3/S23`) at Rank `#2,883 / 262,144` (`Top 1.10%`)**, **DryLife (`B37/S23`, `Top 1.58%`)**, **Pedestrian Life (`B38/S23`, `Top 1.58%`)**, and **HighLife (`B36/S23`, `Top 2.22%`)**, alongside top uncharted sparse glider/oscillator rules (`#1 B46/S023468`, `pscore = 0.804`, `ether = 0.84`, `cont = 0.97`). Symmetric domain-annealing rules (`Day & Night`, `Anneal`) ranked top `2.8%` during transient coarsening (`t = 36..63`, `P2.1-B`) before relaxing to frozen domains by `t = 140..199` on `32×32`, cleanly separating persistent glider worlds from domain-coarsening worlds.

### 3.2 Evolutionary Search Inside $2^{53} \approx 9.01 \times 10^{15}$ 3D Life-Like Space (`P3.1`)
- **Axiom Discovery #1 (`B0` Ex-Nihilo Loophole):** Unconstrained 54-bit evolution (`B0..26 / S0..26`) exploited `B0 + S0` (spontaneous ex-nihilo matter crystallization in empty vacuum) within `141 ms`. Enforcing physical **empty-vacuum conservation (`B0 = 0`)** eliminated the exploit immediately.
- **Vacuum-Conserving 3D Evolution (`25` generations × `4,096` universes = `102,400` 3D worlds, `30.20B` 26-neighbor voxel updates in `0.1421 s` = `212.46B` vox/s, `4,167×` vs. CPU):** Population mean 3D particle score rose **`88.7×`** (`0.0014` with `17/4,096` Class-4 in Gen 0 → `0.1235` with `1,529/4,096` Class-4 in Gen 24). On 4 fresh held-out 3D soups, the top GPU-evolved rule (`B11,13,16,17,18,19,22,23,24 / S1,5,6,7,8,9,10,11,13,17,18,19,20,21,23,24`) scored **`0.6958`** (`dens = 0.079, ether = 0.75, cont = 0.99`), exceeding **Carter Bays’ iconic 3D Life `4555` (`B5/S45`, `0.5744`)**. See [`55_physics_p31_3d_vulkan_evo.png`](../../outputs/physics/55_physics_p31_3d_vulkan_evo.png).

![P2.4 Exhaustive 262,144-Universe 2D Life-Like Vulkan Super-Scanner](../../outputs/physics/54_physics_p24_262k_vulkan_scanner.png)

![P3.1 Evolutionary 3D Life-Like Vulkan Hunter inside $2^{53}$ Space](../../outputs/physics/55_physics_p31_3d_vulkan_evo.png)

---

## 4. Results — 1,000,000-Rule & 2.26-Trillion Discrete 3+1D Spacetime (`P3.2–P4.1B`)

### 4.1 Red-Teaming Missing Geometric Axioms (`P3.2` & `P3.3`)
- **Axiom Discovery #2 (Star-Hub Singularity Spoofing, `P3.2`):** Across `10,000` Wolfram hypergraphs (`0.305 s`), raw `d_H ≈ 3.0` + high defect Gini yielded `1,081` false hits dominated by diameter-2 small-world star hubs (`max_deg > 100`). Enforcing discrete **manifold locality (`max_deg ≤ 24, diam ≥ 4`)** filtered out `98.4%` of singular graphs, isolating **`17 / 10,000` (`0.17%`)** locally-bounded 3D candidates ([`56_physics_p32_10k_hypergraph_spacetime.png`](../../outputs/physics/56_physics_p32_10k_hypergraph_spacetime.png)).
- **Axiom Discovery #3 (50× Continuum Falsification, `P3.3`):** Scaling those `17` candidates **50×** from `N = 320` to **`N = 16,000`** (`0.03 s`) falsified **`12 / 17` (`71%`)** as asymptotic blowups/hubs ($d_\infty = 3.87–4.92$ or `max_deg = 74–116`) and **`1 / 17` (`6%`)** as RG-flowing back to 2D. Only **`4 / 10,000` (`0.04%`)** survived to `N = 16,000` (`HG_00517`, `HG_07046`, `HG_07213`, `HG_07841`), exhibiting flat $d(r)$ plateaus and up to **`26.0×–49.9×` geodesic lensing** around defect shells ([`57_physics_p33_continuum_gravity.png`](../../outputs/physics/57_physics_p33_continuum_gravity.png)).

### 4.2 The 1,000,000-Universe 3+1D Funnel (`P4.1`) & 2.26-Trillion 3-Edge Evolution (`P4.1B`)
Scaling our zero-allocation flat-CSR Rust telescope to **`1,000,000`** 2-edge Wolfram hypergraphs completed all three stages in **`2.51 s`** (`Stage 1: 1.02 s` = **`981,488` rules/sec**; `Stage 2: 1.41 s`; `Stage 3: 0.07 s`), yielding an exact survival funnel ([`58_physics_p41_1m_spacetime_4d.png`](../../outputs/physics/58_physics_p41_1m_spacetime_4d.png)):
$$\begin{aligned}
\text{1,000,000 Rules} &\xrightarrow{\text{Stage 1 }(N=280)} \text{4,298 Causal 3D (0.43\%)} \\
&\xrightarrow{50\times\text{ Scale }(N=16\text{k})} \text{1,124 Asymp. 3D (0.112\%)} \xrightarrow{\lvert R_{\text{bulk}}\rvert \le 0.12} \textbf{330 Ricci-Flat 3D Vacua (0.033\%)}
\end{aligned}$$

Expanding to a **`2.26 Trillion`** labeled ($3 \sum_{k=5}^{12} \binom{56}{k} = 2.256 \times 10^{12}$; note that quotienting by fresh-vertex relabeling $4! = 24$ and LHS symmetries reduces the distinct non-isomorphic rule count by $24\times$–$144\times$) 3-edge grammar (`P4.1B`), our $O(1)$ algebraic filter—updated to enforce **undirected simple degree $\ge 2$** on every fresh vertex (`adj_mask[fv].count_ones() >= 2`, preventing reciprocal `{u,v},{v,u}` directed 2-cycles from spawning degree-1 dangling leaves)—provably pruned **`62.34%`** (`1.41 Trillion` labeled rules) under exact $\binom{56}{k}$-weighted sampling at **`41.8M` rules/sec**. Over `16` generations of multi-island 4D evolution (`3.69 s`), Top-16 elite 4D fitness rose **`1.30×`** (`0.634 → 0.821`) and pushed 4D light-cone linearity up to **`R² = 0.94`** ([`59_physics_p41b_1t_evo_spacetime.png`](../../outputs/physics/59_physics_p41b_1t_evo_spacetime.png)):

| Discovered Universe | Labeled Space | `d_inf` (`N=16k`) | `max_deg` | `causal_inv` | `R_bulk` / `R_core` | Light Cone `c (R²)` | Two-Defect `Δd_grav` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HG_712519` (`P4.1 #1`)** | `1,000,000` (2-edge) | **`3.00 ± 0.03`** | `17` | `0.949` | **`+0.003`** / `-0.345` | `1.82` (`0.80`) | **`-4.6%`** *(Attractive)* |
| **`P4.1B Evo #1` (Leaf-Free)** | `2.26 × 10¹²` (3-edge) | **`2.95 ± 0.04`** | `18` | `0.97` | **`+0.025`** / `-0.319` | **`2.29` (`0.86`)** | **`-2.8%`** *(Attractive)* |
| **`P4.1B Evo #2` (Leaf-Free)** | `2.26 × 10¹²` (3-edge) | **`2.93 ± 0.10`** | **`10`** | **`1.00`** | **`-0.017`** / `-0.477` | **`2.79` (`0.91`)** | **`-9.9%`** *(Attractive)* |
| **`P4.1B Evo #3` (Leaf-Free)** | `2.26 × 10¹²` (3-edge) | `2.87 ± 0.10` | `21` | `0.99` | **`-0.001`** / `-0.287` | **`2.61` (`0.94`)** | **`-4.2%`** *(Attractive)* |

---

## 5. Results — Known-Physics & Null-Control Audit (`P4.1C`) & Closed-Loop `d_s → 3.0` Evolution (`P4.1D`)

### 5.1 Five-Law Known-Physics Audit with `Random_ER_Null` Control (`P4.1C`, `0.14 s`)
Auditing canonical discovered 3+1D rules directly against **three controls**—a **`20×20×20` Flat 3D Cubic Lattice ($\mathbb{Z}^3$)**, **`Wolfram_2D_Sheet`**, and a degree-matched **`Random_ER_Null` Erdős–Rényi random graph ($N = 8,000, \bar{d} = 4$)** ([`60_physics_p41c_known_physics_lab.png`](../../outputs/physics/60_physics_p41c_known_physics_lab.png))—exposes both genuine geometric signatures and three critical measurement tautologies:

| Universe (`N = 8,000`) | Test 1: `d_H` / `d_s` / `d_w` | Test 2: Ollivier–Ricci `r(R, deg)` (`R²`) | Test 3: Force `near → far` | Test 4: Impulse `γ` (`R²`, Drift) | Test 5: Static Trap `P_esc(18)/P_esc(0)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Flat_3D_Cubic_Z3`** *(Control)* | `2.73` / **`3.12`** / `1.75` | `R ≡ 0.0000` ($\operatorname{Var}(\deg)=0$) | N/A | **`3.24`** (`0.91`, `3.3e-15`) | `0.34×` (`66%` trap) |
| **`Random_ER_Null`** *(Null Control)* | `5.26` / `4.63` / `1.48` | **`-0.739` (`0.546`)** | N/A | `6.26` (`0.93`, `2.2e-15`) | **`0.22×`** (`78%` trap) |
| **`Wolfram_2D_Sheet`** *(Control)* | `2.17` / `2.12` / `2.00` | `-0.285` (`0.081`) | `-1.6% → +4.3%` *(Flat)* | `3.79` (`0.99`, `1.9e-15`) | `0.20×` (`80%` trap) |
| **`HG_712519 (1M)`** | `2.97` / `2.11` / `2.11` | `-0.659` (`0.434`) | **`-12.8% → -4.0%`** *(Decays)* | `4.83` (`0.94`, `5.3e-15`) | `0.21×` (`79%` trap) |
| **`P4.1B Legacy Evo #2`** | `3.07` / `2.05` / `2.02` | `-0.658` (`0.433`) | **`-13.6% → +1.4%`** *(Decays)* | `4.18` (`0.93`, `1.7e-15`) | `0.12×` (`88%` trap) |
| **`P4.1B Legacy Evo #1`** | `3.30` / `1.75` / `2.13` | `-0.465` (`0.216`) | `+9.0% → -3.8%` *(Core-Rep.)* | `4.90` (`0.96`, `3.9e-15`) | `0.13×` (`87%` trap) |

**Four Critical Scientific Findings from the Controls:**
1. **Spontaneous UV Spectral Dimensional Reduction & Finite-Size Calibration (Test 1):** While discovered 3D rule universes maintain `d_H ≈ 3.0–3.3`, their diffusion spectral dimension drops to **`d_s ≈ 1.61–2.11`** — reproducing the UV dimensional reduction seen in fractal discrete geometries (Ambjørn et al., 2005). Simultaneously, the `Flat_3D_Cubic_Z3` control (`d_H = 2.73`, `d_w = 1.75` vs. exact `3.00` and `2.00`) reveals a **`-0.27` finite-radius bias** in $\ln(|B(r+1)|/|B(r)|)/\ln((r+1)/r)$ at $r \le 7$ (from the $2r^2$ surface term in $|B_{\mathbb{Z}^3}(r)| = \frac{4}{3}r^3 + 2r^2 + \frac{8}{3}r + 1$) and short-$\tau$ $L_1$ bias in `d_w` ($\tau = 4..18$). Moreover, the discrepancy between $d_s = 1.75$ and $2 d_H / d_w = 3.10$ on `Legacy Evo #1` (violating homogeneous Alexander–Orbach scaling $d_s = 2 d_H / d_w$) indicates strong spatial inhomogeneity.
2. **Test 2 Negative Ricci–Degree Correlation Is a Sparse-Graph Tautology (Not Einstein Gravity):** On `Random_ER_Null` (zero physics), Test 2 scores **`r = -0.739 (R² = 0.546)`**—*stronger* than every evolved rule! Analytically, on any locally sparse graph, $\alpha = 0.5$ Ollivier–Ricci curvature obeys $\kappa_{\text{OR}}(v, w) \approx -1 + \frac{1}{\deg(v)} + \frac{1}{\deg(w)}$ (plus triangle/4-cycle corrections), forcing $R(v)$ to decrease with $\deg(v)$ automatically. Furthermore, in 3+1D General Relativity, the Riemannian Hamiltonian constraint at time-symmetry gives **positive** spatial scalar curvature ${}^{(3)}R = +16\pi G \rho > 0$ for positive mass $\rho > 0$—the **opposite sign** of negative Ollivier–Ricci curvature at high-degree hubs.
3. **Test 4 Dispersive Impulse Decay & Algebraic Energy Identity:** Because a single-site impulse $\phi_0 = \delta_{v_0}$ on a discrete lattice is dispersive (spreading over $L_1$ shells), even flat $\mathbb{Z}^3$ yields $\gamma = 3.24$ and `Wolfram_2D_Sheet` yields $\gamma = 3.79$ (distinct from the continuous steady-state $1/r^2$ law). Likewise, `10⁻¹⁵` drift of $H_t$ holds identically on `Random_ER_Null` (`2.2e-15`) as an algebraic identity of leapfrog integration on any symmetric $L_{\text{sym}}$—verifying numerical accuracy rather than emergent physics.
4. **Test 5 Static Degree-Volume Bottleneck:** Attaching $M = 18$ interconnected vertices to the 1-hop ball of $v_0$ increases local random-walk stationary volume $\pi(S) \propto \operatorname{vol}(S)$, trapping a 12-step walk by **`78%` on `Random_ER_Null`** and **`66%` on flat $\mathbb{Z}^3$** without ever invoking dynamic hypergraph rewrites.

### 5.2 Closing the Spectral Dimension Gap via Leaf-Free Closed-Loop Evolution (`P4.1D`)
Expanding to a **`25.34 Trillion`** labeled ($3 \sum_{k=6}^{14} \binom{56}{k} = 2.534 \times 10^{13}$) cross-linked 3-edge grammar and injecting **exact heat-kernel $d_s(\tau)$**, **anti-drift `N = 6,000` Hausdorff evaluation**, and **undirected simple degree $\ge 2$ leaf prevention** (fixing a directed 2-cycle `{4,5},{5,4}` bypass — **Axiom Discovery #5**) directly into evolution (`4.10 s`) closed the `d_s` gap without sacrificing linear causal cones ([`61_physics_p41d_ds3_closed_loop.png`](../../outputs/physics/61_physics_p41d_ds3_closed_loop.png)):

- **Before (`P4.1B Legacy Evo #1` @ `10,002`):** `d_H = 3.02`, **`d_s = 1.79`** (`|d_H - d_s| = 1.23`), `R_bulk = -0.019`, `c = 1.29 (R² = 0.61)`, `Δd_near = +3.3% / Δd_far = +23.2%` (note sign flip from `P4.1B`'s `-7.8%`, highlighting scale/sampling sensitivity of two-defect geodesic distance!), `Fit6 = 0.3857`.
- **After (`DS3_Evo #1` @ `10,002`, Leaf-Free):** **`d_H = 3.15`, `d_s = 2.90`, `d_w = 1.88`** (`|d_H - d_s| = 0.25`, `80%` gap closure), **`causal_inv = 1.000`**, **`c = 1.57 (R² = 0.85)`**, **`Fit6 = 0.7039` (`+82%`)**, with remaining non-zero bulk curvature (`R_bulk = -0.137`), steeper impulse decay (`γ = 5.49`), and repulsive two-defect shift (`Δd = +16.7%`).
- **Pareto Siblings (Leaf-Free @ `N = 10,002`):**
  - **`DS3_Evo #2`:** `d_H = 3.29`, **`d_s = 3.04`**, `d_w = 1.90`, `inv = 1.000`, `c = 1.23 (R² = 0.86)`, **`Δd = -2.0%` (attractive)**, `R_bulk = -0.122`, `γ = 6.26`.
  - **`DS3_Evo #3`:** `d_H = 3.40`, **`d_s = 3.02`**, `d_w = 1.93`, `inv = 1.000`, **`R_bulk = +0.011` (Ricci-flat!)**, **`c = 0.71 (R² = 0.94)`**, `Δd = +15.9%`, `γ = 6.56`.
- **Honest Pareto Trade-Offs Uncovered:** No single evolved rule simultaneously achieves Ricci-flatness (`|R_bulk| ≤ 0.12`), $d_s \approx d_H \approx 3.0$, flat-lattice impulse decay (`γ ≈ 3.24`), linear light cone ($R^2 \ge 0.85$), and distance-decaying attractive contraction (`Δd < 0`): cross-linking to raise $d_s \to 3.0$ tends to increase local degree heterogeneity (`γ = 5.49–6.56`) and shift `R_bulk` negative or `Δd` repulsive.

![P4.1C Five-Law Known-Physics Laboratory Inside Discovered 3+1D Rule Universes](../../outputs/physics/60_physics_p41c_known_physics_lab.png)

![P4.1D Closed-Loop 25.34-Trillion Evolution Closing the Spectral-Dimension Gap](../../outputs/physics/61_physics_p41d_ds3_closed_loop.png)

---

## 6. Exact Discovered Rule Catalog (Reproducible Leaf-Free Formulas)

| Identifier | Labeled Space | Exact Rewrite Rule | Highlight Verified Metrics |
| :--- | :---: | :--- | :--- |
| **`HG_712519`** | 2-Edge (`1M`) | `{{0,1},{0,2}} -> {{3,1},{4,2},{1,2},{2,4},{4,3},{0,4}}` | `d=3.00±0.03`, `R_blk=+0.003`, `near=-12.8%→far=-4.0%`, `c=1.82` |
| **`P4.1B Evo #1`** | 3-Edge (`2.26T`) | `{{0,1},{0,2},{2,3}} -> {{0,6},{1,3},{2,6},{3,4},{4,3},{4,5},{6,1},{7,5},{7,6}}` | `d=2.95±0.04`, `maxD=18`, `inv=0.97`, `R_blk=+0.025`, `c=2.29 (R²=0.86)`, `Δd=-2.8%` |
| **`P4.1B Evo #2`** | 3-Edge (`2.26T`) | `{{0,1},{0,2},{2,3}} -> {{0,1},{0,5},{1,2},{2,6},{3,6},{4,5},{6,4},{6,7},{7,4}}` | `d=2.93±0.10`, `maxD=10`, `inv=1.00`, `R_blk=-0.017`, `c=2.79 (R²=0.91)`, `Δd=-9.9%` |
| **`DS3_Evo #1`** | 3-Edge (`25.34T`) | `{{0,1},{0,2},{0,3}} -> {{0,5},{0,6},{1,2},{1,5},{1,6},{2,5},{4,3},{5,3},{6,3},{6,4}}` | `d_H=3.15`, **`d_s=2.90`**, `inv=1.00`, `c=1.57 (R²=0.85)`, `R_blk=-0.137`, `Δd=+16.7%` |
| **`DS3_Evo #2`** | 3-Edge (`25.34T`) | `{{0,1},{0,2},{0,3}} -> {{0,5},{0,6},{1,5},{1,6},{2,1},{2,5},{2,6},{4,5},{6,3},{6,4}}` | `d_H=3.29`, **`d_s=3.04`**, `inv=1.00`, `c=1.23 (R²=0.86)`, `Δd=-2.0%`, `R_blk=-0.122` |
| **`DS3_Evo #3`** | 3-Edge (`25.34T`) | `{{0,1},{0,2},{0,3}} -> {{0,5},{0,6},{1,2},{1,6},{2,6},{4,5},{5,3},{5,6},{6,3},{6,4}}` | `d_H=3.40`, **`d_s=3.02`**, `inv=1.00`, **`R_blk=+0.011`**, **`c=0.71 (R²=0.94)`**, `Δd=+15.9%` |

---

## 7. Honest Scientific Limitations

1. **Empirical Screening $\neq$ Analytic Continuum Proof:** Finite-size convergence up to `N = 10,000–16,000` vertices is empirical screening, not a formal proof that $d_H, d_s \to 3$ or exact Einstein vacuum equations $R_{\mu\nu} = 0$ hold in the $N \to \infty$ continuum limit. Moreover, finite-radius $d_H$ estimators carry a `-0.27` bias on flat $\mathbb{Z}^3$ at $r \le 7$, and two-defect geodesic shifts ($\Delta d_{\text{grav}}$) can fluctuate or flip sign across graph scales (`N = 1,400` vs. `10,000`).
2. **Null Controls Exclude Generic Graph Tautologies:** As our `Random_ER_Null` control proves (Section 5.1), negative Ollivier–Ricci vs. degree correlation (`-0.739` on ER), leapfrog wave energy conservation (`10⁻¹⁵` on ER), and static 1-hop degree-volume walk trapping (`78%` on ER) are generic graph/integrator properties rather than rule-specific emergent General Relativity.
3. **Labeled vs. Non-Isomorphic Rule Cardinalities:** Reported space sizes (`2.26T`, `25.34T`) count labeled directed RHS edge sets $3 \sum \binom{56}{k}$; quotienting by unlabeled fresh-vertex permutations ($4! = 24$) and LHS automorphisms reduces distinct non-isomorphic rule counts by $24\times$–$144\times$.
4. **Many-to-One Universality & Standard Model Scope:** As shown in Paper 3 (`P2.3`), distinct micro-rules share identical macro effective laws; none of the catalogued rules should be interpreted as a unique Planck-scale model of physical reality or a derivation of Standard Model gauge groups.

---

## 8. Reproducibility

Every number and figure in this paper reproduces locally in `< 15 seconds` total on a consumer Rust + Vulkan workstation ([github.com/Nulllife-Lab/vita-core](https://github.com/Nulllife-Lab/vita-core)):

```powershell
# Compile all 8 native Rust + Vulkan binaries (offline-capable)
cargo build --release --offline --bins --manifest-path src\physics\rust_ruliology\Cargo.toml

# P2.4: Exhaustive 262,144 2D Life-like Vulkan scan (~46 ms)
src\physics\rust_ruliology\target\release\vita_ruliology_wgpu.exe
# P3.1: Evolutionary 3D Life Vulkan hunter (~142 ms)
src\physics\rust_ruliology\target\release\vita_ruliology_3d_evo.exe
# P3.2 + P3.3: 10k hypergraphs + 50x continuum & Ollivier-Ricci (~0.34 s)
src\physics\rust_ruliology\target\release\vita_hypergraph_screener.exe
src\physics\rust_ruliology\target\release\vita_continuum_gravity.exe
# P4.1 + P4.1B + P4.1C + P4.1D: 1M scan, 2.26T evo, 5-law lab, 25.34T d_s->3 evo (~9 s total!)
src\physics\rust_ruliology\target\release\vita_spacetime_1m.exe
src\physics\rust_ruliology\target\release\vita_spacetime_1t_evo.exe
src\physics\rust_ruliology\target\release\vita_known_physics_lab.exe
src\physics\rust_ruliology\target\release\vita_spacetime_ds3_evo.exe

# Regenerate Unified Paper 4 Master Dashboard from Verified JSON Artifacts
.venv\Scripts\python.exe experiments\physics\65_paper4_master_dashboard.py
```

---

## Acknowledgments

The author acknowledges Google AI models for interactive research assistance, Rust/WGSL Vulkan kernel engineering support, and manuscript preparation throughout the VITA research program. All research direction, experimental choices, verification, and scientific responsibility remain solely with the author.

---

## References

1. A. Mordvintsev, E. Randazzo, E. Niklasson, and M. Levin, *"Growing Neural Cellular Automata,"* Distill, 2020.
2. S. Wolfram, *"Twenty Problems in the Theory of Cellular Automata,"* Physica Scripta, 1985; *A New Kind of Science*, Wolfram Media, 2002; *"A Class of Models with the Potential to Represent Fundamental Physics,"* Complex Systems, 2020.
3. M. Gardner, *"Mathematical Games: The Fantastic Combinations of John Conway’s New Solitaire Game 'Life',"* Scientific American, 1970.
4. C. Bays, *"Candidates for the Game of Life in Three Dimensions,"* Complex Systems, 1987.
5. Y. Ollivier, *"Ricci Curvature of Markov Chains on Metric Spaces,"* Journal of Functional Analysis, 2009.
6. J. Ambjørn, J. Jurkiewicz, and R. Loll, *"Spectral Dimension of the Universe,"* Physical Review Letters 95, 171301, 2005.
7. K. G. Wilson, *"Renormalization Group and Critical Phenomena,"* Physical Review B, 1971.
8. Y. LeCun, *"A Path Towards Autonomous Machine Intelligence,"* OpenReview, 2022.
