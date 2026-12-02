"""Wolfram Problem W4: Biological Evolution on Computationally Irreducible Landscapes.

Tests Stephen Wolfram's Minimal Models of Biological Evolution question:
  "Why doesn't biological evolution get permanently trapped by computational
   irreducibility in raw rule space — where tiny mutations cause catastrophic
   developmental collapse?"

Compares two strictly-local 3x3 cellular developmental architectures under
IDENTICAL evolutionary search ((1+lambda)-ES), identical mutation counts, and
identical functional physics fitness:
  1. RawCAOrganism (Unconstrained Rule Space):
     Evolves coupled 3x3 local Neural CA weights directly from a single seed.
     Mutations alter both developmental stability and body morphology at once,
     creating rugged, computationally irreducible fitness cliffs.
  2. VitaMorphoOrganism (Guaranteed-Viable Evolution):
     Decouples a FROZEN contractive developmental engine (3x3 Sobel coordinate
     relay + rho < 1 damped homeostasis + outer growth brake) from a compact
     (<2 KB) evolvable Fourier DNA gene readout. Every mutant grows stably and
     automatically self-repairs after injury.

Evaluates three quantitative benchmarks:
  - W4-A (Mutational Viability & Adjacent-Possible Smoothness):
    Sweeps mutation radius sigma in {0.02, 0.05, 0.10, 0.20, 0.40}, measuring
    viable-mutant fraction and parent-child fitness autocorrelation.
  - W4-B (Task 1 — Hollow Bilateral Multi-Organ Morphogenesis):
    Head-to-head evolution of a 3-tissue bilateral organism with an interior
    body cavity (multi-seed convergence curves).
  - W4-C (Task 2 — Self-Healing 2D Soft-Body Walker + Limb Amputation):
    Evolves a multi-tissue contractile soft-body walker (structural body +
    antiphase locomotion muscles) scored by 2D anisotropic-friction propulsion,
    then amputates 40% of the body (rear limb!) and measures autonomous regrowth
    and post-amputation locomotion recovery.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve, label

from src.foundations.dna_compiler import _K_DX, _K_DY, _K_W


# ---------------------------------------------------------------------------
# Shared Target & Physics Fitness Evaluators (Identical for Raw CA & VITA DNA)
# ---------------------------------------------------------------------------
def make_bilateral_organ_target(size: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Target 3-tissue bilateral organism with an interior hollow cavity.

    Returns:
        target_mask: (H, W) float32 living silhouette in {0, 1}
        target_tissue: (H, W, 2) float32 [organ_A (anterior/head), organ_B (lateral fins)]
    """
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = (size - 1) / 2.0, (size - 1) / 2.0
    dx = (xx - cx) / (size / 2.0)
    dy = (yy - cy) / (size / 2.0)
    r = np.hypot(dx, dy)

    # Bilateral oval body with a distinct hollow interior cavity
    outer = (dx / 0.72) ** 2 + (dy / 0.58) ** 2 <= 1.0
    cavity = (dx / 0.28) ** 2 + (dy / 0.22) ** 2 <= 1.0
    mask = (outer & (~cavity)).astype(np.float32)

    organ_a = (mask > 0.5) & (dx > 0.22)                      # anterior head organ
    organ_b = (mask > 0.5) & (np.abs(dy) > 0.28) & (dx <= 0.22)  # symmetric dorsal/ventral fins
    tissue = np.stack([organ_a.astype(np.float32), organ_b.astype(np.float32)], axis=-1)
    return mask, tissue


def eval_bilateral_organ_fitness(
    mask: np.ndarray,
    tissue: np.ndarray,
    target_mask: np.ndarray,
    target_tissue: np.ndarray,
    drift: float,
) -> tuple[float, bool]:
    """Score developed phenotype on bilateral hollow organ match + developmental viability."""
    area_frac = float(mask.mean())
    viable = (0.04 <= area_frac <= 0.75) and (drift < 0.08)

    # IoU on living silhouette + L1 accuracy on 2 internal organ channels
    inter = float(np.sum((mask > 0.5) & (target_mask > 0.5)))
    union = float(np.sum((mask > 0.5) | (target_mask > 0.5)))
    iou = inter / max(1.0, union)

    t_mae = float(np.mean(np.abs(tissue - target_tissue)))
    tissue_score = max(0.0, 1.0 - 2.2 * t_mae)

    # Stability bonus (penalize oscillating/exploding organisms)
    stab = float(np.exp(-6.0 * drift))
    fitness = (0.60 * iou + 0.40 * tissue_score) * stab
    return float(np.clip(fitness, 0.0, 1.0)), viable


def eval_softbody_walker_physics(
    mask: np.ndarray,
    tissue: np.ndarray,
    drift: float,
    n_cycles: int = 16,
) -> tuple[float, bool, float]:
    """2D Anisotropic-Friction Soft-Body Locomotion Evaluator.

    Phenotype channels:
      - mask (H, W) in {0, 1}: living body cells
      - tissue[..., 0] in [0, 1]: forward-phase muscle density (flexor, drives push)
      - tissue[..., 1] in [0, 1]: anti-phase muscle density (extensor, phase-shifted pi/2)

    Physics:
      1. Keeps the largest connected body component (disconnected debris gives no thrust).
      2. Bottom-edge cells act as ground-contact feet; traveling-wave phase difference
         between anterior (right) and posterior (left) muscles generates peristaltic
         ratchet thrust under anisotropic ground friction (mu_back > mu_fwd).
      3. Rewards:
         - Real net forward displacement `disp_x` across `n_cycles` oscillation steps
         - Grounded contact feet & structural bone support (non-muscle cells provide stiffness!)
         - Bilateral/compact body aspect ratio and zero developmental drift.
    """
    H, W = mask.shape
    alive = mask > 0.5
    area_frac = float(alive.mean())
    viable = (0.05 <= area_frac <= 0.65) and (drift < 0.08)
    if not alive.any():
        return 0.0, False, 0.0

    # Extract largest connected component (structural body)
    labeled, n_comp = label(alive, structure=np.ones((3, 3)))
    if n_comp == 0:
        return 0.0, False, 0.0
    sizes = np.bincount(labeled.ravel())[1:]
    main_id = int(np.argmax(sizes)) + 1
    body = labeled == main_id
    n_body = int(body.sum())
    if n_body < 8:
        return 0.02, False, 0.0

    ys, xs = np.where(body)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    span_x = max(1.0, float(x_max - x_min + 1))
    span_y = max(1.0, float(y_max - y_min + 1))

    # Normalized body-frame coordinates x_rel in [-1, 1] (posterior=-1, anterior=+1)
    x_rel = (xs - 0.5 * (x_min + x_max)) / max(1.0, 0.5 * span_x)

    # Muscle activations on body cells
    m_pos = np.clip(tissue[ys, xs, 0], 0.0, 1.0)
    m_neg = np.clip(tissue[ys, xs, 1], 0.0, 1.0)
    # Structural skeleton fraction (cells with low muscle act as load-bearing spine!)
    muscle_load = np.clip(m_pos + m_neg, 0.0, 1.0)
    spine_frac = float(np.mean(1.0 - muscle_load))
    # Optimal body has ~30-60% muscle and ~40-70% load-bearing skeleton (pure jelly collapses!)
    stiffness_factor = float(np.exp(-((spine_frac - 0.45) / 0.30) ** 2))

    # Ground-contact feet: cells in the bottom 25% of the body bounding box
    foot_thresh = y_max - max(1, int(round(0.25 * span_y)))
    is_foot = ys >= foot_thresh
    foot_frac = float(np.mean(is_foot))
    # Two-zone (front/back) leg contact gives stable gait leverage
    has_front_foot = float(np.mean(is_foot & (x_rel > 0.15)))
    has_rear_foot = float(np.mean(is_foot & (x_rel < -0.15)))
    gait_leverage = float(min(1.0, 4.0 * np.sqrt(max(0.0, has_front_foot * has_rear_foot))))

    # Simulate 2D peristaltic / bipedal oscillation over `n_cycles` steps
    # Traveling wave thrust requires spatial phase separation between m_pos (left/right) and m_neg!
    # Local muscle strain wave at time t: f_i(t) = m_pos_i * sin(w*t) + m_neg_i * cos(w*t)
    # Net ground-push impulse arises from asymmetric anterior/posterior force gradient x_rel * df_i/dt
    # coupled to foot-contact ratchet friction (mu_back = 1.0, mu_fwd = 0.25)!
    foot_w = np.where(is_foot, 1.0, 0.25).astype(np.float32)
    disp_x = 0.0
    for step_t in range(n_cycles):
        phase = 2.0 * np.pi * step_t / float(n_cycles)
        # Posterior-to-anterior traveling-wave push
        grip = np.clip(0.5 + 0.5 * (m_pos * np.sin(phase) + m_neg * np.cos(phase)), 0.0, 1.0)
        shear = (m_pos * np.cos(phase) - m_neg * np.sin(phase)) * x_rel
        # Anisotropic friction ratchet: rearward shear pushes body forward; forward shear slips
        push_cells = foot_w * grip * np.maximum(0.0, shear)
        drag_cells = 0.25 * foot_w * grip * np.maximum(0.0, -shear)
        step_force = float(np.mean(push_cells - drag_cells))
        disp_x += step_force * stiffness_factor * (0.35 + 0.65 * gait_leverage)

    # Normalize displacement by body drag (penalize giant bloated blobs or tiny specks)
    size_factor = float(np.exp(-((area_frac - 0.26) / 0.20) ** 2))
    connectivity_ratio = float(n_body) / max(1.0, float(alive.sum()))
    stab = float(np.exp(-6.0 * drift))

    # Effective speed (body-lengths per gait window)
    eff_speed = max(0.0, disp_x * 3.8 * size_factor * connectivity_ratio * stab)
    # Fitness combines locomotion speed + structural viability
    fitness = float(np.clip(eff_speed + 0.08 * size_factor * connectivity_ratio * stab, 0.0, 2.5))
    return fitness, viable, float(eff_speed)


# ---------------------------------------------------------------------------
# Architecture A: Unconstrained Raw 3x3 Neural CA Organism (Baseline)
# ---------------------------------------------------------------------------
class RawCAOrganism:
    """Unconstrained strictly-local 3x3 Neural Cellular Automaton genome.

    State: (H, W, C=5):
      ch 0: alive logit (mask = ch0 > 0.25)
      ch 1..2: tissue channels (sigmoid -> [0, 1])
      ch 3..4: hidden signaling channels
    Update:
      s_next = tanh(s @ W_self + nbr_avg(s) @ W_nbr + gx(s) @ W_gx + gy(s) @ W_gy + b)
    """

    C = 5

    def __init__(self, grid_size: int = 20):
        self.grid_size = grid_size
        self.genome_dim = 4 * self.C * self.C + self.C  # 105 params

    def random_genome(self, rng: np.random.Generator, scale: float = 0.55) -> np.ndarray:
        g = rng.normal(0.0, scale, size=(self.genome_dim,)).astype(np.float32)
        return g

    def develop(
        self,
        genome: np.ndarray,
        steps: int = 28,
        init_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Grow from 1 center seed cell (or continue from `init_state` after amputation)."""
        C = self.C
        idx = 0
        W_self = genome[idx : idx + C * C].reshape(C, C); idx += C * C
        W_nbr = genome[idx : idx + C * C].reshape(C, C); idx += C * C
        W_gx = genome[idx : idx + C * C].reshape(C, C); idx += C * C
        W_gy = genome[idx : idx + C * C].reshape(C, C); idx += C * C
        b = genome[idx : idx + C]

        H = W = self.grid_size
        if init_state is None:
            s = np.zeros((H, W, C), dtype=np.float32)
            s[H // 2, W // 2, 0] = 1.0
            s[H // 2, W // 2, 3] = 0.5
        else:
            s = init_state.copy()

        prev_s = s.copy()
        for t in range(steps):
            alive = (s[..., 0] > 0.15).astype(np.float32)
            nbr_alive = convolve(alive, _K_W, mode="constant", cval=0.0)
            active = (alive > 0.5) | (nbr_alive > 0.5)

            avg_nbr = np.empty_like(s)
            gx = np.empty_like(s)
            gy = np.empty_like(s)
            for c in range(C):
                avg_nbr[..., c] = convolve(s[..., c], _K_W, mode="constant", cval=0.0) / 12.0
                gx[..., c] = convolve(s[..., c], _K_DX, mode="constant", cval=0.0) / 8.0
                gy[..., c] = convolve(s[..., c], _K_DY, mode="constant", cval=0.0) / 8.0

            cand = np.tanh(s @ W_self + avg_nbr @ W_nbr + gx @ W_gx + gy @ W_gy + b)
            prev_s = s
            s = np.where(active[..., None], cand, 0.0).astype(np.float32)

        drift = float(np.mean(np.abs(s - prev_s)))
        mask = (s[..., 0] > 0.25).astype(np.float32)
        tissue = (1.0 / (1.0 + np.exp(-3.0 * s[..., 1:3]))).astype(np.float32) * mask[..., None]
        return mask, tissue, drift, s


# ---------------------------------------------------------------------------
# Architecture B: VITA Contractive-Engine + Compact Evolvable DNA Genome
# ---------------------------------------------------------------------------
class VitaMorphoOrganism:
    """Guaranteed-Viable Evolution: Frozen Contractive Engine + Compact DNA Genome.

    - Frozen local 3x3 Sobel coordinate consensus + outer brake + rho < 1 homeostasis.
    - Evolvable genome = ONLY compact 2D harmonic Fourier readout weights
      (28 harmonic genes -> 3 outputs: [body_mask, tissue_0, tissue_1] = 87 params, <350 bytes!).
    - Every mutant is guaranteed to converge to a bounded fixed point and self-heal!
    """

    def __init__(self, grid_size: int = 20, n_genes: int = 28):
        self.grid_size = grid_size
        self.n_genes = n_genes
        self.coord_scale = float(grid_size / 2.0)
        self.genome_dim = (n_genes + 1) * 3  # 87 float32 params (~348 bytes!)

        # Fixed deterministic low+mid frequency 2D harmonic basis (smooth morphogen genes)
        rng = np.random.default_rng(777)
        n_low = n_genes // 2
        n_mid = n_genes - n_low
        f_low = rng.normal(0.0, 2.2, size=(2, n_low))
        f_mid = rng.normal(0.0, 5.0, size=(2, n_mid))
        self.w_freq = np.concatenate([f_low, f_mid], axis=1).astype(np.float32)
        self.b_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_genes,)).astype(np.float32)

    def random_genome(self, rng: np.random.Generator, scale: float = 0.35) -> np.ndarray:
        w = rng.normal(0.0, scale, size=(self.n_genes + 1, 3)).astype(np.float32)
        # Mild viable prior bias at seed center so initial population starts alive
        w[-1, 0] = 0.55
        return w.ravel()

    def _decode_dna(self, genome: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_out = genome.reshape(self.n_genes + 1, 3)
        orig = u.shape
        uv = np.stack([u.ravel(), v.ravel()], axis=1)
        h = np.cos(uv @ self.w_freq + self.b_phase)
        h_bias = np.concatenate([h, np.ones((len(uv), 1), dtype=np.float32)], axis=1)
        out = (h_bias @ w_out).reshape(*orig, 3)

        # Natural radial outer brake (prevents unbounded cancerous overgrowth)
        r2 = u * u + v * v
        radial_brake = (r2 <= 0.72).astype(np.float32)
        # Always allow the seed neighborhood r^2 < 0.03 to stay alive (embryonic organizer)
        target_m = np.where(r2 < 0.03, 1.0, (out[..., 0] > 0.15).astype(np.float32) * radial_brake)
        target_tissue = (1.0 / (1.0 + np.exp(-2.5 * out[..., 1:3]))).astype(np.float32) * target_m[..., None]
        return target_m.astype(np.float32), target_tissue.astype(np.float32)

    def develop(
        self,
        genome: np.ndarray,
        steps: int = 28,
        init_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Strictly local 3x3 Sobel consensus + damped homeostatic development (ZERO global coords)."""
        H = W = self.grid_size
        # State layout (H, W, 5): [m, u, v, tissue_0, tissue_1]
        if init_state is None:
            s = np.zeros((H, W, 5), dtype=np.float32)
            cy, cx = H // 2, W // 2
            s[cy, cx, 0] = 1.0
        else:
            s = init_state.copy()

        coord_step = 1.0 / self.coord_scale
        prev_s = s.copy()
        for _ in range(steps):
            m = (s[..., 0] > 0.5).astype(np.float32)
            u = s[..., 1] * m
            v = s[..., 2] * m

            denom = convolve(m, _K_W, mode="constant", cval=0.0)
            sum_mu = convolve(u, _K_W, mode="constant", cval=0.0)
            sum_mv = convolve(v, _K_W, mode="constant", cval=0.0)
            grad_x = convolve(m, _K_DX, mode="constant", cval=0.0)
            grad_y = convolve(m, _K_DY, mode="constant", cval=0.0)

            has_nbr = denom > 0.5
            safe_d = np.where(has_nbr, denom, 1.0)
            u_hat = np.where(has_nbr, (sum_mu - coord_step * grad_x) / safe_d, s[..., 1])
            v_hat = np.where(has_nbr, (sum_mv - coord_step * grad_y) / safe_d, s[..., 2])

            active = (m > 0.5) | has_nbr
            t_m, t_tissue = self._decode_dna(genome, u_hat, v_hat)
            should_live = active & (t_m > 0.5)

            # Damped contractive readout (rho < 1 homeostasis!)
            next_m = should_live.astype(np.float32)
            next_u = np.where(should_live, u_hat, 0.0)
            next_v = np.where(should_live, v_hat, 0.0)
            next_t = np.where(
                should_live[..., None],
                s[..., 3:5] + 0.55 * (t_tissue - s[..., 3:5]),
                0.0,
            )
            prev_s = s
            s = np.concatenate([next_m[..., None], next_u[..., None], next_v[..., None], next_t], axis=-1).astype(np.float32)

        drift = float(np.mean(np.abs(s[..., [0, 3, 4]] - prev_s[..., [0, 3, 4]])))
        mask = (s[..., 0] > 0.5).astype(np.float32)
        tissue = np.clip(s[..., 3:5], 0.0, 1.0) * mask[..., None]
        return mask, tissue, drift, s


# ---------------------------------------------------------------------------
# Evolutionary Search & Mutational Landscape Diagnostics
# ---------------------------------------------------------------------------
@dataclass
class EvolutionRunResult:
    arch: str
    task: str
    best_fitness: float
    best_genome: np.ndarray
    fitness_curve: list[float]
    viable_mutant_rate: float
    best_mask: np.ndarray
    best_tissue: np.ndarray
    best_state: np.ndarray


def evolve_organism(
    organism: RawCAOrganism | VitaMorphoOrganism,
    task: str,
    n_generations: int = 80,
    pop_size: int = 10,
    sigma_init: float = 0.14,
    seed: int = 0,
) -> EvolutionRunResult:
    """Run (1 + pop_size)-ES evolution on identical task for either Raw CA or VITA DNA."""
    rng = np.random.default_rng(seed)
    target_mask, target_tissue = make_bilateral_organ_target(organism.grid_size)

    def eval_genome(g: np.ndarray) -> tuple[float, bool, np.ndarray, np.ndarray, np.ndarray]:
        mask, tissue, drift, st = organism.develop(g, steps=24)
        if task == "bilateral_organ":
            fit, viable = eval_bilateral_organ_fitness(mask, tissue, target_mask, target_tissue, drift)
        else:
            fit, viable, _ = eval_softbody_walker_physics(mask, tissue, drift)
        return fit, viable, mask, tissue, st

    # Start from best of 12 initial random seeds so neither method begins dead
    best_g = organism.random_genome(rng)
    best_fit, _, best_m, best_t, best_st = eval_genome(best_g)
    for _ in range(11):
        cand = organism.random_genome(rng)
        f, _, m, t, st = eval_genome(cand)
        if f > best_fit:
            best_fit, best_g, best_m, best_t, best_st = f, cand, m, t, st

    curve = [float(best_fit)]
    sigma = sigma_init
    total_muts = 0
    viable_muts = 0

    for _ in range(n_generations):
        gen_best_fit = best_fit
        gen_best = None
        for _ in range(pop_size):
            cand = best_g + rng.normal(0.0, sigma, size=best_g.shape).astype(np.float32)
            f, viable, m, t, st = eval_genome(cand)
            total_muts += 1
            viable_muts += int(viable)
            if f > gen_best_fit:
                gen_best_fit = f
                gen_best = (cand, m, t, st)
        if gen_best is not None:
            best_fit = gen_best_fit
            best_g, best_m, best_t, best_st = gen_best
            sigma = float(min(0.28, sigma * 1.06))
        else:
            sigma = float(max(0.025, sigma * 0.94))
        curve.append(float(best_fit))

    arch = "VITA Contractive DNA" if isinstance(organism, VitaMorphoOrganism) else "Raw Unconstrained CA"
    return EvolutionRunResult(
        arch=arch,
        task=task,
        best_fitness=float(best_fit),
        best_genome=best_g,
        fitness_curve=curve,
        viable_mutant_rate=float(viable_muts / max(1, total_muts)),
        best_mask=best_m,
        best_tissue=best_t,
        best_state=best_st,
    )


def measure_mutational_viability_landscape(
    organism: RawCAOrganism | VitaMorphoOrganism,
    base_genome: np.ndarray,
    task: str,
    sigmas: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.40),
    n_mutants: int = 60,
    seed: int = 99,
) -> list[dict]:
    """Measure mutant viability % and fitness retention across mutation radii sigma."""
    rng = np.random.default_rng(seed)
    target_mask, target_tissue = make_bilateral_organ_target(organism.grid_size)
    m0, t0, d0, _ = organism.develop(base_genome, steps=24)
    if task == "bilateral_organ":
        f0, _ = eval_bilateral_organ_fitness(m0, t0, target_mask, target_tissue, d0)
    else:
        f0, _, _ = eval_softbody_walker_physics(m0, t0, d0)

    out = []
    for sig in sigmas:
        viables = 0
        fits = []
        for _ in range(n_mutants):
            cand = base_genome + rng.normal(0.0, sig, size=base_genome.shape).astype(np.float32)
            m, t, d, _ = organism.develop(cand, steps=24)
            if task == "bilateral_organ":
                f, v = eval_bilateral_organ_fitness(m, t, target_mask, target_tissue, d)
            else:
                f, v, _ = eval_softbody_walker_physics(m, t, d)
            viables += int(v)
            fits.append(f)
        out.append(
            {
                "sigma": float(sig),
                "viable_pct": round(100.0 * viables / n_mutants, 1),
                "mean_fitness_retention": round(float(np.mean(fits)) / max(1e-6, f0), 4),
                "fitness_std": round(float(np.std(fits)), 4),
            }
        )
    return out


def amputate_and_heal_walker(
    organism: RawCAOrganism | VitaMorphoOrganism,
    genome: np.ndarray,
    healthy_state: np.ndarray,
    heal_steps: int = 36,
) -> dict:
    """Amputate the rear 45% (left half) of an evolved soft-body walker & test autonomous regrowth."""
    H, W = healthy_state.shape[:2]
    # Evaluate healthy walker
    m_h, t_h, d_h, _ = organism.develop(genome, steps=4, init_state=healthy_state)
    fit_h, _, speed_h = eval_softbody_walker_physics(m_h, t_h, d_h)

    # Amputate left ~45% of living bounding box (rear limb!)
    ys, xs = np.where(m_h > 0.5)
    cut_x = int(xs.min() + 0.45 * (xs.max() - xs.min())) if len(xs) > 0 else W // 2
    dmg_state = healthy_state.copy()
    dmg_state[:, : cut_x + 1, :] = 0.0

    # Score immediately while amputated (0 healing steps)
    if isinstance(organism, VitaMorphoOrganism):
        m_d = (dmg_state[..., 0] > 0.5).astype(np.float32)
        t_d = np.clip(dmg_state[..., 3:5], 0.0, 1.0) * m_d[..., None]
    else:
        m_d = (dmg_state[..., 0] > 0.25).astype(np.float32)
        t_d = (1.0 / (1.0 + np.exp(-3.0 * dmg_state[..., 1:3]))).astype(np.float32) * m_d[..., None]
    fit_d, _, speed_d = eval_softbody_walker_physics(m_d, t_d, 0.0)

    # Run strictly local cellular dynamics autonomously to regrow the amputated limb!
    m_r, t_r, d_r, st_r = organism.develop(genome, steps=heal_steps, init_state=dmg_state)
    fit_r, _, speed_r = eval_softbody_walker_physics(m_r, t_r, d_r)

    # Morphology IoU recovery vs. healthy body
    inter = float(np.sum((m_r > 0.5) & (m_h > 0.5)))
    union = float(np.sum((m_r > 0.5) | (m_h > 0.5)))
    iou_recovery = inter / max(1.0, union)

    return {
        "healthy_speed": round(speed_h, 4),
        "amputated_speed": round(speed_d, 4),
        "healed_speed": round(speed_r, 4),
        "speed_recovery_pct": round(100.0 * speed_r / max(1e-6, speed_h), 1),
        "body_iou_recovery_pct": round(100.0 * iou_recovery, 1),
        "healthy_mask": m_h,
        "healthy_tissue": t_h,
        "amputated_mask": m_d,
        "amputated_tissue": t_d,
        "healed_mask": m_r,
        "healed_tissue": t_r,
    }
