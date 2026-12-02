"""Wolfram Problem W2: Computationally Bounded Observer Theory Engine.

Empirically formalizes Stephen Wolfram's Observer Theory using VITA's bounded
world-model primitives — testing how a computationally bounded observer's
coarse-graining scale `B` and latent capacity `d` determine which macroscopic
physical laws, conservation laws, persistent particles, and thermodynamic
arrows of time emerge from identical microscopic cellular rules.

Core Scientific Pillars:
  1. Multi-Scale Observer Budget Sweep (Scale B x Latent Dim d):
     Sweeps coarse-graining block size B in {1, 2, 4, 8, 16, 32} and latent
     bottleneck capacity d in {1, 2, 4, 8, 16} across five canonical discrete
     universes:
       - Rule 184 (Ballistic Particle Gas -> Exact Hydrodynamic Conservation)
       - Rule 54  (Class 4 Gliders -> Ether-Quotiented Emergent Particle Physics)
       - Rule 110 (Class 4 Universal -> Localized Solitons & Complex Interactions)
       - Rule 30  (Class 3 Chaos -> Pure Statistical Thermodynamic Equilibrium)
       - Rule 232 (Majority Voting -> Frozen Local Domain Memory)

  2. Unsupervised Conservation-Law Discovery (Slow-Feature / Nullspace JEPA):
     For any observer's coarse-grained representation Z_t, solves the generalized
     eigenvalue problem:
         Cov(Z_{t+H} - Z_t) v = lambda * Cov(Z_t) v
     Eigenmodes with lambda -> 0 (persistence = 1 - lambda/2 -> 1.0) are
     automatically discovered macroscopic conservation laws (ZERO physics labels!).

  3. Observer-Invariant vs. Observer-Dependent Law Classification:
     Measures cross-observer canonical agreement across 6 distinct bounded
     observers viewing the EXACT same microscopic trajectory, quantitatively
     separating universal invariants (agreed by all observers, e.g. Rule 184 mass)
     from scale-dependent effective theories (glider particles, local memory).

  4. Vacuum-Equivalenced Particle Emergence & Coarse-Grained Second Law:
     - Quotients out periodic background ether (Rule 54 & Rule 110) via bounded
       observer equivalence classes to isolate persistent moving particles and
       measure particle track persistence vs. observer scale.
     - Tracks coarse-grained block Shannon entropy S_B(t) from a low-entropy
       localized initial state, demonstrating the emergent Second Law of
       Thermodynamics on Rule 30 vs. bounded/conserved entropy on Rule 184/232.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.foundations.wolfram_reducibility_scanner import simulate_eca


# ---------------------------------------------------------------------------
# 1. Spatial Coarse-Graining & Bounded Latent JEPA Observer
# ---------------------------------------------------------------------------
def coarse_grain_blocks(grid: np.ndarray, block_size: int) -> np.ndarray:
    """Coarse-grain a (T, W) binary spacetime into (T, W // B) block densities in [0, 1]."""
    T, W = grid.shape
    n_blocks = W // block_size
    trimmed = grid[:, : n_blocks * block_size].astype(np.float32)
    return trimmed.reshape(T, n_blocks, block_size).mean(axis=-1)


@dataclass
class ObserverEvalResult:
    rule: int
    block_size: int
    latent_dim: int
    horizon: int
    macro_r2: float             # Held-out macroscopic predictability R^2 at horizon H
    macro_wound: float          # Held-out mean absolute prediction error
    top_persistence: float      # 1 - lambda_min / 2 in [0, 1] (~1.0 = exact conservation law!)
    n_conserved_modes: int      # Number of slow modes with persistence >= 0.95
    mass_law_corr: float        # |corr| of top discovered slow mode with true global density
    block_std: float            # Macroscopic fluctuation std (CLT scaling ~ 1/sqrt(B) for chaos)


def _fit_pca_basis(X: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit top-d orthonormal PCA basis on X (N, M) cleanly."""
    mu = X.mean(axis=0, keepdims=True)
    Xc = (X - mu).astype(np.float64)
    M = Xc.shape[1]
    k = min(d, M, Xc.shape[0] - 1)
    if k <= 0:
        return mu.astype(np.float32), np.zeros((M, 1), dtype=np.float32)
    cov = (Xc.T @ Xc) / max(1, len(Xc))
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][:k]
    return mu.astype(np.float32), eigvecs[:, idx].astype(np.float32)


def discover_slow_invariants(
    Z_t: np.ndarray,
    Z_next: np.ndarray,
    true_mass: np.ndarray,
    reg: float = 1e-4,
) -> tuple[float, int, float, np.ndarray]:
    """Unsupervised conservation-law discovery via uncentered generalized slow-feature eigenproblem.

    Solves: E[(Z_next - Z_t)(Z_next - Z_t)^T] v = lambda * Cov(Z_t) v.
    Using the UNCENTERED second moment of increments rejects constant linear drift
    q(t) = q_0 + c*t (which would falsely have Cov(dZ) = 0).
    For stationary signals, E[(q_{t+H} - q_t)^2] / Var(q_t) = 2 * (1 - rho_H) in [0, 4],
    so persistence = clip(1 - lambda / 2, 0, 1) equals max(0, rho_H).
    """
    Zt = (Z_t - Z_t.mean(axis=0, keepdims=True)).astype(np.float64)
    dZ = (Z_next - Z_t).astype(np.float64)
    d = Zt.shape[1]
    n = max(1, len(Zt))

    C0 = (Zt.T @ Zt) / n
    Md = (dZ.T @ dZ) / n
    # Filter to non-degenerate subspace of C0 so constant zero directions don't fake invariants
    ev0, V0 = np.linalg.eigh(C0)
    keep = ev0 > max(1e-6, float(ev0.max()) * 1e-4)
    if not np.any(keep):
        return 0.0, 0, 0.0, np.zeros(d, dtype=np.float32)

    W_whiten = V0[:, keep] / np.sqrt(ev0[keep] + reg)[None, :]
    M = W_whiten.T @ Md @ W_whiten
    M = 0.5 * (M + M.T)
    lambdas, U = np.linalg.eigh(M)
    order = np.argsort(lambdas)
    lambdas = np.maximum(lambdas[order], 0.0)
    U = U[:, order]

    persistences = np.clip(1.0 - 0.5 * lambdas, 0.0, 1.0)
    top_pers = float(persistences[0])
    n_conserved = int(np.sum(persistences >= 0.95))

    v_best = (W_whiten @ U[:, 0]).astype(np.float32)
    q_best = Zt @ v_best.astype(np.float64)
    if np.std(q_best) > 1e-8 and np.std(true_mass) > 1e-8:
        mass_corr = float(abs(np.corrcoef(q_best, true_mass)[0, 1]))
    else:
        mass_corr = 0.0
    return top_pers, n_conserved, mass_corr, v_best


def evaluate_bounded_observer(
    rule: int,
    block_size: int,
    latent_dim: int,
    width: int = 128,
    steps: int = 140,
    horizon: int = 4,
    n_train_trajs: int = 12,
    n_test_trajs: int = 6,
    seed: int = 42,
) -> ObserverEvalResult:
    """Evaluate a bounded observer with spatial scale `block_size` and bottleneck `latent_dim`.

    Uses a multi-trajectory ensemble with varied initial densities (0.20..0.80) so
    macroscopic conservation laws (like particle number / density) actually vary
    across episodes and can be discovered and verified strictly out-of-sample!
    """
    rng = np.random.default_rng(seed)

    def gen_trajs(n_tr: int, base_seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        blocks_list, mass_list = [], []
        for i in range(n_tr):
            r_i = np.random.default_rng(base_seed + i * 37)
            p0 = float(r_i.uniform(0.22, 0.78))
            g = np.zeros((steps, width), dtype=np.uint8)
            g[0] = (r_i.random(width) < p0).astype(np.uint8)
            for t in range(steps - 1):
                left = np.roll(g[t], 1)
                right = np.roll(g[t], -1)
                g[t + 1] = ((rule >> ((left << 2) | (g[t] << 1) | right)) & 1).astype(np.uint8)
            blk = coarse_grain_blocks(g, block_size)
            blocks_list.append(blk)
            mass_list.append(g.mean(axis=1).astype(np.float32))
        return blocks_list, mass_list

    tr_blks, _ = gen_trajs(n_train_trajs, seed + 100)
    te_blks, te_mass = gen_trajs(n_test_trajs, seed + 5000)

    t_sl = np.arange(35, steps - horizon)
    # Build local-context coarse macro observations: for spatial translation invariance,
    # also test global macro-state transitions of the coarse field.
    X_tr = np.concatenate([b[t_sl] for b in tr_blks], axis=0)            # (N_tr, M)
    Y_tr = np.concatenate([b[t_sl + horizon] for b in tr_blks], axis=0)  # (N_tr, M)
    X_te = np.concatenate([b[t_sl] for b in te_blks], axis=0)            # (N_te, M)
    Y_te = np.concatenate([b[t_sl + horizon] for b in te_blks], axis=0)  # (N_te, M)
    M_te = np.concatenate([m[t_sl] for m in te_mass], axis=0)

    # 1. Bounded Observer Encoding: compress M-dim coarse field -> d-dim latent bottleneck
    mu, basis = _fit_pca_basis(X_tr, latent_dim)
    Z_tr = (X_tr - mu) @ basis            # (N_tr, d)
    Z_tr_next = (Y_tr - mu) @ basis       # (N_tr, d)
    Z_te = (X_te - mu) @ basis
    Z_te_next = (Y_te - mu) @ basis

    # 2. Contractive Latent JEPA Dynamics Predictor: Z_hat(t+H) = Z(t) @ W_dyn + b
    d_eff = Z_tr.shape[1]
    Phi_tr = np.concatenate([Z_tr, np.ones((len(Z_tr), 1), dtype=np.float32)], axis=1).astype(np.float64)
    A = Phi_tr.T @ Phi_tr
    A.flat[:: d_eff + 2] += 1e-2
    W_dyn = np.linalg.solve(A, Phi_tr.T @ Z_tr_next.astype(np.float64)).astype(np.float32)

    Phi_te = np.concatenate([Z_te, np.ones((len(Z_te), 1), dtype=np.float32)], axis=1)
    Z_hat_next = Phi_te @ W_dyn
    # Decode predicted latent back to observer's coarse space to measure true macro R^2
    Y_hat_te = np.clip(Z_hat_next @ basis.T + mu, 0.0, 1.0)

    ss_res = float(np.sum((Y_te - Y_hat_te) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    macro_r2 = 1.0 - ss_res / max(1e-9, ss_tot) if ss_tot > 1e-8 else 1.0
    macro_r2 = float(np.clip(macro_r2, -0.5, 1.0))
    macro_wound = float(np.mean(np.abs(Y_te - Y_hat_te)))

    # 3. Unsupervised Conservation-Law Discovery in the observer's latent space!
    top_pers, n_cons, mass_corr, _ = discover_slow_invariants(Z_te, Z_te_next, M_te)
    block_std = float(np.mean(np.std(X_te, axis=1)))

    return ObserverEvalResult(
        rule=rule,
        block_size=block_size,
        latent_dim=latent_dim,
        horizon=horizon,
        macro_r2=round(macro_r2, 4),
        macro_wound=round(macro_wound, 4),
        top_persistence=round(top_pers, 4),
        n_conserved_modes=int(n_cons),
        mass_law_corr=round(mass_corr, 4),
        block_std=round(block_std, 4),
    )


# ---------------------------------------------------------------------------
# 2. Multi-Observer Invariance Matrix (Observer-Invariant vs Observer-Dependent)
# ---------------------------------------------------------------------------
def run_multi_observer_invariance_test(
    rule: int,
    observer_specs: list[tuple[str, int, int]],
    width: int = 128,
    steps: int = 130,
    horizon: int = 4,
    n_trajs: int = 16,
    seed: int = 101,
) -> dict:
    """Measure cross-observer agreement on the EXACT same microscopic universe.

    All observers view the exact same set of microscopic trajectories, each through
    its own (block_size, latent_dim) lens, and extract their top discovered slow
    invariant q_k(t). High pairwise |corr(q_a, q_b)| across ALL observers proves
    an OBSERVER-INVARIANT physical law; localized agreement only among meso-scale
    observers proves an OBSERVER-DEPENDENT effective theory.
    """
    trajs = []
    masses = []
    for i in range(n_trajs):
        r_i = np.random.default_rng(seed + i * 53)
        p0 = float(r_i.uniform(0.20, 0.80))
        g = np.zeros((steps, width), dtype=np.uint8)
        g[0] = (r_i.random(width) < p0).astype(np.uint8)
        for t in range(steps - 1):
            left = np.roll(g[t], 1)
            right = np.roll(g[t], -1)
            g[t + 1] = ((rule >> ((left << 2) | (g[t] << 1) | right)) & 1).astype(np.uint8)
        trajs.append(g)
        masses.append(g.mean(axis=1).astype(np.float32))

    t_sl = np.arange(35, steps - horizon)
    M_all = np.concatenate([m[t_sl] for m in masses], axis=0)

    discovered_qs: list[np.ndarray] = []
    pers_list: list[float] = []
    mass_corrs: list[float] = []

    for _, B, d in observer_specs:
        X = np.concatenate([coarse_grain_blocks(g, B)[t_sl] for g in trajs], axis=0)
        Xn = np.concatenate([coarse_grain_blocks(g, B)[t_sl + horizon] for g in trajs], axis=0)
        mu, basis = _fit_pca_basis(X, d)
        Z = (X - mu) @ basis
        Zn = (Xn - mu) @ basis
        pers, _, mcorr, v_best = discover_slow_invariants(Z, Zn, M_all)
        q = (Z - Z.mean(axis=0, keepdims=True)) @ v_best
        discovered_qs.append(q.astype(np.float64))
        pers_list.append(pers)
        mass_corrs.append(mcorr)

    K = len(observer_specs)
    agree_mat = np.zeros((K, K), dtype=np.float32)
    for i in range(K):
        for j in range(K):
            si, sj = np.std(discovered_qs[i]), np.std(discovered_qs[j])
            if si > 1e-8 and sj > 1e-8:
                agree_mat[i, j] = float(abs(np.corrcoef(discovered_qs[i], discovered_qs[j])[0, 1]))
            else:
                agree_mat[i, j] = 0.0

    # Mean off-diagonal pairwise agreement weighted by persistence
    off_diag = [agree_mat[i, j] for i in range(K) for j in range(K) if i != j]
    mean_agreement = float(np.mean(off_diag))
    mean_persistence = float(np.mean(pers_list))

    return {
        "rule": rule,
        "observer_names": [s[0] for s in observer_specs],
        "persistences": [round(p, 4) for p in pers_list],
        "mass_corrs": [round(c, 4) for c in mass_corrs],
        "agreement_matrix": np.round(agree_mat, 4).tolist(),
        "mean_cross_observer_agreement": round(mean_agreement, 4),
        "mean_persistence": round(mean_persistence, 4),
        "invariance_index": round(mean_agreement * mean_persistence, 4),
    }


# ---------------------------------------------------------------------------
# 3. Vacuum-Equivalencing Particle Emergence (Rule 54 & Rule 110)
# ---------------------------------------------------------------------------
def extract_ether_quotient_particles(
    rule: int,
    width: int = 127,
    steps: int = 150,
    ether_window_sizes: tuple[int, ...] = (1, 2, 3, 4, 6, 8),
    seed: int = 42,
) -> dict:
    """Test how an observer's equivalence-class window size reveals persistent particles.

    For each local pattern equivalence window `L`:
      1. The bounded observer tallies the frequency of every length-L binary
         micro-tile in the spacetime and declares the top-k repeating background
         tiles to be its "vacuum equivalence class" (the ether!).
      2. Anything NOT in the vacuum equivalence class is perceived as a localized
         "particle / excitation" (defect over the ether).
      3. Measures:
         - `vacuum_fraction`: how much of space-time collapses into empty vacuum.
         - `particle_persistence`: fraction of perceived excitation sites at t that
           propagate smoothly to a neighboring excitation site (|dx| <= 2) at t+1
           (high = coherent persistent particles; low = disconnected flickering noise!).
         - `particle_snr`: contrast between clean particle tracks and background clutter.
    """
    grid = simulate_eca(rule, width=width, steps=steps, init="random", seed=seed)
    sub = grid[45:]  # (T, W) steady post-transient spacetime
    T, W = sub.shape

    sweep = []
    best_L = 1
    best_score = -1.0
    best_particle_map = np.zeros_like(sub, dtype=np.float32)

    for L in ether_window_sizes:
        # Encode every length-L horizontal tile into an integer id in [0, 2^L)
        tiles = np.zeros((T, W), dtype=np.int32)
        for offset in range(L):
            tiles = (tiles << 1) | np.roll(sub, -offset, axis=1)

        counts = np.bincount(tiles.ravel(), minlength=1 << L)
        order = np.argsort(counts)[::-1]
        # Top-K most frequent periodic ether tiles (at most 2*L phase-shifted ether states,
        # capped at <= 25% of all possible tiles so trivial L=1/2 cannot swallow everything!)
        max_vac_tiles = max(1, min(2 * L, max(1, (1 << L) // 4))) if L >= 3 else 1
        vac_ids = set(int(x) for x in order[:max_vac_tiles])

        # Mark cells belonging to the vacuum equivalence class
        is_vac = np.isin(tiles, list(vac_ids))
        particle_map = (~is_vac).astype(np.float32)
        vac_frac = float(np.mean(is_vac))
        part_frac = float(np.mean(particle_map))

        # Measure track persistence: fraction of particle cells at t that have a
        # particle continuation within light-cone |dx| <= 1 at t+1 AND t-1
        if part_frac > 0.005:
            p_cur = particle_map[1:-1] > 0.5
            p_next = (
                (particle_map[2:] > 0.5)
                | (np.roll(particle_map[2:], 1, axis=1) > 0.5)
                | (np.roll(particle_map[2:], -1, axis=1) > 0.5)
            )
            p_prev = (
                (particle_map[:-2] > 0.5)
                | (np.roll(particle_map[:-2], 1, axis=1) > 0.5)
                | (np.roll(particle_map[:-2], -1, axis=1) > 0.5)
            )
            track_pers = float(np.mean((p_next & p_prev)[p_cur])) if np.any(p_cur) else 0.0
        else:
            track_pers = 0.0

        # Compare track persistence against a spatially shuffled random-chance baseline
        # of the exact same particle density p: P(hit within |dx|<=1 at t+1 AND t-1) = (1 - (1-p)^3)^2
        chance_pers = float((1.0 - (1.0 - part_frac) ** 3) ** 2)
        excess_pers = float(max(0.0, (track_pers - chance_pers) / max(1e-6, 1.0 - chance_pers)))
        # Coherence score: clean vacuum subtraction x genuine above-chance particle worldlines
        coherence = float(excess_pers * vac_frac * (1.0 if part_frac > 0.02 else 0.0))

        sweep.append(
            {
                "window_L": int(L),
                "n_vacuum_tiles": int(max_vac_tiles),
                "vacuum_fraction": round(vac_frac, 4),
                "particle_density": round(part_frac, 4),
                "track_persistence": round(track_pers, 4),
                "excess_persistence": round(excess_pers, 4),
                "particle_coherence": round(coherence, 4),
            }
        )
        if coherence > best_score:
            best_score = coherence
            best_L = L
            best_particle_map = particle_map

    return {
        "rule": rule,
        "sweep": sweep,
        "optimal_window_L": int(best_L),
        "best_coherence": round(best_score, 4),
        "raw_spacetime": sub,
        "best_particle_map": best_particle_map,
    }


# ---------------------------------------------------------------------------
# 4. Emergent Second Law of Thermodynamics (Coarse-Grained Observer Entropy S_B(t))
# ---------------------------------------------------------------------------
def measure_coarse_entropy_evolution(
    rules: tuple[int, ...] = (30, 110, 54, 184, 232),
    width: int = 192,
    steps: int = 120,
    block_size: int = 4,
    seed: int = 7,
) -> dict:
    """Track coarse-grained block Shannon entropy S_B(t) from a low-entropy initial state.

    Starts every universe from the EXACT same low-entropy macrostate (a localized
    central band of dense activity surrounded by empty vacuum) and measures the
    bounded observer's coarse-grained block-pattern entropy S_B(t) in bits:
      - Rule 30 (Class 3): Monotonic rapid entropy growth toward maximum thermal
        equilibrium (Second Law of Thermodynamics!).
      - Rule 110 / Rule 54 (Class 4): Structured intermediate entropy growth as
        localized gliders radiate into the vacuum.
      - Rule 184 / Rule 232 (Class 2): Strictly bounded low entropy!
    """
    rng = np.random.default_rng(seed)
    init_row = np.zeros(width, dtype=np.uint8)
    # Low-entropy localized core (middle 24 cells seeded with structured/random bits)
    mid = width // 2
    init_row[mid - 12 : mid + 12] = rng.integers(0, 2, size=24, dtype=np.uint8)
    init_row[mid] = 1

    traces: dict[int, list[float]] = {}
    summary_stats: dict[str, dict] = {}
    n_blocks = width // block_size
    max_bits = float(block_size)  # max Shannon entropy of a B-bit block

    for rule in rules:
        g = np.zeros((steps, width), dtype=np.uint8)
        g[0] = init_row.copy()
        for t in range(steps - 1):
            left = np.roll(g[t], 1)
            right = np.roll(g[t], -1)
            g[t + 1] = ((rule >> ((left << 2) | (g[t] << 1) | right)) & 1).astype(np.uint8)

        # Compute coarse-grained B-bit block Shannon entropy at each timestep (in bits)
        ent_t: list[float] = []
        for t in range(steps):
            blks = g[t, : n_blocks * block_size].reshape(n_blocks, block_size)
            vals = np.zeros(n_blocks, dtype=np.int32)
            for b in range(block_size):
                vals = (vals << 1) | blks[:, b]
            counts = np.bincount(vals, minlength=1 << block_size).astype(np.float64)
            probs = counts[counts > 0] / float(n_blocks)
            H_bits = float(-np.sum(probs * np.log2(probs)))
            ent_t.append(H_bits)

        traces[rule] = ent_t
        summary_stats[f"rule_{rule}"] = {
            "initial_entropy_bits": round(ent_t[0], 3),
            "final_entropy_bits": round(ent_t[-1], 3),
            "delta_entropy_bits": round(ent_t[-1] - ent_t[0], 3),
            "max_possible_bits": max_bits,
            "thermalization_ratio": round(ent_t[-1] / max_bits, 4),
        }

    return {"block_size": block_size, "traces": traces, "summary": summary_stats}
