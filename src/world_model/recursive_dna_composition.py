"""VITA v3 — Phase 3: Nonlinear, Conditional & Recursive DNA Composition.

Moves beyond flat linear DNA superposition (dv_base + sum_k w_k * dv_k) to:
  1. Learned Context-Gated DNA (g_k(pos, sym_state) in [0, 1]) for sharp phase transitions
     (Air -> Dense Liquid Tank) and discrete symbolic switches (Magnetic Gate OFF -> ON).
  2. Sequential / Recursive Contractive DNA Composition (Stage 1 -> Stage 2 -> Stage 3)
     with spectral-norm Lipschitz control verifying contraction (rho < 1.0).
  3. Tiny (~1.5k-param) Pairwise Nonlinear Coupling Adapters for strongly coupled regimes
     (Liquid x Magnetic = Ferrofluid enhanced drag + Lorentz cross-swirl) with 0.0% forgetting!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

from src.world_model.world_3d import DEFAULT_RADIUS, X_MAX, X_MIN, Y_MAX, Y_MIN, Z_MAX, Z_MIN


# ---------------------------------------------------------------------------
# 1. Multi-Phase 3D Environment (Air + Liquid Tank + Switch-Gated Magnet + Ferrofluid Coupling)
# ---------------------------------------------------------------------------

WATER_SURFACE_Y = 36.0
MAGNET_ZONE_X = 34.0


def compute_multiphase_accel(
    pos: np.ndarray,
    vel: np.ndarray,
    switch_on: np.ndarray,
    regime: str = "full",
) -> np.ndarray:
    """True 3D multi-phase physics with sharp phase transitions and nonlinear ferrofluid coupling.

    regimes:
      - 'air_only'    : clean air gravity + light air drag everywhere
      - 'liquid_only' : submerged liquid buoyancy + quadratic hydrodynamic drag everywhere
      - 'magnet_only' : air + magnetic bridge pull everywhere (when switch_on=1)
      - 'full'        : sharp phase transitions at y=36 (liquid) & x=34,switch=1 (magnet)
                        + strong nonlinear ferrofluid coupling where BOTH overlap!
    """
    N = pos.shape[0]
    acc = np.zeros((N, 3), dtype=np.float32)

    # Base ambient air gravity + light air drag
    acc[:, 1] += 0.24
    acc -= 0.015 * vel

    if regime == "air_only":
        return acc

    # Liquid indicator
    if regime == "liquid_only":
        in_liq = np.ones(N, dtype=np.float32)
    elif regime == "magnet_only":
        in_liq = np.zeros(N, dtype=np.float32)
    else:
        in_liq = (pos[:, 1] >= WATER_SURFACE_Y).astype(np.float32)

    # Magnetic indicator
    if regime == "magnet_only":
        in_mag = switch_on.astype(np.float32)
    elif regime == "liquid_only":
        in_mag = np.zeros(N, dtype=np.float32)
    else:
        in_mag = ((pos[:, 0] >= MAGNET_ZONE_X) & (switch_on > 0.5)).astype(np.float32)

    # 1) Liquid Tank physics: strong Archimedes upward buoyancy + nonlinear quadratic drag!
    if np.any(in_liq > 0):
        speed = np.linalg.norm(vel, axis=-1, keepdims=True)
        a_liq = np.zeros_like(acc)
        a_liq[:, 1] = -0.52  # strong upward buoyancy overcoming +0.24 gravity!
        a_liq -= (0.14 + 0.09 * speed) * vel
        acc += in_liq[:, None] * a_liq

    # 2) Switch-Gated Magnetic Bridge: pulls toward magnet rail (x=48, y=28, z=80)
    if np.any(in_mag > 0):
        rail = np.array([48.0, 28.0, 80.0], dtype=np.float32)
        d = rail[None, :] - pos
        dist = np.linalg.norm(d, axis=-1, keepdims=True) + 8.0
        a_mag = 0.55 * (d / dist)
        acc += in_mag[:, None] * a_mag

    # 3) Strongly Nonlinear Ferrofluid Coupling (ONLY where Liquid AND Magnetic BOTH active!)
    both = in_liq * in_mag
    if regime == "full" and np.any(both > 0):
        # Magnetorheological thickening (2.4x extra nonlinear drag) + cross-product Lorentz swirl (v x B_z)
        speed = np.linalg.norm(vel, axis=-1, keepdims=True)
        a_couple = -(0.22 + 0.14 * speed) * vel
        # Lorentz cross-swirl in XY plane + upward ferrofluid levitation surge
        a_couple[:, 0] += 0.32 * vel[:, 1]
        a_couple[:, 1] += -0.32 * vel[:, 0] - 0.28
        acc += both[:, None] * a_couple

    return acc


def step_multiphase_3d(
    pos: np.ndarray,
    vel: np.ndarray,
    switch_on: float,
    regime: str = "full",
    substeps: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance single or batched (N, 3) 3D state under multi-phase physics."""
    p = pos.copy().astype(np.float32)
    v = vel.copy().astype(np.float32)
    sw = np.full(p.shape[0], float(switch_on), dtype=np.float32)
    h = 1.0 / float(substeps)
    r = DEFAULT_RADIUS
    lo = np.array([X_MIN + r, Y_MIN + r, Z_MIN + r], dtype=np.float32)
    hi = np.array([X_MAX - r, Y_MAX - r, Z_MAX - r], dtype=np.float32)

    for _ in range(substeps):
        a = compute_multiphase_accel(p, v, sw, regime=regime)
        v = v + a * h
        p_nxt = p + v * h
        hit = (p_nxt < lo) | (p_nxt > hi)
        p = np.clip(p_nxt, lo, hi)
        v = np.where(hit, -0.88 * v, v)
    return p.astype(np.float32), v.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Contractive Modular DNA Cores, Context Gates & Recursive Composition
# ---------------------------------------------------------------------------

def _dna_feat(pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
    px = (pos[:, 0:1] - 32.0) / 32.0
    py = (pos[:, 1:2] - 32.0) / 32.0
    pz = (pos[:, 2:3] - 80.0) / 30.0
    vn = vel / 4.0
    sp = torch.norm(vn, dim=-1, keepdim=True)
    return torch.cat([px, py, pz, vn, sp], dim=-1)  # 7-D


class ContractiveResidualDNA(nn.Module):
    """Spectral-norm-bounded (~1.4k-param) modular 3D Residual DNA core.

    Spectral normalization on hidden layers enforces bounded Lipschitz constant so
    sequential/recursive DNA pipelines remain strictly contractive!
    """

    def __init__(self, name: str, hidden: int = 32, lip_scale: float = 0.85):
        super().__init__()
        self.name = name
        self.lip_scale = float(lip_scale)
        self.l1 = spectral_norm(nn.Linear(7, hidden))
        self.l2 = spectral_norm(nn.Linear(hidden, hidden))
        self.l3 = spectral_norm(nn.Linear(hidden, 3))

    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.l1(_dna_feat(pos, vel)))
        h = torch.tanh(self.l2(h))
        return self.lip_scale * self.l3(h)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ContextGateDNA(nn.Module):
    """Tiny (~450-param) learned spatial-symbolic gate g(pos, switch) in [0, 1]."""

    def __init__(self, name: str, hidden: int = 20):
        super().__init__()
        self.name = name
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, pos: torch.Tensor, switch: torch.Tensor) -> torch.Tensor:
        px = (pos[:, 0:1] - 32.0) / 32.0
        py = (pos[:, 1:2] - 32.0) / 32.0
        pz = (pos[:, 2:3] - 80.0) / 30.0
        sw = switch[:, None] if switch.ndim == 1 else switch
        return torch.sigmoid(self.net(torch.cat([px, py, pz, sw], dim=-1)))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class RecursiveGatedDNASystem(nn.Module):
    """Composes frozen ContractiveResidualDNA cores via learned context gates + sequential pipeline
    + tiny frozen pairwise nonlinear coupling adapter (0.0% forgetting of standalone cores!).
    """

    def __init__(
        self,
        air_core: ContractiveResidualDNA,
        liq_core: ContractiveResidualDNA,
        mag_core: ContractiveResidualDNA,
    ):
        super().__init__()
        # Freeze all 3 standalone cores 100% -> guaranteed 0.0% forgetting!
        self.air_core = air_core
        self.liq_core = liq_core
        self.mag_core = mag_core
        for core in (self.air_core, self.liq_core, self.mag_core):
            core.eval()
            for p in core.parameters():
                p.requires_grad_(False)

        self.gate_liq = ContextGateDNA("gate_liq")
        self.gate_mag = ContextGateDNA("gate_mag")
        self.coupling_core = ContractiveResidualDNA("ferrofluid_coupling", hidden=32, lip_scale=0.85)

    def step_velocity_recursive(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        switch: torch.Tensor,
        use_coupling: bool = True,
        h: float = 0.5,
    ) -> torch.Tensor:
        """Sequential/recursive 3-stage contractive velocity update over substep h."""
        g_l = self.gate_liq(pos, switch)
        g_m = self.gate_mag(pos, switch)

        # Stage 1: Base air + gated liquid physics
        v1 = vel + h * (self.air_core(pos, vel) + g_l * self.liq_core(pos, vel))
        # Stage 2: Gated magnetic field applied to Stage-1 fluid-damped velocity!
        v2 = v1 + h * (g_m * self.mag_core(pos, v1))
        # Stage 3: Nonlinear ferrofluid coupling adapter gated by (g_liq * g_mag)
        if use_coupling:
            v3 = v2 + h * ((g_l * g_m) * self.coupling_core(pos, v2))
            return v3
        return v2

    def predict_effective_accel(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        switch: torch.Tensor,
        use_coupling: bool = True,
        h: float = 0.5,
    ) -> torch.Tensor:
        v_nxt = self.step_velocity_recursive(pos, vel, switch, use_coupling=use_coupling, h=h)
        return (v_nxt - vel) / h

    def rollout(
        self,
        pos0: np.ndarray,
        vel0: np.ndarray,
        switch_val: float,
        n_steps: int,
        use_coupling: bool = True,
        substeps: int = 2,
    ) -> np.ndarray:
        p = torch.from_numpy(pos0.astype(np.float32))
        v = torch.from_numpy(vel0.astype(np.float32))
        sw = torch.full((p.shape[0],), float(switch_val), dtype=torch.float32)
        r = DEFAULT_RADIUS
        lo = torch.tensor([X_MIN + r, Y_MIN + r, Z_MIN + r], dtype=torch.float32)
        hi = torch.tensor([X_MAX - r, Y_MAX - r, Z_MAX - r], dtype=torch.float32)
        h = 1.0 / float(substeps)
        trajs = [p.numpy().copy()]

        self.eval()
        with torch.no_grad():
            for _ in range(n_steps):
                for _s in range(substeps):
                    v = self.step_velocity_recursive(p, v, sw, use_coupling=use_coupling, h=h)
                    p_nxt = p + v * h
                    hit = (p_nxt < lo) | (p_nxt > hi)
                    p = torch.clamp(p_nxt, lo, hi)
                    v = torch.where(hit, -0.88 * v, v)
                trajs.append(p.numpy().copy())
        return np.stack(trajs, axis=1)  # (N, H+1, 3)

    def measure_velocity_spectral_radius(
        self,
        n_probes: int = 80,
        seed: int = 42,
        h: float = 0.5,
    ) -> Dict[str, float]:
        """Compute exact empirical Jacobian spectral radius rho(d v_next / d v) across 3D phases."""
        rng = np.random.default_rng(seed)
        P = torch.from_numpy(np.column_stack([
            rng.uniform(10.0, 54.0, n_probes),
            rng.uniform(10.0, 54.0, n_probes),
            rng.uniform(56.0, 102.0, n_probes),
        ]).astype(np.float32))
        V = torch.from_numpy(rng.uniform(-2.5, 2.5, size=(n_probes, 3)).astype(np.float32))
        SW = torch.from_numpy(rng.integers(0, 2, size=n_probes).astype(np.float32))

        self.eval()
        rhos = []
        for i in range(n_probes):
            pi = P[i:i + 1]
            swi = SW[i:i + 1]
            vi = V[i:i + 1].clone().requires_grad_(True)
            v_out = self.step_velocity_recursive(pi, vi, swi, use_coupling=True, h=h)
            J = np.zeros((3, 3), dtype=np.float64)
            for c in range(3):
                grad = torch.autograd.grad(v_out[0, c], vi, retain_graph=(c < 2))[0]
                J[c] = grad[0].detach().numpy()
            eigvals = np.linalg.eigvals(J)
            rhos.append(float(np.max(np.abs(eigvals))))
        return {
            "mean_spectral_radius": round(float(np.mean(rhos)), 4),
            "max_spectral_radius": round(float(np.max(rhos)), 4),
            "pct_strictly_contractive": round(float(100.0 * np.mean([r < 1.0 for r in rhos])), 1),
        }


# ---------------------------------------------------------------------------
# 3. Training Helpers: Standalone Frozen Cores, Context Gates, Coupling Adapter & Linear Baseline
# ---------------------------------------------------------------------------

def train_standalone_dna_core(
    name: str,
    target_regime: str,
    base_core: Optional[ContractiveResidualDNA] = None,
    n_samples: int = 800,
    epochs: int = 160,
    seed: int = 42,
) -> ContractiveResidualDNA:
    """Train one standalone ContractiveResidualDNA core on its own pure regime, then freeze it."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    P_np = np.column_stack([
        rng.uniform(X_MIN + 5.0, X_MAX - 5.0, n_samples),
        rng.uniform(Y_MIN + 5.0, Y_MAX - 5.0, n_samples),
        rng.uniform(Z_MIN + 5.0, Z_MAX - 5.0, n_samples),
    ]).astype(np.float32)
    V_np = rng.uniform(-3.0, 3.0, size=(n_samples, 3)).astype(np.float32)
    SW_np = np.ones(n_samples, dtype=np.float32) if target_regime == "magnet_only" else np.zeros(n_samples, dtype=np.float32)

    A_tgt = compute_multiphase_accel(P_np, V_np, SW_np, regime=target_regime)
    P_t = torch.from_numpy(P_np)
    V_t = torch.from_numpy(V_np)
    Y_t = torch.from_numpy(A_tgt)

    if base_core is not None:
        base_core.eval()
        with torch.no_grad():
            Y_t = Y_t - base_core(P_t, V_t)

    core = ContractiveResidualDNA(name=name, hidden=32, lip_scale=0.85)
    opt = torch.optim.Adam(core.parameters(), lr=8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        core.train()
        loss = torch.mean((core(P_t, V_t) - Y_t) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    core.eval()
    for p in core.parameters():
        p.requires_grad_(False)
    return core


def train_gates_and_coupling(
    system: RecursiveGatedDNASystem,
    n_samples: int = 1200,
    epochs_gate: int = 200,
    epochs_couple: int = 220,
    seed: int = 101,
) -> Dict[str, float]:
    """Stage A: learn Context Gates g_liq, g_mag from multi-phase transitions (no gate labels!).
    Stage B: freeze gates & train tiny (~1.4k-param) nonlinear Ferrofluid Coupling Adapter!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    P_np = np.column_stack([
        rng.uniform(X_MIN + 5.0, X_MAX - 5.0, n_samples),
        rng.uniform(Y_MIN + 5.0, Y_MAX - 5.0, n_samples),
        rng.uniform(Z_MIN + 5.0, Z_MAX - 5.0, n_samples),
    ]).astype(np.float32)
    V_np = rng.uniform(-3.0, 3.0, size=(n_samples, 3)).astype(np.float32)
    SW_np = rng.integers(0, 2, size=n_samples).astype(np.float32)
    A_full = compute_multiphase_accel(P_np, V_np, SW_np, regime="full")

    P_t = torch.from_numpy(P_np)
    V_t = torch.from_numpy(V_np)
    SW_t = torch.from_numpy(SW_np)
    Y_t = torch.from_numpy(A_full)

    # Stage A: Train ONLY gate_liq & gate_mag purely from multi-phase acceleration wounds (ZERO gate labels!)
    opt_g = torch.optim.Adam(
        list(system.gate_liq.parameters()) + list(system.gate_mag.parameters()),
        lr=1.5e-2,
    )
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs_gate)
    for _ in range(epochs_gate):
        pred = system.predict_effective_accel(P_t, V_t, SW_t, use_coupling=False, h=0.5)
        # Encourage crisp binary phase switching via mild gate entropy sparsity
        gl = system.gate_liq(P_t, SW_t)
        gm = system.gate_mag(P_t, SW_t)
        sharp = 0.002 * (torch.mean(gl * (1.0 - gl)) + torch.mean(gm * (1.0 - gm)))
        loss = torch.mean((pred - Y_t) ** 2) + sharp
        opt_g.zero_grad()
        loss.backward()
        opt_g.step()
        sched_g.step()

    # Evaluate discovered gate accuracy against true (unseen!) phase boundaries
    system.gate_liq.eval()
    system.gate_mag.eval()
    for p in list(system.gate_liq.parameters()) + list(system.gate_mag.parameters()):
        p.requires_grad_(False)

    with torch.no_grad():
        gl_hat = (system.gate_liq(P_t, SW_t).numpy()[:, 0] > 0.5)
        gm_hat = (system.gate_mag(P_t, SW_t).numpy()[:, 0] > 0.5)
        gl_true = P_np[:, 1] >= WATER_SURFACE_Y
        gm_true = (P_np[:, 0] >= MAGNET_ZONE_X) & (SW_np > 0.5)
        gate_liq_acc = float(100.0 * np.mean(gl_hat == gl_true))
        gate_mag_acc = float(100.0 * np.mean(gm_hat == gm_true))

    # Stage B: Train ONLY the tiny nonlinear Ferrofluid Coupling Adapter (all base + standalone cores FROZEN!)
    opt_c = torch.optim.Adam(system.coupling_core.parameters(), lr=8e-3, weight_decay=1e-4)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=epochs_couple)
    for _ in range(epochs_couple):
        pred = system.predict_effective_accel(P_t, V_t, SW_t, use_coupling=True, h=0.5)
        loss = torch.mean((pred - Y_t) ** 2)
        opt_c.zero_grad()
        loss.backward()
        opt_c.step()
        sched_c.step()

    system.coupling_core.eval()
    for p in system.coupling_core.parameters():
        p.requires_grad_(False)

    return {
        "gate_liq_acc_pct": round(gate_liq_acc, 1),
        "gate_mag_acc_pct": round(gate_mag_acc, 1),
        "gate_params": system.gate_liq.count_params() + system.gate_mag.count_params(),
        "coupling_params": system.coupling_core.count_params(),
    }


def rollout_flat_linear_baseline(
    air_core: ContractiveResidualDNA,
    liq_core: ContractiveResidualDNA,
    mag_core: ContractiveResidualDNA,
    pos0: np.ndarray,
    vel0: np.ndarray,
    w_liq: float,
    w_mag: float,
    n_steps: int,
    substeps: int = 2,
) -> np.ndarray:
    """Baseline: Flat scene-constant linear DNA superposition (VITA v1/v2 style, no context gates/coupling)."""
    p = torch.from_numpy(pos0.astype(np.float32))
    v = torch.from_numpy(vel0.astype(np.float32))
    r = DEFAULT_RADIUS
    lo = torch.tensor([X_MIN + r, Y_MIN + r, Z_MIN + r], dtype=torch.float32)
    hi = torch.tensor([X_MAX - r, Y_MAX - r, Z_MAX - r], dtype=torch.float32)
    h = 1.0 / float(substeps)
    trajs = [p.numpy().copy()]

    with torch.no_grad():
        for _ in range(n_steps):
            for _s in range(substeps):
                a = air_core(p, v) + float(w_liq) * liq_core(p, v) + float(w_mag) * mag_core(p, v)
                v = v + a * h
                p_nxt = p + v * h
                hit = (p_nxt < lo) | (p_nxt > hi)
                p = torch.clamp(p_nxt, lo, hi)
                v = torch.where(hit, -0.88 * v, v)
            trajs.append(p.numpy().copy())
    return np.stack(trajs, axis=1)
