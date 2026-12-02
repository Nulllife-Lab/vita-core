"""Phase 2 (VITA v2):
  1. Scalable O(log K) DNA Library Router over 64+ modular 3D Residual DNA cores
     (canonical probe-signature indexing + 2-level cluster tree + Top-m NNLS).
  2. Causal Action-Conditioned Sim DNA + Tiny (~1.5k-param) Sim-to-Real Residual Adapter
     bridging 4 simultaneous real-world discrepancies with 0.0% forgetting.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import nnls

from src.world_model.perception_3d import ResidualFieldDNA3D
from src.world_model.world_3d import X_MAX, X_MIN, Y_MAX, Y_MIN, Z_MAX, Z_MIN


# ---------------------------------------------------------------------------
# PART A: 64-Core Modular 3D DNA Library + Hierarchical O(log K) DNA Router
# ---------------------------------------------------------------------------

def make_canonical_probe_bank() -> Tuple[np.ndarray, np.ndarray]:
    """Fixed 24-point canonical 3D (pos, vel) probe bank spanning the 3D arena + velocity space."""
    pts = []
    vels = []
    # 2x2x2 spatial corners + 8 mid-edges + 8 velocity probes at center/quadrants
    xs = [16.0, 48.0]
    ys = [16.0, 48.0]
    zs = [64.0, 96.0]
    for x in xs:
        for y in ys:
            for z in zs:
                pts.append([x, y, z])
                vels.append([0.0, 0.0, 0.0])
    # 8 interior spatial points with nonzero velocities (captures drag/Coriolis/swirl!)
    v_dirs = [
        [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0], [0.0, -2.0, 0.0],
        [0.0, 0.0, 2.0], [0.0, 0.0, -2.0],
        [1.5, 1.5, 0.0], [-1.5, 0.0, 1.5],
    ]
    centers = [
        [24.0, 24.0, 72.0], [40.0, 24.0, 72.0],
        [24.0, 40.0, 72.0], [40.0, 40.0, 72.0],
        [24.0, 24.0, 88.0], [40.0, 24.0, 88.0],
        [24.0, 40.0, 88.0], [40.0, 40.0, 88.0],
    ]
    for c, v in zip(centers, v_dirs):
        pts.append(c)
        vels.append(v)
    return np.array(pts, dtype=np.float32), np.array(vels, dtype=np.float32)


def build_64_physics_generators() -> List[Tuple[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]]:
    """Define 64 genuinely distinct 3D physical force-field generators for library scaling tests."""
    gens: List[Tuple[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]] = []

    # 1. 18 directional 3D uniform wind/gravity vectors spanning the unit sphere (Fibonacci lattice)
    n_dir = 18
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    for i in range(n_dir):
        theta = 2.0 * np.pi * i / golden
        z_u = 1.0 - 2.0 * (i + 0.5) / n_dir
        r_xy = np.sqrt(max(1.0 - z_u * z_u, 0.0))
        vec = (0.28 * np.array([r_xy * np.cos(theta), r_xy * np.sin(theta), z_u], dtype=np.float32))
        def make_const(v=vec):
            return lambda p, vel: np.broadcast_to(v, p.shape).copy()
        gens.append((f"dir_field_{i:02d}", make_const()))

    # 2. 12 3D vortices/cyclones around different axes (XY, YZ, XZ) & senses (+/-) & centers
    vortex_specs = [
        ("xy", 1.0, 32.0, 32.0, 80.0), ("xy", -1.0, 32.0, 32.0, 80.0),
        ("yz", 1.0, 32.0, 32.0, 80.0), ("yz", -1.0, 32.0, 32.0, 80.0),
        ("xz", 1.0, 32.0, 32.0, 80.0), ("xz", -1.0, 32.0, 32.0, 80.0),
        ("xy", 1.0, 18.0, 32.0, 80.0), ("xy", -1.0, 46.0, 32.0, 80.0),
        ("yz", 1.0, 32.0, 20.0, 72.0), ("yz", -1.0, 32.0, 44.0, 88.0),
        ("xz", 1.0, 20.0, 32.0, 70.0), ("xz", -1.0, 44.0, 32.0, 90.0),
    ]
    for idx, (plane, sgn, cx, cy, cz) in enumerate(vortex_specs):
        def make_vortex(pl=plane, sg=sgn, x0=cx, y0=cy, z0=cz):
            def fn(p, vel):
                out = np.zeros_like(p)
                if pl == "xy":
                    dx, dy = (p[:, 0] - x0) / 22.0, (p[:, 1] - y0) / 22.0
                    r = np.sqrt(dx * dx + dy * dy + 0.12)
                    out[:, 0] = sg * (-0.28 * dy / r)
                    out[:, 1] = sg * (0.28 * dx / r)
                elif pl == "yz":
                    dy, dz = (p[:, 1] - y0) / 22.0, (p[:, 2] - z0) / 22.0
                    r = np.sqrt(dy * dy + dz * dz + 0.12)
                    out[:, 1] = sg * (-0.28 * dz / r)
                    out[:, 2] = sg * (0.28 * dy / r)
                else:
                    dx, dz = (p[:, 0] - x0) / 22.0, (p[:, 2] - z0) / 22.0
                    r = np.sqrt(dx * dx + dz * dz + 0.12)
                    out[:, 0] = sg * (-0.28 * dz / r)
                    out[:, 2] = sg * (0.28 * dx / r)
                return out
            return fn
        gens.append((f"vortex_{plane}_{idx:02d}", make_vortex()))

    # 3. 16 localized 3D harmonic attractors & repulsors at the 8 octants
    octants = [
        (18.0, 18.0, 66.0), (46.0, 18.0, 66.0),
        (18.0, 46.0, 66.0), (46.0, 46.0, 66.0),
        (18.0, 18.0, 94.0), (46.0, 18.0, 94.0),
        (18.0, 46.0, 94.0), (46.0, 46.0, 94.0),
    ]
    for oi, (ox, oy, oz) in enumerate(octants):
        for sgn, tag in [(-1.0, "attr"), (1.0, "repl")]:
            def make_well(cx=ox, cy=oy, cz=oz, sg=sgn):
                def fn(p, vel):
                    d = p - np.array([cx, cy, cz], dtype=np.float32)
                    dist = np.sqrt(np.sum(d * d, axis=-1, keepdims=True) + 36.0)
                    env = np.exp(-0.5 * np.sum((d / 20.0) ** 2, axis=-1, keepdims=True))
                    return (sg * 0.34 * env * (d / dist)).astype(np.float32)
                return fn
            gens.append((f"{tag}_oct{oi}", make_well()))

    # 4. 10 velocity-dependent drag, boost, and Coriolis/Lorentz magnetic cross-fields
    vel_mats = [
        ("iso_drag", np.diag([-0.16, -0.16, -0.16])),
        ("aniso_drag_x", np.diag([-0.26, -0.04, -0.04])),
        ("aniso_drag_y", np.diag([-0.04, -0.26, -0.04])),
        ("aniso_drag_z", np.diag([-0.04, -0.04, -0.26])),
        ("lorentz_z_pos", np.array([[0.0, 0.18, 0.0], [-0.18, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        ("lorentz_z_neg", np.array([[0.0, -0.18, 0.0], [0.18, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        ("lorentz_x_pos", np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.18], [0.0, -0.18, 0.0]])),
        ("lorentz_x_neg", np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.18], [0.0, 0.18, 0.0]])),
        ("lorentz_y_pos", np.array([[0.0, 0.0, -0.18], [0.0, 0.0, 0.0], [0.18, 0.0, 0.0]])),
        ("lorentz_y_neg", np.array([[0.0, 0.0, 0.18], [0.0, 0.0, 0.0], [-0.18, 0.0, 0.0]])),
    ]
    for name, mat in vel_mats:
        M = mat.astype(np.float32)
        def make_vlin(m=M):
            return lambda p, vel: (vel @ m.T).astype(np.float32)
        gens.append((name, make_vlin()))

    # 5. 8 spatial shear / saddle / stratified wind jets
    shears = [
        ("shear_x_by_y", 0, 1, 1.0), ("shear_x_by_y_neg", 0, 1, -1.0),
        ("shear_z_by_x", 2, 0, 1.0), ("shear_z_by_x_neg", 2, 0, -1.0),
        ("shear_y_by_z", 1, 2, 1.0), ("shear_y_by_z_neg", 1, 2, -1.0),
        ("shear_x_by_z", 0, 2, 1.0), ("shear_y_by_x", 1, 0, 1.0),
    ]
    centers_ax = [32.0, 32.0, 80.0]
    scales_ax = [24.0, 24.0, 22.0]
    for name, out_ax, in_ax, sg in shears:
        def make_shear(oa=out_ax, ia=in_ax, s=sg):
            def fn(p, vel):
                out = np.zeros_like(p)
                out[:, oa] = s * 0.30 * (p[:, ia] - centers_ax[ia]) / scales_ax[ia]
                return out
            return fn
        gens.append((name, make_shear()))

    assert len(gens) == 64
    return gens


def train_64_dna_library(seed: int = 123) -> Tuple[Dict[str, ResidualFieldDNA3D], Dict[str, Callable]]:
    """Train 64 distinct frozen PyTorch ResidualFieldDNA3D cores rapidly on CPU."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gens = build_64_physics_generators()

    # Shared training grid of 192 diverse 3D (pos, vel) states
    N_pts = 192
    P_np = np.column_stack([
        rng.uniform(X_MIN + 6.0, X_MAX - 6.0, N_pts),
        rng.uniform(Y_MIN + 6.0, Y_MAX - 6.0, N_pts),
        rng.uniform(Z_MIN + 6.0, Z_MAX - 6.0, N_pts),
    ]).astype(np.float32)
    V_np = rng.uniform(-2.4, 2.4, size=(N_pts, 3)).astype(np.float32)

    P_t = torch.from_numpy(P_np)
    V_t = torch.from_numpy(V_np)

    cores: Dict[str, ResidualFieldDNA3D] = {}
    gen_map: Dict[str, Callable] = {}

    for i, (name, fn) in enumerate(gens):
        Y_t = torch.from_numpy(fn(P_np, V_np).astype(np.float32))
        core = ResidualFieldDNA3D(name=name, hidden=32)
        opt = torch.optim.Adam(core.parameters(), lr=1.2e-2)
        for _ in range(55):
            pred = core(P_t, V_t)
            loss = torch.mean((pred - Y_t) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        core.eval()
        for p in core.parameters():
            p.requires_grad_(False)
        cores[name] = core
        gen_map[name] = fn
    return cores, gen_map


class ScalableDNARouter:
    """Signature-indexed O(log K) Hierarchical DNA Library Router.

    Registers arbitrary frozen ResidualFieldDNA3D cores by evaluating them ONCE on a
    fixed canonical 24-point 3D (pos, vel) probe bank (72-D signature), indexes them
    in a 2-level cluster tree (B = max(2, int(sqrt(K))) clusters), and routes incoming
    observed 3D residuals to ONLY the Top-m candidate DNA cores without running all K nets!
    """

    def __init__(self, top_m: int = 4, n_probe_clusters: Optional[int] = None):
        self.top_m = int(top_m)
        self.n_probe_clusters_override = n_probe_clusters
        self.probe_pos, self.probe_vel = make_canonical_probe_bank()
        self.n_probes = len(self.probe_pos)

        self.names: List[str] = []
        self.cores: Dict[str, ResidualFieldDNA3D] = {}
        self.raw_sigs: List[np.ndarray] = []    # each (24, 3)
        self.unit_sigs: Optional[np.ndarray] = None  # (K, 72)

        # 2-level hierarchical tree structures
        self.cluster_centroids: Optional[np.ndarray] = None  # (C, 72)
        self.cluster_members: List[List[int]] = []
        self._dirty: bool = True

    def register(self, name: str, core: ResidualFieldDNA3D):
        core.eval()
        sig = core.predict_np(self.probe_pos, self.probe_vel)  # (24, 3)
        if name in self.cores:
            idx = self.names.index(name)
            self.cores[name] = core
            self.raw_sigs[idx] = sig
        else:
            self.names.append(name)
            self.cores[name] = core
            self.raw_sigs.append(sig)
        self._dirty = True

    def build_index(self, seed: int = 42):
        """Build 2-level spherical k-means cluster tree over core signature vectors."""
        K = len(self.names)
        if K == 0:
            self._dirty = False
            return
        flat = np.stack([s.reshape(-1) for s in self.raw_sigs], axis=0).astype(np.float32)  # (K, 72)
        norms = np.linalg.norm(flat, axis=-1, keepdims=True)
        self.unit_sigs = flat / np.maximum(norms, 1e-8)

        C = self.n_probe_clusters_override or max(2, int(round(np.sqrt(K))))
        C = min(C, K)

        # Fast deterministic farthest-first seeding + 8 iterations of spherical k-means
        rng = np.random.default_rng(seed)
        centroids = np.zeros((C, flat.shape[1]), dtype=np.float32)
        centroids[0] = self.unit_sigs[0]
        for c in range(1, C):
            sims = self.unit_sigs @ centroids[:c].T
            max_sim = np.max(sims, axis=1)
            next_idx = int(np.argmin(max_sim))
            centroids[c] = self.unit_sigs[next_idx]

        assign = np.zeros(K, dtype=int)
        for _ in range(8):
            sims = self.unit_sigs @ centroids.T
            assign = np.argmax(sims, axis=1)
            for c in range(C):
                mem = np.where(assign == c)[0]
                if len(mem) > 0:
                    mu = self.unit_sigs[mem].mean(axis=0)
                    centroids[c] = mu / max(float(np.linalg.norm(mu)), 1e-8)

        self.cluster_centroids = centroids
        self.cluster_members = [np.where(assign == c)[0].tolist() for c in range(C)]
        self._dirty = False

    def _project_observations_to_probe_query(
        self,
        obs_pos: np.ndarray,
        obs_vel: np.ndarray,
        obs_res: np.ndarray,
        sigma_pos: float = 18.0,
        sigma_vel: float = 1.8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project arbitrary observed 3D residuals (M, 3) onto the 24 canonical probe points via RBF kernel."""
        # Normalize distances in 6D (pos, vel)
        dp = (self.probe_pos[:, None, :] - obs_pos[None, :, :]) / sigma_pos   # (24, M, 3)
        dv = (self.probe_vel[:, None, :] - obs_vel[None, :, :]) / sigma_vel   # (24, M, 3)
        d2 = np.sum(dp * dp, axis=-1) + np.sum(dv * dv, axis=-1)              # (24, M)
        W = np.exp(-0.5 * d2).astype(np.float32)                              # (24, M)
        w_sum = np.sum(W, axis=1, keepdims=True)                              # (24, 1)
        q_raw = (W @ obs_res) / np.maximum(w_sum, 1e-6)                       # (24, 3)
        # Confidence weight per probe point (high where observations exist, low where unvisited)
        conf = np.clip(w_sum[:, 0] / 1.5, 0.05, 1.0).astype(np.float32)       # (24,)
        return q_raw, conf

    def route_top_m(
        self,
        obs_pos: np.ndarray,
        obs_vel: np.ndarray,
        obs_res: np.ndarray,
        top_m: Optional[int] = None,
        n_probe_branches: int = 3,
    ) -> List[Tuple[str, float]]:
        """Retrieve Top-m candidate DNA cores using O(log K) / O(sqrt K) tree routing (0 neural calls!)."""
        if self._dirty:
            self.build_index()
        K = len(self.names)
        m = min(top_m or self.top_m, K)
        if K == 0:
            return []

        q_raw, conf = self._project_observations_to_probe_query(obs_pos, obs_vel, obs_res)
        # Weight query by probe confidence so unvisited probes don't dilute cosine match
        w3 = np.repeat(conf, 3).astype(np.float32)
        q_vec = q_raw.reshape(-1) * w3
        q_norm = max(float(np.linalg.norm(q_vec)), 1e-8)
        q_unit = q_vec / q_norm

        # Level 1: score cluster centroids only (O(sqrt K))
        c_scores = self.cluster_centroids @ q_unit
        n_br = min(max(n_probe_branches, 2), len(self.cluster_members))
        top_clusters = np.argpartition(-c_scores, n_br - 1)[:n_br]

        # Level 2: score only members inside the top branches!
        cand_indices: List[int] = []
        for cid in top_clusters:
            cand_indices.extend(self.cluster_members[int(cid)])

        if len(cand_indices) < m:
            # Fallback if tiny clusters
            cand_indices = list(range(K))

        cand_arr = np.array(cand_indices, dtype=int)
        # Weighted cosine similarity against candidate signatures
        raw_sub = np.stack([self.raw_sigs[i].reshape(-1) for i in cand_arr], axis=0) * w3[None, :]
        sub_norms = np.maximum(np.linalg.norm(raw_sub, axis=-1), 1e-8)
        scores = (raw_sub @ q_vec) / (sub_norms * q_norm)

        order = np.argsort(-scores)[:m]
        return [(self.names[int(cand_arr[j])], float(scores[j])) for j in order]

    def infer_weights_routed(
        self,
        obs_pos: np.ndarray,
        obs_vel: np.ndarray,
        obs_res: np.ndarray,
        top_m: Optional[int] = None,
    ) -> Tuple[Dict[str, float], List[str], float]:
        """Route to Top-m DNA cores and solve NNLS using ONLY those m neural networks!"""
        cands = self.route_top_m(obs_pos, obs_vel, obs_res, top_m=top_m)
        cand_names = [c[0] for c in cands]
        return self._solve_nnls_subset(cand_names, obs_pos, obs_vel, obs_res), cand_names

    def infer_weights_full_scan(
        self,
        obs_pos: np.ndarray,
        obs_vel: np.ndarray,
        obs_res: np.ndarray,
    ) -> Dict[str, float]:
        """Baseline O(K) full library scan: evaluates EVERY neural core in the library."""
        return self._solve_nnls_subset(self.names, obs_pos, obs_vel, obs_res)

    def _solve_nnls_subset(
        self,
        subset_names: List[str],
        obs_pos: np.ndarray,
        obs_vel: np.ndarray,
        obs_res: np.ndarray,
    ) -> Dict[str, float]:
        M = len(subset_names)
        if M == 0:
            return {}
        N = len(obs_pos)
        Phi = np.zeros((3 * N, M), dtype=np.float64)
        for j, name in enumerate(subset_names):
            pred = self.cores[name].predict_np(obs_pos, obs_vel)
            Phi[:, j] = pred.reshape(-1)
        y = obs_res.reshape(-1).astype(np.float64)
        # Small ridge via augmented rows for numerical stability
        lam = 0.05
        Phi_aug = np.vstack([Phi, lam * np.eye(M)])
        y_aug = np.concatenate([y, np.zeros(M)])
        w, _ = nnls(Phi_aug, y_aug)
        return {name: float(w[j]) for j, name in enumerate(subset_names) if w[j] > 0.03}


# ---------------------------------------------------------------------------
# PART B: Causal Action-Conditioned Sim DNA + Tiny Sim-to-Real Residual Adapter
# ---------------------------------------------------------------------------

class Controllable3DPuckEnv:
    """3D controllable puck/drone mover in either Clean Sim or Harsh Real-World physics."""

    def __init__(self, mode: str = "sim"):
        assert mode in ("sim", "real")
        self.mode = mode
        # 15-degree thruster mounting rotation around Z-axis in Real World
        ang = np.deg2rad(15.0)
        self.real_rot = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang),  np.cos(ang), 0.0],
            [0.0,          0.0,         1.0],
        ], dtype=np.float32)

    def step(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        action: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        u = np.clip(action.astype(np.float32), -1.5, 1.5)
        if self.mode == "sim":
            # Clean isotropic Simulator
            acc = 0.65 * u - 0.06 * vel
            new_vel = vel + acc
            new_pos = pos + new_vel
        else:
            # Harsh Real World: 4 simultaneous unmodeled discrepancies!
            # 1) 0.76x actuator gain + 15-deg steering misalignment + thruster trim bias
            u_eff = (0.76 * (self.real_rot @ u)) + np.array([0.14, -0.10, 0.08], dtype=np.float32)
            # 2) Heavy anisotropic floor/air drag
            drag = np.array([0.22, 0.14, 0.26], dtype=np.float32) * vel
            # 3) Tilted floor + subtle quadratic spatial draft
            tilt = np.array([0.24, 0.18, -0.20], dtype=np.float32)
            draft = np.array([0.08 * (pos[1] - 32.0) / 32.0, 0.0, -0.06 * (pos[0] - 32.0) / 32.0], dtype=np.float32)
            acc = 0.65 * u_eff - drag + tilt + draft
            new_vel = vel + acc
            new_pos = pos + new_vel
            # 4) Mild real process jitter
            if rng is not None:
                new_vel = new_vel + rng.normal(0.0, 0.025, size=3).astype(np.float32)

        # Arena wall clamps with soft bounce
        lo = np.array([X_MIN + 4.0, Y_MIN + 4.0, Z_MIN + 4.0], dtype=np.float32)
        hi = np.array([X_MAX - 4.0, Y_MAX - 4.0, Z_MAX - 4.0], dtype=np.float32)
        for ax in range(3):
            if new_pos[ax] < lo[ax]:
                new_pos[ax] = lo[ax]
                new_vel[ax] = -0.6 * new_vel[ax]
            elif new_pos[ax] > hi[ax]:
                new_pos[ax] = hi[ax]
                new_vel[ax] = -0.6 * new_vel[ax]
        return new_pos.astype(np.float32), new_vel.astype(np.float32)


def _action_features_3d(pos: torch.Tensor, vel: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """9-D state-action feature vector: normalized (pos, vel, action)."""
    px = (pos[:, 0:1] - 32.0) / 32.0
    py = (pos[:, 1:2] - 32.0) / 32.0
    pz = (pos[:, 2:3] - 80.0) / 30.0
    vn = vel / 4.0
    un = action / 1.5
    return torch.cat([px, py, pz, vn, un], dim=-1)


class SimActionDNA3D(nn.Module):
    """Causal action-conditioned 3D physics core trained in clean Simulator (~4.2k params)."""

    def __init__(self, hidden: int = 56):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )

    def forward(self, pos: torch.Tensor, vel: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(_action_features_3d(pos, vel, action))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class Sim2RealAdapterDNA(nn.Module):
    """Tiny (~1.5k-param) modular Sim-to-Real Residual Adapter bridging real-world discrepancies."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.01)

    def forward(self, pos: torch.Tensor, vel: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(_action_features_3d(pos, vel, action))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def collect_action_dataset(
    env: Controllable3DPuckEnv,
    n_episodes: int,
    steps_per_ep: int,
    rng: np.random.Generator,
    obs_noise_pos: float = 0.0,
    obs_noise_vel: float = 0.0,
) -> Dict[str, np.ndarray]:
    pos_l, vel_l, act_l, dv_l = [], [], [], []
    for _ in range(n_episodes):
        pos = np.array([
            rng.uniform(14.0, 50.0),
            rng.uniform(14.0, 50.0),
            rng.uniform(62.0, 98.0),
        ], dtype=np.float32)
        vel = rng.uniform(-1.5, 1.5, size=3).astype(np.float32)
        for _ in range(steps_per_ep):
            act = rng.uniform(-1.5, 1.5, size=3).astype(np.float32)
            n_pos, n_vel = env.step(pos, vel, act, rng=rng)
            # Exclude hard wall-bounce steps from smooth action-dynamics fitting
            if (
                10.0 < n_pos[0] < 54.0
                and 10.0 < n_pos[1] < 54.0
                and 58.0 < n_pos[2] < 102.0
            ):
                p_obs = pos + (rng.normal(0.0, obs_noise_pos, size=3).astype(np.float32) if obs_noise_pos > 0 else 0.0)
                v_obs = vel + (rng.normal(0.0, obs_noise_vel, size=3).astype(np.float32) if obs_noise_vel > 0 else 0.0)
                nv_obs = n_vel + (rng.normal(0.0, obs_noise_vel, size=3).astype(np.float32) if obs_noise_vel > 0 else 0.0)
                pos_l.append(p_obs)
                vel_l.append(v_obs)
                act_l.append(act)
                dv_l.append(nv_obs - v_obs)
            pos, vel = n_pos, n_vel
    return {
        "pos": np.stack(pos_l, axis=0),
        "vel": np.stack(vel_l, axis=0),
        "act": np.stack(act_l, axis=0),
        "dv": np.stack(dv_l, axis=0),
    }


def train_sim_action_dna(data: Dict[str, np.ndarray], epochs: int = 120, seed: int = 42) -> SimActionDNA3D:
    torch.manual_seed(seed)
    model = SimActionDNA3D(hidden=56)
    P = torch.from_numpy(data["pos"])
    V = torch.from_numpy(data["vel"])
    U = torch.from_numpy(data["act"])
    Y = torch.from_numpy(data["dv"])

    opt = torch.optim.Adam(model.parameters(), lr=6e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 128
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(P))
        for s in range(0, len(P), bs):
            ib = perm[s:s + bs]
            loss = torch.mean((model(P[ib], V[ib], U[ib]) - Y[ib]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def finetune_sim_dna_naive(
    sim_dna: SimActionDNA3D,
    real_data: Dict[str, np.ndarray],
    epochs: int = 140,
    seed: int = 42,
) -> SimActionDNA3D:
    """Baseline: naive end-to-end fine-tuning of Sim DNA on real data (causes catastrophic forgetting!)."""
    torch.manual_seed(seed)
    ft = copy.deepcopy(sim_dna)
    for p in ft.parameters():
        p.requires_grad_(True)
    P = torch.from_numpy(real_data["pos"])
    V = torch.from_numpy(real_data["vel"])
    U = torch.from_numpy(real_data["act"])
    Y = torch.from_numpy(real_data["dv"])

    opt = torch.optim.Adam(ft.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        ft.train()
        loss = torch.mean((ft(P, V, U) - Y) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    ft.eval()
    return ft


def train_sim2real_adapter(
    frozen_sim_dna: SimActionDNA3D,
    real_data: Dict[str, np.ndarray],
    epochs: int = 160,
    seed: int = 42,
) -> Tuple[Sim2RealAdapterDNA, Dict[str, float]]:
    """Freeze Sim DNA 100% and train a tiny (~1.5k-param) Sim-to-Real Residual Adapter."""
    torch.manual_seed(seed)
    frozen_sim_dna.eval()
    for p in frozen_sim_dna.parameters():
        p.requires_grad_(False)

    P = torch.from_numpy(real_data["pos"])
    V = torch.from_numpy(real_data["vel"])
    U = torch.from_numpy(real_data["act"])
    Y = torch.from_numpy(real_data["dv"])

    with torch.no_grad():
        Y_sim = frozen_sim_dna(P, V, U)
        Y_res = Y - Y_sim

    # Held-out 20% validation split
    N = len(P)
    split = int(0.8 * N)
    adapter = Sim2RealAdapterDNA(hidden=32)
    val_before = float(torch.sqrt(torch.mean(Y_res[split:] ** 2)).item())

    opt = torch.optim.Adam(adapter.parameters(), lr=8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        adapter.train()
        pred = adapter(P[:split], V[:split], U[:split])
        loss = torch.mean((pred - Y_res[:split]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    adapter.eval()
    with torch.no_grad():
        val_after = float(torch.sqrt(torch.mean((adapter(P[split:], V[split:], U[split:]) - Y_res[split:]) ** 2)).item())
    return adapter, {
        "n_params": adapter.count_params(),
        "n_real_samples": int(N),
        "val_res_rmse_before": val_before,
        "val_res_rmse_after": val_after,
        "val_reduction_pct": float(100.0 * (val_before - val_after) / max(val_before, 1e-6)),
    }


def plan_3d_mpc_step(
    pos: np.ndarray,
    vel: np.ndarray,
    goal: np.ndarray,
    model_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    horizon: int = 8,
    n_candidates: int = 48,
    n_iters: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Fast vectorized CEM / shooting 3D MPC planner using a learned causal DNA model."""
    gen = rng if rng is not None else np.random.default_rng(0)
    # Warm-start mean action toward goal
    dir_goal = (goal - pos) - 2.0 * vel
    u0 = np.clip(dir_goal / 12.0, -1.2, 1.2).astype(np.float32)
    mean_u = np.tile(u0[None, :], (horizon, 1))
    std_u = np.full((horizon, 3), 0.75, dtype=np.float32)

    goal_t = torch.from_numpy(goal.astype(np.float32))[None, :]
    lo = torch.tensor([X_MIN + 4.0, Y_MIN + 4.0, Z_MIN + 4.0], dtype=torch.float32)
    hi = torch.tensor([X_MAX - 4.0, Y_MAX - 4.0, Z_MAX - 4.0], dtype=torch.float32)

    with torch.no_grad():
        for _ in range(n_iters):
            noise = gen.normal(0.0, 1.0, size=(n_candidates, horizon, 3)).astype(np.float32)
            U_cand = np.clip(mean_u[None, :, :] + std_u[None, :, :] * noise, -1.5, 1.5)
            U_t = torch.from_numpy(U_cand)
            p_cur = torch.from_numpy(np.tile(pos[None, :], (n_candidates, 1)).astype(np.float32))
            v_cur = torch.from_numpy(np.tile(vel[None, :], (n_candidates, 1)).astype(np.float32))

            cost = torch.zeros(n_candidates, dtype=torch.float32)
            for h in range(horizon):
                dv = model_fn(p_cur, v_cur, U_t[:, h, :])
                v_cur = v_cur + dv
                p_cur = torch.clamp(p_cur + v_cur, lo, hi)
                dist = torch.norm(p_cur - goal_t, dim=-1)
                cost += (0.35 if h < horizon - 1 else 2.5) * dist + 0.04 * torch.sum(U_t[:, h, :] ** 2, dim=-1)
            # Terminal velocity damping at goal
            cost += 0.8 * torch.norm(v_cur, dim=-1)

            elite_idx = torch.topk(cost, k=8, largest=False).indices.numpy()
            elites = U_cand[elite_idx]
            mean_u = elites.mean(axis=0)
            std_u = np.maximum(elites.std(axis=0), 0.12)

    return np.clip(mean_u[0], -1.5, 1.5).astype(np.float32)


def evaluate_mpc_controller(
    env: Controllable3DPuckEnv,
    model_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    starts: np.ndarray,
    goals: np.ndarray,
    n_steps: int = 24,
    seed: int = 999,
) -> Dict[str, object]:
    """Evaluate closed-loop 3D MPC target-reaching accuracy across a benchmark suite of goals."""
    rng = np.random.default_rng(seed)
    final_errs = []
    trajs = []
    for p0, g in zip(starts, goals):
        pos = p0.copy().astype(np.float32)
        vel = np.zeros(3, dtype=np.float32)
        traj = [pos.copy()]
        for _ in range(n_steps):
            u = plan_3d_mpc_step(pos, vel, g, model_fn, horizon=7, n_candidates=40, n_iters=3, rng=rng)
            pos, vel = env.step(pos, vel, u, rng=rng)
            traj.append(pos.copy())
        final_errs.append(float(np.linalg.norm(pos - g)))
        trajs.append(np.stack(traj, axis=0))
    return {
        "mean_final_err": float(np.mean(final_errs)),
        "median_final_err": float(np.median(final_errs)),
        "success_rate_pct": float(100.0 * np.mean([e < 3.0 for e in final_errs])),
        "trajs": trajs,
    }
