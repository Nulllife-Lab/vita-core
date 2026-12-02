"""VITA v3 — Phase 1: Universal Self-Supervised Entity & Latent Variable Discovery (VITA-JEPA).

Discovers invisible, non-geometric object properties (hidden mass, hidden charge, hidden damping)
purely from self-supervised temporal prediction wounds + VICReg anti-collapse regularization
(ZERO property labels, ZERO ground-truth physics hints during training!).

Also bridges learned latent slots directly into VITA's O(log K) DNA Router.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.world_model.world_3d import DEFAULT_RADIUS, X_MAX, X_MIN, Y_MAX, Y_MIN, Z_MAX, Z_MIN


# ---------------------------------------------------------------------------
# 1. Hidden-Property Multi-Body 3D World (Visually Identical, Latently Distinct)
# ---------------------------------------------------------------------------

@dataclass
class HiddenPropState3D:
    pos: np.ndarray      # (N, 3)
    vel: np.ndarray      # (N, 3)
    mass: np.ndarray     # (N,) hidden in [0.6, 2.4]
    charge: np.ndarray   # (N,) hidden in [-1.0, +1.0]
    damping: np.ndarray  # (N,) hidden in [0.01, 0.24]
    radius: np.ndarray   # (N,) identical 4.5 (visually indistinguishable!)

    def copy(self) -> "HiddenPropState3D":
        return HiddenPropState3D(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            mass=self.mass.copy(),
            charge=self.charge.copy(),
            damping=self.damping.copy(),
            radius=self.radius.copy(),
        )


def step_hidden_prop_world_3d(
    state: HiddenPropState3D,
    ext_force: Optional[np.ndarray] = None,
    dt: float = 1.0,
    substeps: int = 3,
    restitution: float = 0.90,
) -> Tuple[HiddenPropState3D, np.ndarray]:
    """Step 3D world where hidden mass, charge, and damping govern dynamics.

    Returns (next_state, had_contact (N,) bool).
    """
    pos = state.pos.copy().astype(np.float32)
    vel = state.vel.copy().astype(np.float32)
    mass = state.mass.astype(np.float32)
    charge = state.charge.astype(np.float32)
    damp = state.damping.astype(np.float32)
    rad = state.radius.astype(np.float32)
    N = pos.shape[0]
    h = dt / float(substeps)
    had_contact = np.zeros(N, dtype=bool)

    f_ext = np.array([0.0, 0.42, 0.0], dtype=np.float32) if ext_force is None else ext_force.astype(np.float32)

    for _ in range(substeps):
        acc = np.zeros((N, 3), dtype=np.float32)
        acc += f_ext[None, :] / mass[:, None]
        acc -= damp[:, None] * vel

        for i in range(N):
            for j in range(i + 1, N):
                delta = pos[j] - pos[i]
                dist2 = float(np.dot(delta, delta))
                dist = max(float(np.sqrt(dist2)), 1e-4)
                direction = delta / dist
                f_mag = -1.75 * float(charge[i] * charge[j]) / (dist2 / 480.0 + 0.45)
                f_vec = f_mag * direction
                acc[i] += f_vec / mass[i]
                acc[j] -= f_vec / mass[j]

        vel = vel + acc * h
        pos = pos + vel * h

        bounds = [(0, X_MIN, X_MAX), (1, Y_MIN, Y_MAX), (2, Z_MIN, Z_MAX)]
        for ax, lo, hi in bounds:
            for i in range(N):
                r = rad[i]
                if pos[i, ax] < lo + r:
                    pos[i, ax] = lo + r
                    if vel[i, ax] < 0.0:
                        vel[i, ax] = -vel[i, ax] * restitution
                    had_contact[i] = True
                elif pos[i, ax] > hi - r:
                    pos[i, ax] = hi - r
                    if vel[i, ax] > 0.0:
                        vel[i, ax] = -vel[i, ax] * restitution
                    had_contact[i] = True

        for i in range(N):
            for j in range(i + 1, N):
                delta = pos[j] - pos[i]
                dist2 = float(np.dot(delta, delta))
                min_d = float(rad[i] + rad[j])
                if dist2 < min_d * min_d:
                    dist = max(float(np.sqrt(dist2)), 1e-5)
                    n = delta / dist
                    overlap = min_d - dist
                    inv_mi, inv_mj = 1.0 / float(mass[i]), 1.0 / float(mass[j])
                    inv_sum = inv_mi + inv_mj
                    pos[i] -= n * overlap * (inv_mi / inv_sum)
                    pos[j] += n * overlap * (inv_mj / inv_sum)
                    rel_v = vel[j] - vel[i]
                    vn = float(np.dot(rel_v, n))
                    if vn < 0.0:
                        j_imp = -(1.0 + restitution) * vn / inv_sum
                        vel[i] -= j_imp * inv_mi * n
                        vel[j] += j_imp * inv_mj * n
                    had_contact[i] = True
                    had_contact[j] = True

    return HiddenPropState3D(
        pos=pos, vel=vel, mass=state.mass.copy(),
        charge=state.charge.copy(), damping=state.damping.copy(), radius=state.radius.copy(),
    ), had_contact


def sample_hidden_prop_scene(
    rng: np.random.Generator,
    n_bodies: int = 3,
    fixed_props: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> HiddenPropState3D:
    pos = np.zeros((n_bodies, 3), dtype=np.float32)
    rad = np.full(n_bodies, DEFAULT_RADIUS, dtype=np.float32)
    margin = DEFAULT_RADIUS + 8.0
    for i in range(n_bodies):
        for _ in range(200):
            cand = np.array([
                rng.uniform(X_MIN + margin, X_MAX - margin),
                rng.uniform(Y_MIN + margin, Y_MAX - margin - 6.0),
                rng.uniform(Z_MIN + margin, Z_MAX - margin),
            ], dtype=np.float32)
            if all(np.linalg.norm(cand - pos[j]) > 2.8 * DEFAULT_RADIUS for j in range(i)):
                pos[i] = cand
                break
    vel = rng.uniform(-2.6, 2.6, size=(n_bodies, 3)).astype(np.float32)
    if fixed_props is not None:
        mass, charge, damping = fixed_props
    else:
        mass = rng.uniform(0.6, 2.4, size=n_bodies).astype(np.float32)
        charge = rng.uniform(-1.0, 1.0, size=n_bodies).astype(np.float32)
        damping = rng.uniform(0.01, 0.24, size=n_bodies).astype(np.float32)
    return HiddenPropState3D(pos=pos, vel=vel, mass=mass, charge=charge, damping=damping, radius=rad)


def collect_hidden_prop_dataset(
    n_scenes: int,
    t_total: int = 30,
    n_bodies: int = 3,
    noise_pos: float = 0.02,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate unlabeled trajectory tensors + hidden properties (props used ONLY for evaluation!)."""
    rng = np.random.default_rng(seed)
    pos_all = np.zeros((n_scenes, t_total + 1, n_bodies, 3), dtype=np.float32)
    vel_all = np.zeros((n_scenes, t_total + 1, n_bodies, 3), dtype=np.float32)
    mass_all = np.zeros((n_scenes, n_bodies), dtype=np.float32)
    charge_all = np.zeros((n_scenes, n_bodies), dtype=np.float32)
    damp_all = np.zeros((n_scenes, n_bodies), dtype=np.float32)

    for s in range(n_scenes):
        st = sample_hidden_prop_scene(rng, n_bodies=n_bodies)
        mass_all[s] = st.mass
        charge_all[s] = st.charge
        damp_all[s] = st.damping
        pos_all[s, 0] = st.pos
        vel_all[s, 0] = st.vel
        for t in range(1, t_total + 1):
            st, _ = step_hidden_prop_world_3d(st)
            pos_all[s, t] = st.pos
            vel_all[s, t] = st.vel

    obs_pos = pos_all + rng.normal(0.0, noise_pos, size=pos_all.shape).astype(np.float32)
    obs_vel = vel_all + rng.normal(0.0, noise_pos * 0.4, size=vel_all.shape).astype(np.float32)
    return {
        "pos": pos_all,
        "vel": vel_all,
        "obs_pos": obs_pos,
        "obs_vel": obs_vel,
        "mass": mass_all,
        "charge": charge_all,
        "damping": damp_all,
    }


# ---------------------------------------------------------------------------
# 2. Universal Self-Supervised Slot-JEPA Architecture (Zero Property Labels!)
# ---------------------------------------------------------------------------

def _detect_clean_steps(pos_t: torch.Tensor, pos_tp1: torch.Tensor, vel: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
    """Purely kinematic (zero-label) detection of smooth non-impact intervals [t, t+1].

    Checks BOTH endpoints pos_t and pos_{t+1} with full velocity-travel clearance so mid-step
    wall or sphere bounces never leak into smooth latent acceleration discovery.
    """
    r = DEFAULT_RADIUS
    margin = 2.2

    def _inside(p: torch.Tensor) -> torch.Tensor:
        return (
            (p[..., 0] > X_MIN + r + margin) & (p[..., 0] < X_MAX - r - margin)
            & (p[..., 1] > Y_MIN + r + margin) & (p[..., 1] < Y_MAX - r - margin)
            & (p[..., 2] > Z_MIN + r + margin) & (p[..., 2] < Z_MAX - r - margin)
        )

    def _no_pair(p: torch.Tensor) -> torch.Tensor:
        dp = p[..., None, :, :] - p[..., :, None, :]
        N = p.shape[-2]
        dist = torch.sqrt(torch.sum(dp * dp, dim=-1) + 1e-4)
        eye = torch.eye(N, device=p.device, dtype=torch.bool)
        dist = dist.masked_fill(eye, 999.0)
        return dist.min(dim=-1).values > (2.0 * r + 2.5)

    in_walls = _inside(pos_t) & _inside(pos_tp1)
    no_pair_hit = _no_pair(pos_t) & _no_pair(pos_tp1)
    small_dv = torch.norm(dv, dim=-1) < 1.6
    return (in_walls & no_pair_hit & small_dv).to(pos_t.dtype).unsqueeze(-1)


class UniversalSlotJEPA(nn.Module):
    """Self-Supervised Relational Slot-JEPA discovering hidden intrinsic object properties.

    1. Temporal Relational Encoder + 2-round scene graph message passing -> z_prop (B, N, D_z)
       purely from unlabeled trajectory kinematics (ZERO property labels!).
    2. Factorized Continuous Latent Dynamics Predictor: predicts smooth 3D acceleration a_i
       from (vel, pairwise rel_p, z_prop), paired with clean VITA base boundary reflections!
    """

    def __init__(self, z_dim: int = 8, hidden: int = 72):
        super().__init__()
        self.z_dim = int(z_dim)

        # Per-step node encoder: v(3), dv(3), v_norm(1), dv_norm(1), dot(v, dv)(1) = 9
        self.enc_node = nn.Sequential(
            nn.Linear(9, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # Per-step relational edge encoder: dp(3), dir(3), dist(1), inv_d(1), v_i(3), dv_i(3), dv_j(3), dot(dv_i, dir)(1) = 18
        self.enc_edge = nn.Sequential(
            nn.Linear(18, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # Scene-level relational refinement (resolves coupled multi-body mass/charge simultaneously!)
        self.msg_mp = nn.Sequential(
            nn.Linear(4 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.enc_head = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, z_dim),
        )

        # Equivariant Bilinear Latent Dynamics Predictor (ZERO hardcoded force laws, ZERO property labels!):
        # 1) Learned linear/bilinear self-operator: W_const @ z_i + (w_vel^T z_i) * v_i + small residual MLP
        self.W_const = nn.Linear(z_dim, 3, bias=True)
        self.w_vel = nn.Linear(z_dim, 1, bias=True)
        self.pred_self_res = nn.Sequential(
            nn.Linear(4 + z_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.pred_self_res[-1].weight)
        nn.init.zeros_(self.pred_self_res[-1].bias)

        # 2) Learned radial-equivariant bilinear pairwise interaction: (z_i^T B z_j) * phi_rad(dist) * dir_ij
        #    Note: general asymmetric B allows discovering mass-weighted pairwise coupling (q_i/m_i) * q_j!
        self.B_edge = nn.Parameter(torch.randn(z_dim, z_dim) * 0.25)
        self.phi_rad = nn.Sequential(
            nn.Linear(2, 48),
            nn.GELU(),
            nn.Linear(48, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def encode_latent_slots(self, obs_pos: torch.Tensor, obs_vel: torch.Tensor) -> torch.Tensor:
        """Infer time-invariant latent intrinsic slot vector z_prop (B, N, D_z) from context window."""
        B, T, N, _ = obs_pos.shape
        p_t = obs_pos[:, :-1]
        p_tp1 = obs_pos[:, 1:]
        v_t = obs_vel[:, :-1]
        dv_t = obs_vel[:, 1:] - obs_vel[:, :-1]

        clean_w = _detect_clean_steps(p_t, p_tp1, v_t, dv_t)  # (B, T-1, N, 1)
        w_sum = torch.clamp(clean_w.sum(dim=1, keepdim=True), min=1.0)
        w_norm = clean_w / w_sum

        v_n = v_t / 3.0
        dv_n = torch.clamp(dv_t, -2.0, 2.0) / 0.5
        v_mag = torch.norm(v_n, dim=-1, keepdim=True)
        dv_mag = torch.norm(dv_n, dim=-1, keepdim=True)
        v_dot_dv = torch.sum(v_n * dv_n, dim=-1, keepdim=True)
        nf = torch.cat([v_n, dv_n, v_mag, dv_mag, v_dot_dv], dim=-1)  # 9
        h_node = self.enc_node(nf)  # (B, T-1, N, H)

        # Pairwise relational observations over time
        dp = p_t[:, :, None, :, :] - p_t[:, :, :, None, :]  # p_j - p_i
        dist = torch.sqrt(torch.sum(dp * dp, dim=-1, keepdim=True) + 1e-4)
        direction = dp / dist
        inv_d = 1.0 / (dist / 18.0 + 0.40)

        vi_e = v_n[:, :, :, None, :].expand(B, T - 1, N, N, 3)
        dvi_e = dv_n[:, :, :, None, :].expand(B, T - 1, N, N, 3)
        dvj_e = dv_n[:, :, None, :, :].expand(B, T - 1, N, N, 3)
        proj = torch.sum(dvi_e * direction, dim=-1, keepdim=True)
        ef = torch.cat([dp / 24.0, direction, dist / 24.0, inv_d, vi_e, dvi_e, dvj_e, proj], dim=-1)  # 18

        eye = 1.0 - torch.eye(N, device=obs_pos.device, dtype=obs_pos.dtype).view(1, 1, N, N, 1)
        h_edge = (self.enc_edge(ef) * eye).sum(dim=3) / max(N - 1, 1)

        # Clean-masked temporal pooling
        n_mean = (h_node * w_norm).sum(dim=1)
        e_mean = (h_edge * w_norm).sum(dim=1)
        h0 = torch.cat([n_mean, e_mean], dim=-1)  # (B, N, 2H)

        # 1 round of scene-level graph message passing across bodies
        hi = h0[:, :, None, :].expand(B, N, N, h0.shape[-1])
        hj = h0[:, None, :, :].expand(B, N, N, h0.shape[-1])
        eye2 = 1.0 - torch.eye(N, device=obs_pos.device, dtype=obs_pos.dtype).view(1, N, N, 1)
        mp = (self.msg_mp(torch.cat([hi, hj], dim=-1)) * eye2).sum(dim=2) / max(N - 1, 1)  # (B, N, H)

        return self.enc_head(torch.cat([h0, mp], dim=-1))

    def predict_smooth_accel(self, pos: torch.Tensor, vel: torch.Tensor, z_prop: torch.Tensor) -> torch.Tensor:
        """Equivariant Bilinear Latent Dynamics: predicts smooth 3D acceleration a_i (B, N, 3)."""
        B, N, _ = pos.shape
        speed = torch.norm(vel, dim=-1, keepdim=True) / 3.0
        # 1) Self acceleration: ambient response + velocity-proportional response + tiny nonlinear residual
        a_const = self.W_const(z_prop)                       # (B, N, 3)
        a_vel = self.w_vel(z_prop) * vel                     # (B, N, 3)
        sf = torch.cat([vel / 3.0, speed, z_prop], dim=-1)
        acc = a_const + a_vel + 0.05 * self.pred_self_res(sf)

        # 2) Pairwise radial-equivariant bilinear interaction
        if N > 1:
            dp = pos[:, None, :, :] - pos[:, :, None, :]     # (B, N, N, 3) p_j - p_i
            dist = torch.sqrt(torch.sum(dp * dp, dim=-1, keepdim=True) + 1e-4)
            direction = dp / dist
            r_feat = torch.cat([dist / 24.0, 1.0 / (dist / 16.0 + 0.35)], dim=-1)  # (B, N, N, 2)
            rad_env = self.phi_rad(r_feat)                   # (B, N, N, 1)

            # Bilinear latent coupling c_ij = z_i^T B z_j -> (B, N, N, 1)
            zB = torch.matmul(z_prop, self.B_edge)           # (B, N, D)
            coup = torch.matmul(zB, z_prop.transpose(-1, -2)).unsqueeze(-1)  # (B, N, N, 1)

            eye = 1.0 - torch.eye(N, device=pos.device, dtype=pos.dtype).view(1, N, N, 1)
            edge_a = (coup * rad_env * direction) * eye
            acc = acc + edge_a.sum(dim=2)
        return acc

    def rollout(
        self,
        pos0: torch.Tensor,
        vel0: torch.Tensor,
        z_prop: torch.Tensor,
        n_steps: int,
        substeps: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-step 3D rollout combining learned smooth latent dynamics + universal VITA boundary reflection."""
        p, v = pos0, vel0
        r = DEFAULT_RADIUS
        lo = torch.tensor([X_MIN + r, Y_MIN + r, Z_MIN + r], device=pos0.device, dtype=pos0.dtype)
        hi = torch.tensor([X_MAX - r, Y_MAX - r, Z_MAX - r], device=pos0.device, dtype=pos0.dtype)
        h = 1.0 / float(substeps)
        ps, vs = [p], [v]

        for _ in range(n_steps):
            for _s in range(substeps):
                acc = self.predict_smooth_accel(p, v, z_prop)
                v = v + acc * h
                p_next = p + v * h
                hit_lo = p_next < lo
                hit_hi = p_next > hi
                p = torch.clamp(p_next, lo, hi)
                v = torch.where(hit_lo | hit_hi, -0.90 * v, v)
            ps.append(p)
            vs.append(v)
        return torch.stack(ps, dim=1), torch.stack(vs, dim=1)

    def refine_latent_slots(
        self,
        obs_pos: torch.Tensor,
        obs_vel: torch.Tensor,
        z_init: torch.Tensor,
        n_steps: int = 100,
        lr: float = 0.09,
    ) -> torch.Tensor:
        """VITA System-2 Self-Supervised Contractive Wound Relaxation on latent slots z_prop.

        Batch-size-invariant per-body optimization minimizing ONLY the observed context-window
        prediction wound (ZERO labels, ZERO future access!).
        """
        p_t = obs_pos[:, :-1]
        p_tp1 = obs_pos[:, 1:]
        v_t = obs_vel[:, :-1]
        dv_t = obs_vel[:, 1:] - obs_vel[:, :-1]
        clean_m = _detect_clean_steps(p_t, p_tp1, v_t, dv_t)  # (B, T-1, N, 1)

        B, Tm1, N, _ = p_t.shape
        p_mid = 0.5 * (p_t + p_tp1)
        v_mid = 0.5 * (v_t + obs_vel[:, 1:])
        p_flat = p_mid.reshape(B * Tm1, N, 3)
        v_flat = v_mid.reshape(B * Tm1, N, 3)
        dv_flat = dv_t.reshape(B * Tm1, N, 3)
        m_flat = clean_m.reshape(B * Tm1, N, 1)

        # Freeze predictor weights while relaxing z_prop strictly against observed context wounds
        z = z_init.detach().clamp(-1.5, 1.5).clone().requires_grad_(True)
        opt_z = torch.optim.Adam([z], lr=lr)
        for _ in range(n_steps):
            z_exp = z[:, None, :, :].expand(B, Tm1, N, self.z_dim).reshape(B * Tm1, N, self.z_dim)
            pred = self.predict_smooth_accel(p_flat, v_flat, z_exp)
            wound = torch.sum(m_flat * (pred - dv_flat) ** 2)
            # Contractive homeostatic pull toward origin keeps unobservable/0-clean-step bodies centered cleanly
            reg = 1.5e-4 * torch.sum(z ** 2)
            loss = wound + reg
            opt_z.zero_grad()
            loss.backward()
            opt_z.step()
            with torch.no_grad():
                z.clamp_(-2.5, 2.5)
        return z.detach()

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def vicreg_loss(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    z_flat = z.reshape(-1, z.shape[-1])
    z_c = z_flat - z_flat.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
    var_loss = torch.mean(torch.relu(gamma - std))
    cov = (z_c.T @ z_c) / max(len(z_flat) - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = torch.mean(off_diag ** 2)
    return var_loss + 0.5 * cov_loss


class KinematicOnlyBaseline(nn.Module):
    """Ablation baseline: identical predictor architecture WITHOUT learned hidden latent slots."""

    def __init__(self, hidden: int = 72):
        super().__init__()
        self.inner = UniversalSlotJEPA(z_dim=1, hidden=hidden)

    def predict_smooth_accel(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        z_zero = torch.zeros(pos.shape[0], pos.shape[1], 1, device=pos.device, dtype=pos.dtype)
        return self.inner.predict_smooth_accel(pos, vel, z_zero)

    def rollout(self, pos0: torch.Tensor, vel0: torch.Tensor, n_steps: int):
        z_zero = torch.zeros(pos0.shape[0], pos0.shape[1], 1, device=pos0.device, dtype=pos0.dtype)
        return self.inner.rollout(pos0, vel0, z_zero, n_steps)


def train_universal_slot_jepa(
    train_data: Dict[str, np.ndarray],
    z_dim: int = 4,
    t_ctx: int = 14,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 4e-3,
    seed: int = 42,
) -> Tuple[UniversalSlotJEPA, KinematicOnlyBaseline]:
    """Train UniversalSlotJEPA purely via self-supervised prediction wounds + VICReg (ZERO labels!).

    Trains the relational predictor jointly with per-scene learnable latent slots (auto-decoding
    JEPA predictive coding) AND amortizes the fast System-1 encoder to match those discovered slots!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    P_obs = torch.from_numpy(train_data["obs_pos"])   # (S, T+1, N, 3)
    V_obs = torch.from_numpy(train_data["obs_vel"])
    S, T_all, N, _ = P_obs.shape

    jepa = UniversalSlotJEPA(z_dim=z_dim, hidden=72)
    # Per-training-scene free latent slots (initialized near zero, ZERO property labels!)
    Z_free = nn.Parameter(torch.randn(S, N, z_dim) * 0.05)

    # Separate learning rate for Z_free because each scene slot gets only 1 update/epoch (vs S/bs for net weights!)
    dyn_params = (
        list(jepa.W_const.parameters()) + list(jepa.w_vel.parameters())
        + list(jepa.pred_self_res.parameters()) + [jepa.B_edge] + list(jepa.phi_rad.parameters())
    )
    opt_dyn = torch.optim.Adam([
        {"params": dyn_params, "lr": lr, "weight_decay": 1e-5},
        {"params": [Z_free], "lr": 0.08, "weight_decay": 0.0},
    ])
    sched_dyn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dyn, T_max=epochs)

    opt_enc = torch.optim.Adam(
        list(jepa.enc_node.parameters()) + list(jepa.enc_edge.parameters())
        + list(jepa.msg_mp.parameters()) + list(jepa.enc_head.parameters()),
        lr=3e-3,
        weight_decay=1e-4,
    )
    sched_enc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, T_max=epochs)

    base = KinematicOnlyBaseline(hidden=72)
    opt_b = torch.optim.Adam(base.parameters(), lr=lr, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=epochs)

    for ep in range(epochs):
        perm = rng.permutation(S)
        jepa.train()
        base.train()
        ep_loss_dyn = 0.0
        n_b = 0
        for st in range(0, S, batch_size):
            ib = perm[st:st + batch_size]
            p_b = P_obs[ib]
            v_b = V_obs[ib]
            z_b = Z_free[ib]  # (B, N, z_dim)

            # 1) Predictive-Coding JEPA Dynamics + Free Latent Slot Discovery (all clean interior intervals)
            p_all = p_b[:, :-1]
            p_nxt = p_b[:, 1:]
            v_all = v_b[:, :-1]
            v_nxt = v_b[:, 1:]
            dv_all = v_nxt - v_all
            m_all = _detect_clean_steps(p_all, p_nxt, v_all, dv_all)

            B_cur, Ta = p_all.shape[0], p_all.shape[1]
            z_exp = z_b[:, None, :, :].expand(B_cur, Ta, N, z_dim).reshape(B_cur * Ta, N, z_dim)
            p_flat = (0.5 * (p_all + p_nxt)).reshape(B_cur * Ta, N, 3)
            v_flat = (0.5 * (v_all + v_nxt)).reshape(B_cur * Ta, N, 3)
            dv_flat = dv_all.reshape(B_cur * Ta, N, 3)
            m_flat = m_all.reshape(B_cur * Ta, N, 1)

            acc_pred = jepa.predict_smooth_accel(p_flat, v_flat, z_exp)
            loss_dyn = torch.sum(m_flat * (acc_pred - dv_flat) ** 2) / torch.clamp(m_flat.sum() * 3.0, min=1.0)
            # Subtle VICReg + norm bound keeps z well-conditioned without competing with dynamics!
            loss_z = loss_dyn + 2e-4 * vicreg_loss(z_b) + 1e-4 * torch.mean(z_b ** 2)

            opt_dyn.zero_grad()
            loss_z.backward()
            opt_dyn.step()
            ep_loss_dyn += float(loss_dyn.item())
            n_b += 1

            # 2) Amortize fast System-1 Encoder to predict the discovered latent slots (start after ep 10)
            if ep >= 10:
                z_enc = jepa.encode_latent_slots(p_b[:, :t_ctx + 1], v_b[:, :t_ctx + 1])
                loss_enc = torch.mean((z_enc - z_b.detach()) ** 2)
                opt_enc.zero_grad()
                loss_enc.backward()
                opt_enc.step()

            # 3) Kinematic-only ablation baseline on the exact same targets
            acc_b = base.predict_smooth_accel(p_flat, v_flat)
            loss_b = torch.sum(m_flat * (acc_b - dv_flat) ** 2) / torch.clamp(m_flat.sum() * 3.0, min=1.0)
            opt_b.zero_grad()
            loss_b.backward()
            opt_b.step()

        sched_dyn.step()
        if ep >= 10:
            sched_enc.step()
        sched_b.step()
        if ep in (0, 29, 59, epochs - 1):
            print(f"    [JEPA ep {ep+1:3d}/{epochs}] smooth_accel_mse={ep_loss_dyn / max(n_b, 1):.6f} | z_std={float(Z_free.detach().std()):.3f}")

    jepa.eval()
    base.eval()
    return jepa, base


# ---------------------------------------------------------------------------
# 3. Latent-Slot O(log K) DNA Router Bridge
# ---------------------------------------------------------------------------

class LatentSlotDNARouter:
    """Indexes modular regime cores directly by their self-supervised JEPA latent signature."""

    def __init__(self, top_m: int = 4):
        self.top_m = int(top_m)
        self.names: List[str] = []
        self.sigs: List[np.ndarray] = []

    def register_prototype(self, name: str, z_proto: np.ndarray):
        v = z_proto.reshape(-1).astype(np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        self.names.append(name)
        self.sigs.append(v)

    def query_top_m(self, z_query: np.ndarray, top_m: Optional[int] = None) -> List[Tuple[str, float]]:
        m = min(top_m or self.top_m, len(self.names))
        q = z_query.reshape(-1).astype(np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        M_mat = np.stack(self.sigs, axis=0)
        scores = M_mat @ q
        order = np.argsort(-scores)[:m]
        return [(self.names[int(i)], float(scores[i])) for i in order]
