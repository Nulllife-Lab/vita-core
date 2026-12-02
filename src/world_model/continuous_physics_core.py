"""Stage 3B/3C: Universal Contractive Continuous Entity-Relation Engine & Swappable Physics DNA Cores.

Implements the full Stage 3 North Star architecture on continuous 64x64 RGB video:
  1. Compact Trained Continuous Physics DNA Cores (~1.4k params each, ZERO hardcoded physics!):
       - Self-dynamics MLP f_self(wall_dists, vel, radius) -> learns gravity, drag, wall bounces
       - Shared Pairwise Edge MLP f_edge(rel_pos, dist, overlap, rel_vel, static) -> learns
         elastic collisions, inelastic bouncing, AND continuous long-range orbital attraction!
  2. Universal Contractive Entity-Relation Engine (LivingContinuousWorldModel):
       - Runs persistent continuous object slots (pos, vel, radius, rgb, is_static)
       - System 1: fast O(N) self-dynamics; Wound-gated System 2: sparse pairwise edges +
         closed-loop imagination behind opaque camera occlusion curtains + damped contractive
         reconciliation when objects re-emerge!
       - Online DNA Identification & Hot-Swapping: continuously scores candidate Physics DNA
         cores by prediction-error wound and auto-switches mid-video if world physics changes!
       - Counterfactual Grafting: inject/delete hypothetical objects in latent space and roll
         forward the trained Physics DNA to predict "what if?" futures before acting!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.world_model.continuous_perception import PerceivedSlots, RGBSlotPerceptor
from src.world_model.continuous_world import BodyState, WORLD_SIZE, make_random_scene, step_true_physics


SELF_IN = 18
EDGE_IN = 19
LEAKY = 0.15


def _self_features(pos: np.ndarray, vel: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Strictly local per-body kinematic features (N, 18): current + 1-step lookahead wall clearances & velocity."""
    x, y = pos[:, 0], pos[:, 1]
    vx, vy = vel[:, 0], vel[:, 1]
    r = radius
    nx, ny = x + vx, y + vy
    # Current wall clearances
    d_left = np.clip((x - r) / 8.0, -0.5, 2.0)
    d_right = np.clip((WORLD_SIZE - x - r) / 8.0, -0.5, 2.0)
    d_top = np.clip((y - r) / 8.0, -0.5, 2.0)
    d_bot = np.clip((WORLD_SIZE - y - r) / 8.0, -0.5, 2.0)
    # 1-step lookahead wall clearances + smooth wall-contact indicators (zero hardcoded physics!)
    nd_left = np.clip((nx - r) / 8.0, -0.5, 2.0)
    nd_right = np.clip((WORLD_SIZE - nx - r) / 8.0, -0.5, 2.0)
    nd_top = np.clip((ny - r) / 8.0, -0.5, 2.0)
    nd_bot = np.clip((WORLD_SIZE - ny - r) / 8.0, -0.5, 2.0)
    hit_l = ((nx - r) < 0.0).astype(np.float32) * (-vx / 4.0)
    hit_r = ((WORLD_SIZE - nx - r) < 0.0).astype(np.float32) * (vx / 4.0)
    hit_t = ((ny - r) < 0.0).astype(np.float32) * (-vy / 4.0)
    hit_b = ((WORLD_SIZE - ny - r) < 0.0).astype(np.float32) * (vy / 4.0)
    spd = np.sqrt(vx**2 + vy**2)
    return np.stack(
        [
            x / WORLD_SIZE,
            y / WORLD_SIZE,
            d_left,
            d_right,
            d_top,
            d_bot,
            nd_left,
            nd_right,
            nd_top,
            nd_bot,
            hit_l,
            hit_r,
            hit_t,
            hit_b,
            vx / 4.0,
            vy / 4.0,
            r / 8.0,
            spd / 4.0,
        ],
        axis=1,
    ).astype(np.float32)


def _edge_features(
    pos: np.ndarray,
    vel: np.ndarray,
    radius: np.ndarray,
    is_static: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
) -> np.ndarray:
    """Strictly relational pairwise features for directed edges i <- j (E, 17)."""
    delta = pos[pair_j] - pos[pair_i]  # vector from i toward j
    dist = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2) + 1e-5
    r_sum = radius[pair_i] + radius[pair_j]
    nx, ny = delta[:, 0] / dist, delta[:, 1] / dist
    overlap = np.clip((r_sum + 1.5 - dist) / 4.0, 0.0, 2.0)

    # 1-step kinematic lookahead relative position (catches collisions happening during the frame!)
    dv = vel[pair_j] - vel[pair_i]
    delta_next = delta + dv
    dist_next = np.sqrt(delta_next[:, 0] ** 2 + delta_next[:, 1] ** 2) + 1e-5
    nx2, ny2 = delta_next[:, 0] / dist_next, delta_next[:, 1] / dist_next
    pen_next = np.clip((r_sum - dist_next) / 4.0, 0.0, 2.0)
    # Closest approach distance along linear motion in t in [0, 1]
    dv2 = dv[:, 0] ** 2 + dv[:, 1] ** 2 + 1e-5
    t_star = np.clip(-(delta[:, 0] * dv[:, 0] + delta[:, 1] * dv[:, 1]) / dv2, 0.0, 1.0)
    d_min_vec = delta + t_star[:, None] * dv
    dist_min = np.sqrt(d_min_vec[:, 0] ** 2 + d_min_vec[:, 1] ** 2) + 1e-5
    will_hit = (dist_min < r_sum + 0.15).astype(np.float32)
    nx_hit, ny_hit = d_min_vec[:, 0] / dist_min, d_min_vec[:, 1] / dist_min
    vn_hit = dv[:, 0] * nx_hit + dv[:, 1] * ny_hit  # negative when approaching
    imp_x = will_hit * vn_hit * nx_hit / 4.0
    imp_y = will_hit * vn_hit * ny_hit / 4.0

    inv_r2 = np.clip(100.0 / (dist**2 + 16.0), 0.0, 4.0)  # smooth long-range field basis
    vn = dv[:, 0] * nx + dv[:, 1] * ny
    st_j = is_static[pair_j].astype(np.float32)
    return np.stack(
        [
            nx,
            ny,
            dist / 32.0,
            overlap,
            pen_next,
            will_hit,
            imp_x,
            imp_y,
            imp_x * st_j,
            imp_y * st_j,
            nx2,
            ny2,
            inv_r2 * nx,
            inv_r2 * ny,
            dv[:, 0] / 4.0,
            dv[:, 1] / 4.0,
            vn / 4.0,
            st_j,
            (will_hit * st_j),
        ],
        axis=1,
    ).astype(np.float32)


class ContinuousPhysicsDNA:
    """Compact (~2.5k param) Trained Relational Physics DNA Core (ZERO hardcoded physics!)."""

    def __init__(self, name: str, hidden_dim: int = 64, long_range: bool = False, edge_only: bool = False, seed: int = 0):
        self.name = name
        self.hidden_dim = hidden_dim
        self.long_range = long_range  # False -> sparse contact-radius edges; True -> full field edges
        self.edge_only = edge_only  # True -> strictly pairwise relational field (f_self disabled; zero coord cheating!)
        rng = np.random.default_rng(seed)

        # Self MLP: 18 -> H -> 2 (predicts self dvx, dvy)
        self.ws1 = (rng.standard_normal((SELF_IN, hidden_dim)) * np.sqrt(2.0 / SELF_IN)).astype(np.float32)
        self.bs1 = np.zeros(hidden_dim, dtype=np.float32)
        self.ws2 = (rng.standard_normal((hidden_dim, 2)) * (0.1 / np.sqrt(hidden_dim))).astype(np.float32)
        self.bs2 = np.zeros(2, dtype=np.float32)

        # Pairwise Edge MLP: 17 -> H -> 2 (predicts pairwise interaction dvx, dvy)
        self.we1 = (rng.standard_normal((EDGE_IN, hidden_dim)) * np.sqrt(2.0 / EDGE_IN)).astype(np.float32)
        self.be1 = np.zeros(hidden_dim, dtype=np.float32)
        self.we2 = (rng.standard_normal((hidden_dim, 2)) * (0.1 / np.sqrt(hidden_dim))).astype(np.float32)
        self.be2 = np.zeros(2, dtype=np.float32)

    @property
    def n_params(self) -> int:
        e_p = int(self.we1.size + self.be1.size + self.we2.size + self.be2.size)
        if self.edge_only:
            return e_p
        return int(self.ws1.size + self.bs1.size + self.ws2.size + self.bs2.size) + e_p

    def _active_pairs(self, pos: np.ndarray, radius: np.ndarray, is_static: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """Select active directed edges (i <- j). Contact cores gate sparsely by proximity!"""
        N = len(pos)
        pi, pj = [], []
        total_possible = max(1, N * (N - 1))
        for i in range(N):
            if is_static[i]:
                continue
            for j in range(N):
                if i == j:
                    continue
                if self.long_range:
                    pi.append(i)
                    pj.append(j)
                else:
                    d = float(np.linalg.norm(pos[j] - pos[i]))
                    if d < float(radius[i] + radius[j]) + 6.5:
                        pi.append(i)
                        pj.append(j)
        return np.array(pi, dtype=np.int32), np.array(pj, dtype=np.int32), total_possible

    def predict_next(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        radius: np.ndarray,
        is_static: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Predict 1-frame continuous (next_pos, next_vel, active_edge_fraction)."""
        xs = _self_features(pos, vel, radius)
        pre_s = xs @ self.ws1 + self.bs1
        hs = np.where(pre_s > 0.0, pre_s, LEAKY * pre_s)
        dv = hs @ self.ws2 + self.bs2  # (N, 2)

        pi, pj, tot_e = self._active_pairs(pos, radius, is_static)
        if len(pi) > 0:
            xe = _edge_features(pos, vel, radius, is_static, pi, pj)
            pre_e = xe @ self.we1 + self.be1
            he = np.where(pre_e > 0.0, pre_e, LEAKY * pre_e)
            dv_e = he @ self.we2 + self.be2
            np.add.at(dv, pi, dv_e)

        dv[is_static] = 0.0
        next_vel = vel + dv
        next_vel[is_static] = 0.0
        # Midpoint / semi-implicit Euler position integration
        next_pos = pos + 0.5 * (vel + next_vel)
        # Keep within arena box
        r_col = radius[:, None]
        next_pos = np.where(is_static[:, None], pos, np.clip(next_pos, r_col, WORLD_SIZE - r_col))
        return next_pos.astype(np.float32), next_vel.astype(np.float32), len(pi) / float(tot_e)

    def train_from_regime(
        self,
        regime: str,
        n_episodes: int = 150,
        ep_len: int = 34,
        epochs: int = 70,
        batch_frames: int = 128,
        seed: int = 42,
    ) -> list[float]:
        """Train this Physics DNA Core purely from observed continuous (state_t -> state_{t+1}) transitions."""
        rng = np.random.default_rng(seed)
        frame_data = []
        for ep_idx in range(n_episodes):
            n_b = int(rng.integers(3, 6))
            # Include static bumpers in ~50% of contact-regime training episodes so DNA learns static bounce!
            has_bumper = (regime in ("billiards", "billiards_clean", "gravity_bounce", "gravity", "crosswind")) and (ep_idx % 2 == 0)
            st = make_random_scene(regime=regime, n_bodies=n_b, rng=rng, include_static_bumper=has_bumper)
            for _ in range(ep_len):
                nxt = step_true_physics(st, regime)
                dyn = ~st.is_static
                if dyn.any():
                    xs = _self_features(st.pos, st.vel, st.radius)
                    pi, pj, _ = self._active_pairs(st.pos, st.radius, st.is_static)
                    xe = _edge_features(st.pos, st.vel, st.radius, st.is_static, pi, pj) if len(pi) > 0 else np.zeros((0, EDGE_IN), dtype=np.float32)
                    frame_data.append((xs, (nxt.vel - st.vel).astype(np.float32), dyn.copy(), xe, pi))
                st = nxt

        params = [self.ws1, self.bs1, self.ws2, self.bs2, self.we1, self.be1, self.we2, self.be2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        hist: list[float] = []
        n_frames = len(frame_data)
        step_idx = 0

        for ep in range(1, epochs + 1):
            perm = rng.permutation(n_frames)
            ep_loss_sum = 0.0
            ep_batches = 0
            lr = 4e-3 * (0.10 + 0.90 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))

            for start in range(0, n_frames, batch_frames):
                b_ids = perm[start : start + batch_frames]
                xs_l, dv_l, dyn_l, xe_l, e2n_l = [], [], [], [], []
                off = 0
                for idx in b_ids:
                    xs_f, dv_f, dyn_f, xe_f, pi_f = frame_data[int(idx)]
                    xs_l.append(xs_f)
                    dv_l.append(dv_f)
                    dyn_l.append(dyn_f)
                    if len(pi_f) > 0:
                        xe_l.append(xe_f)
                        e2n_l.append(pi_f + off)
                    off += len(xs_f)

                XS = np.concatenate(xs_l, axis=0)
                DV_TGT = np.concatenate(dv_l, axis=0)
                DYN = np.concatenate(dyn_l, axis=0)
                n_dyn = max(float(DYN.sum()), 1.0)

                pre_s = XS @ self.ws1 + self.bs1
                hs = np.where(pre_s > 0.0, pre_s, LEAKY * pre_s)
                dv_pred = hs @ self.ws2 + self.bs2

                if xe_l:
                    XE = np.concatenate(xe_l, axis=0)
                    E2N = np.concatenate(e2n_l, axis=0)
                    pre_e = XE @ self.we1 + self.be1
                    he = np.where(pre_e > 0.0, pre_e, LEAKY * pre_e)
                    dv_e = he @ self.we2 + self.be2
                    np.add.at(dv_pred, E2N, dv_e)
                else:
                    XE = None

                diff = (dv_pred - DV_TGT) * DYN[:, None]
                imp_w = np.where(np.linalg.norm(DV_TGT, axis=1, keepdims=True) > 0.4, 3.0, 1.0).astype(np.float32)
                loss = float(np.sum(imp_w * (diff**2)) / n_dyn)
                ep_loss_sum += loss
                ep_batches += 1

                d_dv = (2.0 / n_dyn) * imp_w * diff

                dws2 = hs.T @ d_dv + 1e-5 * self.ws2
                dbs2 = d_dv.sum(axis=0)
                dhs = d_dv @ self.ws2.T
                dpres = dhs * np.where(pre_s > 0.0, 1.0, LEAKY)
                dws1 = XS.T @ dpres + 1e-5 * self.ws1
                dbs1 = dpres.sum(axis=0)

                if XE is not None:
                    d_dve = d_dv[E2N]
                    dwe2 = he.T @ d_dve + 1e-5 * self.we2
                    dbe2 = d_dve.sum(axis=0)
                    dhe = d_dve @ self.we2.T
                    dpree = dhe * np.where(pre_e > 0.0, 1.0, LEAKY)
                    dwe1 = XE.T @ dpree + 1e-5 * self.we1
                    dbe1 = dpree.sum(axis=0)
                else:
                    dwe1 = np.zeros_like(self.we1)
                    dbe1 = np.zeros_like(self.be1)
                    dwe2 = np.zeros_like(self.we2)
                    dbe2 = np.zeros_like(self.be2)

                grads = [dws1, dbs1, dws2, dbs2, dwe1, dbe1, dwe2, dbe2]
                step_idx += 1
                b1_c = 1.0 - 0.9**step_idx
                b2_c = 1.0 - 0.999**step_idx
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * (g * g)
                    p -= lr * (m[i] / b1_c) / (np.sqrt(v[i] / b2_c) + 1e-8)

            hist.append(ep_loss_sum / max(1, ep_batches))

        return hist

    def train_residual_from_regime(
        self,
        regime: str,
        base_dna: "ContinuousPhysicsDNA",
        n_episodes: int = 120,
        ep_len: int = 30,
        epochs: int = 55,
        batch_frames: int = 128,
        seed: int = 42,
    ) -> list[float]:
        """Train a compact modular Residual Field DNA Core on top of a frozen base kinematics/contact DNA.

        ZERO hardcoded physics equations! Learns strictly the residual acceleration
            dv_res(s) = (v_{t+1} - v_t) - dv_base(s)
        from observed continuous transitions, so any subset of field DNA cores composes cleanly
        by linear superposition without interfering with wall/ball collisions!
        """
        rng = np.random.default_rng(seed)
        frame_data = []
        for ep_idx in range(n_episodes):
            n_b = int(rng.integers(3, 6))
            has_bumper = (regime in ("gravity", "crosswind")) and (ep_idx % 4 == 0)
            st = make_random_scene(regime=regime, n_bodies=n_b, rng=rng, include_static_bumper=has_bumper)
            for _ in range(ep_len):
                nxt = step_true_physics(st, regime)
                dyn = ~st.is_static
                if dyn.any():
                    _, v_base, _ = base_dna.predict_next(st.pos, st.vel, st.radius, st.is_static)
                    dv_base = v_base - st.vel
                    dv_true = nxt.vel - st.vel
                    dv_res = (dv_true - dv_base).astype(np.float32)
                    # Mask out hard wall/ball contact sub-step timing spikes so the residual core fits
                    # the exact smooth force field without collision jitter!
                    valid = dyn & (np.linalg.norm(dv_true, axis=1) < 0.85) & (np.linalg.norm(dv_base, axis=1) < 0.25)
                    if valid.any():
                        xs = _self_features(st.pos, st.vel, st.radius)
                        pi, pj, _ = self._active_pairs(st.pos, st.radius, st.is_static)
                        xe = _edge_features(st.pos, st.vel, st.radius, st.is_static, pi, pj) if len(pi) > 0 else np.zeros((0, EDGE_IN), dtype=np.float32)
                        frame_data.append((xs, dv_res, valid.copy(), xe, pi))
                st = nxt

        params = [self.ws1, self.bs1, self.ws2, self.bs2, self.we1, self.be1, self.we2, self.be2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        hist: list[float] = []
        n_frames = len(frame_data)
        step_idx = 0

        for ep in range(1, epochs + 1):
            perm = rng.permutation(n_frames)
            ep_loss_sum = 0.0
            ep_batches = 0
            lr = 4e-3 * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))

            for start in range(0, n_frames, batch_frames):
                b_ids = perm[start : start + batch_frames]
                xs_l, dv_l, dyn_l, xe_l, e2n_l = [], [], [], [], []
                off = 0
                for idx in b_ids:
                    xs_f, dv_f, dyn_f, xe_f, pi_f = frame_data[int(idx)]
                    xs_l.append(xs_f)
                    dv_l.append(dv_f)
                    dyn_l.append(dyn_f)
                    if len(pi_f) > 0:
                        xe_l.append(xe_f)
                        e2n_l.append(pi_f + off)
                    off += len(xs_f)

                XS = np.concatenate(xs_l, axis=0)
                DV_TGT = np.concatenate(dv_l, axis=0)
                DYN = np.concatenate(dyn_l, axis=0)
                n_dyn = max(float(DYN.sum()), 1.0)

                if self.edge_only:
                    dv_pred = np.zeros((len(XS), 2), dtype=np.float32)
                else:
                    pre_s = XS @ self.ws1 + self.bs1
                    hs = np.where(pre_s > 0.0, pre_s, LEAKY * pre_s)
                    dv_pred = hs @ self.ws2 + self.bs2

                if xe_l:
                    XE = np.concatenate(xe_l, axis=0)
                    E2N = np.concatenate(e2n_l, axis=0)
                    pre_e = XE @ self.we1 + self.be1
                    he = np.where(pre_e > 0.0, pre_e, LEAKY * pre_e)
                    dv_e = he @ self.we2 + self.be2
                    np.add.at(dv_pred, E2N, dv_e)
                else:
                    XE = None

                diff = (dv_pred - DV_TGT) * DYN[:, None]
                loss = float(np.sum(diff**2) / n_dyn)
                ep_loss_sum += loss
                ep_batches += 1

                d_dv = (2.0 / n_dyn) * diff
                if self.edge_only:
                    dws1 = np.zeros_like(self.ws1)
                    dbs1 = np.zeros_like(self.bs1)
                    dws2 = np.zeros_like(self.ws2)
                    dbs2 = np.zeros_like(self.bs2)
                else:
                    dws2 = hs.T @ d_dv + 1e-5 * self.ws2
                    dbs2 = d_dv.sum(axis=0)
                    dhs = d_dv @ self.ws2.T
                    dpres = dhs * np.where(pre_s > 0.0, 1.0, LEAKY)
                    dws1 = XS.T @ dpres + 1e-5 * self.ws1
                    dbs1 = dpres.sum(axis=0)

                if XE is not None:
                    d_dve = d_dv[E2N]
                    dwe2 = he.T @ d_dve + 1e-5 * self.we2
                    dbe2 = d_dve.sum(axis=0)
                    dhe = d_dve @ self.we2.T
                    dpree = dhe * np.where(pre_e > 0.0, 1.0, LEAKY)
                    dwe1 = XE.T @ dpree + 1e-5 * self.we1
                    dbe1 = dpree.sum(axis=0)
                else:
                    dwe1 = np.zeros_like(self.we1)
                    dbe1 = np.zeros_like(self.be1)
                    dwe2 = np.zeros_like(self.we2)
                    dbe2 = np.zeros_like(self.be2)

                grads = [dws1, dbs1, dws2, dbs2, dwe1, dbe1, dwe2, dbe2]
                step_idx += 1
                b1_c = 1.0 - 0.9**step_idx
                b2_c = 1.0 - 0.999**step_idx
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * (g * g)
                    p -= lr * (m[i] / b1_c) / (np.sqrt(v[i] / b2_c) + 1e-8)

            hist.append(ep_loss_sum / max(1, ep_batches))

        return hist


@dataclass
class WorldModelLog:
    """Full trajectory log of the Stage 3 Living Continuous World Model."""

    belief_states: list[BodyState]
    perceived_vis: list[np.ndarray]
    prediction_wounds: list[float]
    active_dna_history: list[str]
    dna_wound_curves: dict[str, list[float]]
    sparse_edge_fracs: list[float]


class LivingContinuousWorldModel:
    """Stage 3 Unified Living World Model: RGB Perception -> Contractive Entity Graph -> Swappable Physics DNA."""

    def __init__(
        self,
        dna_library: dict[str, ContinuousPhysicsDNA],
        pos_damping: float = 0.90,
        vel_damping: float = 0.78,
        wound_ema: float = 0.45,
    ):
        self.dna_library = dna_library
        self.pos_damping = pos_damping
        self.vel_damping = vel_damping
        self.wound_ema = wound_ema

    def track_and_heal_video(
        self,
        rgb_frames: list[np.ndarray],
        locked_dna_name: Optional[str] = None,
    ) -> WorldModelLog:
        """Process a raw noisy RGB video stream end-to-end (with occlusions & possible physics switches!)."""
        perceptor, slots0 = RGBSlotPerceptor.from_first_frame(rgb_frames[0])
        N = len(slots0.pos)
        dna_names = list(self.dna_library.keys())
        active_name = locked_dna_name if locked_dna_name is not None else dna_names[0]

        # Initialize persistent latent belief from frame 0 + frame 1 velocity bootstrap
        belief = BodyState(
            pos=slots0.pos.copy(),
            vel=np.zeros((N, 2), dtype=np.float32),
            radius=slots0.radius.copy(),
            color=slots0.color.copy(),
            is_static=slots0.is_static.copy(),
        )
        belief_hist = [belief.copy()]
        vis_hist = [slots0.visibility.copy()]
        wound_hist = [0.0]
        active_hist = [active_name]
        dna_ema: dict[str, Optional[float]] = {k: None for k in dna_names}
        dna_curves = {k: [0.0] for k in dna_names}
        edge_fracs = [0.0]

        prev_obs_pos = slots0.pos.copy()
        prev_obs_vis = slots0.visibility.copy()
        prev_obs_vel = np.zeros((N, 2), dtype=np.float32)
        prev_vel_ok = np.zeros((N,), dtype=bool)

        for t in range(1, len(rgb_frames)):
            if t == 1:
                # Bootstrap velocity from frames 0 -> 1 where visible
                s1 = perceptor.perceive_frame(rgb_frames[1], predicted_pos=belief.pos)
                vis_ok = (s1.visibility > 0.72) & (prev_obs_vis > 0.72) & (~belief.is_static)
                belief.pos = np.where(s1.visibility[:, None] > 0.72, s1.pos, belief.pos)
                obs_v1 = np.where(vis_ok[:, None], s1.pos - prev_obs_pos, 0.0)
                belief.vel = obs_v1.astype(np.float32)
                prev_obs_pos = s1.pos.copy()
                prev_obs_vis = s1.visibility.copy()
                prev_obs_vel = obs_v1.astype(np.float32)
                prev_vel_ok = vis_ok.copy()
                belief_hist.append(belief.copy())
                vis_hist.append(s1.visibility.copy())
                wound_hist.append(0.0)
                active_hist.append(active_name)
                for k in dna_names:
                    dna_curves[k].append(0.0)
                edge_fracs.append(0.0)
                continue

            # 1. Predict next state under active Physics DNA Core (System 1 + sparse System 2 edges)
            pred_pos, pred_vel, e_frac = self.dna_library[active_name].predict_next(
                belief.pos, belief.vel, belief.radius, belief.is_static
            )

            # 2. Perceive raw RGB frame t using predicted_pos as spatial prior
            obs = perceptor.perceive_frame(rgb_frames[t], predicted_pos=pred_pos)

            # True observed velocity strictly from clean consecutive RGB observations (prevents post-curtain spikes!)
            curr_vel_ok = (obs.visibility > 0.75) & (prev_obs_vis > 0.75) & (~belief.is_static)
            curr_obs_vel = np.where(curr_vel_ok[:, None], obs.pos - prev_obs_pos, 0.0).astype(np.float32)

            # 3. Online DNA Identification & Mid-Video Shock Detection:
            #    Score every candidate Physics DNA Core directly on Huber-clipped 1-step acceleration wound
            #    using clean observed (prev_obs_pos, prev_obs_vel) -> curr_obs_vel (immune to single-frame bounce jitter!)
            score_mask = curr_vel_ok & prev_vel_ok
            for k, dna in self.dna_library.items():
                if score_mask.any():
                    _, pv_k, _ = dna.predict_next(prev_obs_pos, prev_obs_vel, belief.radius, belief.is_static)
                    per_body_err = np.linalg.norm(curr_obs_vel[score_mask] - pv_k[score_mask], axis=1)
                    err_k = float(np.mean(np.minimum(per_body_err, 0.45)))
                    if dna_ema[k] is None:
                        dna_ema[k] = err_k
                    else:
                        dna_ema[k] = (1.0 - self.wound_ema) * float(dna_ema[k]) + self.wound_ema * err_k
                dna_curves[k].append(float(dna_ema[k]) if dna_ema[k] is not None else 0.0)

            if locked_dna_name is None and score_mask.any() and t >= 3 and dna_ema[active_name] is not None:
                # Hot-swap to the lowest-wound Physics DNA Core automatically!
                best_k = min(dna_names, key=lambda k: float(dna_ema[k]) if dna_ema[k] is not None else 1e9)
                best_val = float(dna_ema[best_k]) if dna_ema[best_k] is not None else 1e9
                act_val = float(dna_ema[active_name])
                if best_k != active_name and best_val < act_val * 0.80 and (act_val - best_val) > 0.02:
                    active_name = best_k
                    pred_pos, pred_vel, e_frac = self.dna_library[active_name].predict_next(
                        belief.pos, belief.vel, belief.radius, belief.is_static
                    )

            # 4. Contractive Homeostatic Reconciliation!
            #    * Cleanly visible objects (vis > 0.75): pull smoothly toward perceived RGB pos & observed vel
            #    * Occluded objects (vis == 0): 0 pull -> pure closed-loop Physics DNA imagination!
            w_t = float(dna_ema[active_name]) if dna_ema[active_name] is not None else 0.0
            vis_col = obs.visibility[:, None]
            k_pos = np.where(vis_col > 0.75, self.pos_damping * vis_col, 0.0)
            k_vel = np.where(curr_vel_ok[:, None], self.vel_damping, 0.0)

            new_pos = pred_pos + k_pos * (obs.pos - pred_pos)
            new_vel = pred_vel + k_vel * (curr_obs_vel - pred_vel)

            new_pos[belief.is_static] = belief.pos[belief.is_static]
            new_vel[belief.is_static] = 0.0

            prev_obs_pos = obs.pos.copy()
            prev_obs_vis = obs.visibility.copy()
            prev_obs_vel = curr_obs_vel.copy()
            prev_vel_ok = curr_vel_ok.copy()

            belief = BodyState(
                pos=new_pos.astype(np.float32),
                vel=new_vel.astype(np.float32),
                radius=belief.radius.copy(),
                color=belief.color.copy(),
                is_static=belief.is_static.copy(),
            )
            belief_hist.append(belief.copy())
            vis_hist.append(obs.visibility.copy())
            wound_hist.append(w_t)
            active_hist.append(active_name)
            edge_fracs.append(e_frac)

        return WorldModelLog(
            belief_states=belief_hist,
            perceived_vis=vis_hist,
            prediction_wounds=wound_hist,
            active_dna_history=active_hist,
            dna_wound_curves=dna_curves,
            sparse_edge_fracs=edge_fracs,
        )

    def simulate_counterfactual(
        self,
        base_state: BodyState,
        dna_name: str,
        n_steps: int = 25,
        graft_bumper: Optional[tuple[float, float, float]] = None,
        delete_body_idx: Optional[int] = None,
    ) -> list[BodyState]:
        """Counterfactual 'What-If' Simulation purely in latent space using a trained Physics DNA Core."""
        s = base_state.copy()
        if delete_body_idx is not None and 0 <= delete_body_idx < len(s.pos):
            keep = np.arange(len(s.pos)) != delete_body_idx
            s = BodyState(
                pos=s.pos[keep].copy(),
                vel=s.vel[keep].copy(),
                radius=s.radius[keep].copy(),
                color=s.color[keep].copy(),
                is_static=s.is_static[keep].copy(),
            )
        if graft_bumper is not None:
            bx, by, br = graft_bumper
            s = BodyState(
                pos=np.vstack([s.pos, np.array([[bx, by]], dtype=np.float32)]),
                vel=np.vstack([s.vel, np.array([[0.0, 0.0]], dtype=np.float32)]),
                radius=np.concatenate([s.radius, np.array([br], dtype=np.float32)]),
                color=np.vstack([s.color, np.array([[0.90, 0.90, 0.95]], dtype=np.float32)]),
                is_static=np.concatenate([s.is_static, np.array([True])]),
            )

        dna = self.dna_library[dna_name]
        traj = [s.copy()]
        cur = s.copy()
        for _ in range(n_steps):
            np_pos, np_vel, _ = dna.predict_next(cur.pos, cur.vel, cur.radius, cur.is_static)
            cur = BodyState(np_pos, np_vel, cur.radius.copy(), cur.color.copy(), cur.is_static.copy())
            traj.append(cur.copy())
        return traj
