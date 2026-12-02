"""Fully Learned Contractive System-2 Core for 2D Maze World Modeling.

ZERO hand-coded Bellman equations, ZERO hand-coded `min` operator, ZERO hand-coded
step/hazard costs, ZERO hand-coded wound formula!

Synthesizes the exact laws we extracted from Growing NCA:
  - Explicit negative self-damping contraction: Δs = γ * (f_θ(nbrs, obs) - s)
      -> Guaranteed J_id = -diag(γ) < 0 and rock-solid long-horizon persistence!
  - Isotropic shared-edge LeakyReLU encoder + degree-invariant masked max-pooling
      over non-wall neighbors -> zero dead neurons, zero wall-count contamination,
      zero upper distance ceiling!
  - Trained with unrolled BPTT + persistent sample pool + live wall-shock augmentation.

Ablation:
  - contractive=True  (ex3 law): explicit -γs contraction + masked isotropic edge pooling + pool/shocks.
  - contractive=False (ex1 baseline): unconstrained residual Δs = f_θ(s, nbrs), short rollout, no pool/shocks.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import binary_dilation

from src.foundations.core_maze import MazeWorld, MazeWorldKnowledgeCore, V_INF, exact_dijkstra, generate_maze_world


C_STATE = 4
VAL_SCALE = 32.0
V_WALL_NORM = V_INF / VAL_SCALE  # 2.0
LEAKY = 0.2


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _gather_4_edges(state: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """Gather 4 cardinal neighbor vectors [s_q, is_wall_q] -> (B, H, W, 4, C+1)."""
    B, H, W, C = state.shape
    pad_s = np.zeros((B, H + 2, W + 2, C), dtype=np.float32)
    pad_s[:, :, :, 0] = V_WALL_NORM
    pad_s[:, 1:-1, 1:-1, :] = state

    pad_w = np.ones((B, H + 2, W + 2, 1), dtype=np.float32)
    pad_w[:, 1:-1, 1:-1, 0] = walls.astype(np.float32)

    nbr_s = np.stack(
        [pad_s[:, :-2, 1:-1], pad_s[:, 2:, 1:-1], pad_s[:, 1:-1, :-2], pad_s[:, 1:-1, 2:]],
        axis=3,
    )
    nbr_w = np.stack(
        [pad_w[:, :-2, 1:-1], pad_w[:, 2:, 1:-1], pad_w[:, 1:-1, :-2], pad_w[:, 1:-1, 2:]],
        axis=3,
    )
    return np.concatenate([nbr_s, nbr_w], axis=-1).astype(np.float32)


def _scatter_4_edges_grad(d_edges: np.ndarray, C: int) -> np.ndarray:
    """Exact adjoint of _gather_4_edges w.r.t. state (B, H, W, C)."""
    B, H, W, _, _ = d_edges.shape
    d_pad = np.zeros((B, H + 2, W + 2, C), dtype=np.float32)
    d_pad[:, :-2, 1:-1] += d_edges[:, :, :, 0, :C]
    d_pad[:, 2:, 1:-1] += d_edges[:, :, :, 1, :C]
    d_pad[:, 1:-1, :-2] += d_edges[:, :, :, 2, :C]
    d_pad[:, 1:-1, 2:] += d_edges[:, :, :, 3, :C]
    return d_pad[:, 1:-1, 1:-1]


class LearnedMazeS2Core:
    """End-to-end trained contractive isotropic System-2 NCA for 2D Maze World Models."""

    name = "learned_s2_maze"
    wound_threshold = 0.005  # Purely learned ||Δs_val|| threshold (no Bellman formula!)

    def __init__(
        self,
        edge_dim: int = 32,
        hidden_dim: int = 48,
        contractive: bool = True,
        s1_core: Optional[MazeWorldKnowledgeCore] = None,
        seed: int = 0,
    ):
        self.contractive = contractive
        self.s1_core = s1_core
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        rng = np.random.default_rng(seed)
        self.we = (rng.standard_normal((C_STATE + 1, edge_dim)) * np.sqrt(2.0 / (C_STATE + 1))).astype(np.float32)
        self.be = rng.uniform(-0.5, 0.5, size=edge_dim).astype(np.float32)

        # ex3: degree-invariant masked max_pool(edge_dim) + [is_hazard, is_goal]
        # ex1: unmasked max+mean+obs+self
        self.node_in = (edge_dim + 2) if contractive else (2 * edge_dim + 2 + C_STATE)
        self.w1 = (rng.standard_normal((self.node_in, hidden_dim)) * np.sqrt(2.0 / self.node_in)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, C_STATE)) * (0.2 / np.sqrt(hidden_dim))).astype(np.float32)
        self.b2 = np.zeros(C_STATE, dtype=np.float32)
        self.alpha = np.full(C_STATE, 1.8, dtype=np.float32)  # init gamma ~ 0.86

    @property
    def n_params(self) -> int:
        extra = self.alpha.size if self.contractive else 0
        return int(self.we.size + self.be.size + self.w1.size + self.b1.size + self.w2.size + self.b2.size + extra)

    @property
    def gamma(self) -> np.ndarray:
        return _sigmoid(self.alpha).astype(np.float32)

    @staticmethod
    def _clamp_anchors(state: np.ndarray, walls: np.ndarray, goal_mask: np.ndarray) -> np.ndarray:
        out = state.copy()
        if walls.any():
            out[walls, 0] = V_WALL_NORM
            out[walls, 1:] = 0.0
        if goal_mask.any():
            out[goal_mask, 0] = 0.0
            out[goal_mask, 1:] = 1.0
        return out

    def _forward_raw(
        self,
        state: np.ndarray,
        walls: np.ndarray,
        hazards: np.ndarray,
        goal_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        B, H, W, C = state.shape
        edges = _gather_4_edges(state, walls)
        edges_flat = edges.reshape(-1, C_STATE + 1)
        pre_e = (edges_flat @ self.we + self.be).reshape(B, H, W, 4, self.edge_dim)
        # LeakyReLU keeps negative-slope neurons strictly linear across [0, inf) -> zero ceiling!
        h_e = np.where(pre_e > 0.0, pre_e, LEAKY * pre_e)

        obs_f = np.stack([hazards.astype(np.float32), goal_mask.astype(np.float32)], axis=-1)
        if self.contractive:
            nbr_is_wall = edges[..., C_STATE : C_STATE + 1] > 0.5
            all_wall = np.all(nbr_is_wall, axis=3, keepdims=True)
            mask_out = nbr_is_wall & (~all_wall)
            h_e_masked = np.where(mask_out, -1e9, h_e)
            e_argmax = np.argmax(h_e_masked, axis=3)
            h_max = np.take_along_axis(h_e, e_argmax[:, :, :, None, :], axis=3)[:, :, :, 0, :]
            h_max = np.where(all_wall[:, :, :, 0, :], 0.0, h_max)
            node_x = np.concatenate([h_max, obs_f], axis=-1)
        else:
            e_argmax = np.argmax(h_e, axis=3)
            h_max = np.take_along_axis(h_e, e_argmax[:, :, :, None, :], axis=3)[:, :, :, 0, :]
            h_mean = h_e.mean(axis=3)
            node_x = np.concatenate([h_max, h_mean, obs_f, state], axis=-1)
            all_wall = None

        node_x_flat = node_x.reshape(-1, self.node_in)
        pre_h = node_x_flat @ self.w1 + self.b1
        h = np.where(pre_h > 0.0, pre_h, LEAKY * pre_h)
        raw = (h @ self.w2 + self.b2).reshape(B, H, W, C)
        cache = {
            "edges_flat": edges_flat,
            "pre_e": pre_e,
            "e_argmax": e_argmax,
            "all_wall": all_wall,
            "node_x_flat": node_x_flat,
            "pre_h": pre_h,
            "h": h,
            "raw": raw,
        }
        return raw, cache

    def _step_batch(
        self,
        state: np.ndarray,
        walls: np.ndarray,
        hazards: np.ndarray,
        goal_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        raw, cache = self._forward_raw(state, walls, hazards, goal_mask)
        free_mask = (~walls) & (~goal_mask)
        if self.contractive:
            g = self.gamma
            ds = g * (raw - state)
        else:
            g = None
            ds = raw
        next_s = np.clip(state + ds * free_mask[..., None].astype(np.float32), -3.0, V_WALL_NORM + 0.5)
        next_s = self._clamp_anchors(next_s, walls, goal_mask)
        cache["state"] = state
        cache["free_mask"] = free_mask
        cache["gamma"] = g
        return next_s, cache

    def _bptt_step(
        self,
        worlds: list[MazeWorld],
        init_states: np.ndarray,
        gt_vals: np.ndarray,
        unroll_steps: int,
        steady_reg: float = 0.01,
    ) -> tuple[float, list[np.ndarray], np.ndarray]:
        B = len(worlds)
        H, W = worlds[0].shape
        walls = np.stack([w.walls for w in worlds], axis=0)
        hazards = np.stack([w.hazards for w in worlds], axis=0)
        goal_mask = np.zeros((B, H, W), dtype=bool)
        for i, w in enumerate(worlds):
            goal_mask[i, w.goal[0], w.goal[1]] = True
        free_mask = (~walls) & (~goal_mask) & (gt_vals < V_WALL_NORM - 0.05)
        n_free = max(float(free_mask.sum()), 1.0)

        s = self._clamp_anchors(init_states, walls, goal_mask)
        caches = []
        for _ in range(unroll_steps):
            s, c = self._step_batch(s, walls, hazards, goal_mask)
            caches.append(c)

        diff = (s[..., 0] - gt_vals) * free_mask
        loss = float(np.sum(diff**2) / n_free)
        d_s = np.zeros_like(s)
        d_s[..., 0] = (2.0 / n_free) * diff

        dwe = np.zeros_like(self.we)
        dbe = np.zeros_like(self.be)
        dw1 = np.zeros_like(self.w1)
        db1 = np.zeros_like(self.b1)
        dw2 = np.zeros_like(self.w2)
        db2 = np.zeros_like(self.b2)
        dalpha = np.zeros_like(self.alpha)

        b_idx = np.arange(B)[:, None, None, None]
        y_idx = np.arange(H)[None, :, None, None]
        x_idx = np.arange(W)[None, None, :, None]
        e_idx = np.arange(self.edge_dim)[None, None, None, :]

        for step_idx in reversed(range(unroll_steps)):
            c = caches[step_idx]
            fm = c["free_mask"][..., None].astype(np.float32)
            if step_idx == unroll_steps - 1 and steady_reg > 0.0:
                ds_last = (c["gamma"] * (c["raw"] - c["state"]) if self.contractive else c["raw"]) * fm
                d_s = d_s + (2.0 * steady_reg / (n_free * C_STATE)) * ds_last

            d_ds = d_s * fm
            if self.contractive:
                g = c["gamma"]
                d_raw = d_ds * g
                d_state_direct = d_s - d_ds * g
                dg = np.sum(d_ds * (c["raw"] - c["state"]), axis=(0, 1, 2))
                dalpha += dg * g * (1.0 - g)
            else:
                d_raw = d_ds
                d_state_direct = d_s

            d_raw_flat = d_raw.reshape(-1, C_STATE)
            dw2 += c["h"].T @ d_raw_flat
            db2 += d_raw_flat.sum(axis=0)
            dh = d_raw_flat @ self.w2.T
            dpre_h = dh * np.where(c["pre_h"] > 0.0, 1.0, LEAKY)
            dw1 += c["node_x_flat"].T @ dpre_h
            db1 += dpre_h.sum(axis=0)
            d_nx = (dpre_h @ self.w1.T).reshape(B, H, W, self.node_in)

            d_hmax = d_nx[..., : self.edge_dim]
            if self.contractive:
                d_hmax = np.where(c["all_wall"][:, :, :, 0, :], 0.0, d_hmax)
                d_he = np.zeros((B, H, W, 4, self.edge_dim), dtype=np.float32)
                np.add.at(d_he, (b_idx, y_idx, x_idx, c["e_argmax"], e_idx), d_hmax)
            else:
                d_hmean = d_nx[..., self.edge_dim : 2 * self.edge_dim]
                d_he = np.broadcast_to(d_hmean[:, :, :, None, :] / 4.0, (B, H, W, 4, self.edge_dim)).copy()
                np.add.at(d_he, (b_idx, y_idx, x_idx, c["e_argmax"], e_idx), d_hmax)

            d_pree = (d_he * np.where(c["pre_e"] > 0.0, 1.0, LEAKY)).reshape(-1, self.edge_dim)
            dwe += c["edges_flat"].T @ d_pree
            dbe += d_pree.sum(axis=0)
            d_edges = (d_pree @ self.we.T).reshape(B, H, W, 4, C_STATE + 1)

            d_s_prev = d_state_direct + _scatter_4_edges_grad(d_edges, C_STATE)
            if not self.contractive:
                d_s_prev = d_s_prev + d_nx[..., 2 * self.edge_dim + 2 :]
            d_s = d_s_prev * fm

        grads = [dwe, dbe, dw1, db1, dw2, db2, dalpha] if self.contractive else [dwe, dbe, dw1, db1, dw2, db2]
        gnorm = float(np.sqrt(sum(float(np.sum(g**2)) for g in grads)))
        if gnorm > 2.5:
            scale = 2.5 / (gnorm + 1e-8)
            grads = [g * scale for g in grads]
        return loss, grads, s

    def train(
        self,
        n_iters: int = 280,
        batch_size: int = 16,
        size: int = 16,
        use_pool_and_shocks: bool = True,
        lr: float = 5e-3,
        seed: int = 42,
    ) -> list[float]:
        """Train contractive isotropic System-2 core via unrolled BPTT (+ pool & shocks)."""
        rng = np.random.default_rng(seed)
        n_bank = 160
        diffs = ["easy", "medium", "hard"]
        world_bank = [generate_maze_world(size=size, difficulty=diffs[i % 3], rng=rng) for i in range(n_bank)]
        gt_bank = [exact_dijkstra(w) / VAL_SCALE for w in world_bank]

        pool_size = 64
        pool_worlds, pool_gts, pool_states = [], [], []

        def make_fresh_init(w: MazeWorld, gt: np.ndarray) -> np.ndarray:
            s0 = np.zeros((size, size, C_STATE), dtype=np.float32)
            r = rng.random()
            if r < 0.50 and use_pool_and_shocks:
                # Near-equilibrium perturbation: makes the local contraction fixed point razor-sharp!
                s0[..., 0] = np.clip(gt + rng.normal(0.0, 0.06, gt.shape).astype(np.float32), 0.0, V_WALL_NORM)
            elif r < 0.78 and self.s1_core is not None and self.s1_core.trained:
                s0[..., 0] = self.s1_core.system1_propose(w) / VAL_SCALE
            else:
                s0[..., 0] = V_WALL_NORM * 0.95
            return s0

        for i in range(pool_size):
            idx = i % n_bank
            pool_worlds.append(world_bank[idx].copy())
            pool_gts.append(gt_bank[idx].copy())
            pool_states.append(make_fresh_init(world_bank[idx], gt_bank[idx]))

        params = (
            [self.we, self.be, self.w1, self.b1, self.w2, self.b2, self.alpha]
            if self.contractive
            else [self.we, self.be, self.w1, self.b1, self.w2, self.b2]
        )
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        history: list[float] = []

        for it in range(1, n_iters + 1):
            if use_pool_and_shocks:
                p_idx = rng.choice(pool_size, size=batch_size, replace=False)
                b_worlds, b_gts, b_states = [], [], []
                for j, pi in enumerate(p_idx):
                    if j < batch_size // 2:
                        bi = int(rng.integers(n_bank))
                        w = world_bank[bi].copy()
                        gt = gt_bank[bi].copy()
                        st = make_fresh_init(w, gt)
                    elif j < (3 * batch_size) // 4:
                        w = pool_worlds[pi].copy()
                        st = pool_states[pi].copy()
                        iy, ix = int(rng.integers(2, size - 2)), int(rng.integers(2, size - 2))
                        if (iy, ix) != w.goal and (iy, ix) != w.start:
                            w.walls[iy, ix] = not w.walls[iy, ix]
                            if not w.walls[iy, ix]:
                                st[iy, ix, 0] = V_WALL_NORM
                        gt = exact_dijkstra(w) / VAL_SCALE
                    else:
                        w = pool_worlds[pi].copy()
                        gt = pool_gts[pi].copy()
                        st = pool_states[pi].copy()
                    b_worlds.append(w)
                    b_gts.append(gt)
                    b_states.append(st)
                init_batch = np.stack(b_states, axis=0)
                gt_batch = np.stack(b_gts, axis=0)
                unroll = int(rng.integers(2, 5)) if (it % 3 == 0) else int(rng.integers(10, 18))
            else:
                b_idx = rng.choice(n_bank, size=batch_size, replace=False)
                b_worlds = [world_bank[i].copy() for i in b_idx]
                gt_batch = np.stack([gt_bank[i] for i in b_idx], axis=0)
                init_batch = np.stack([make_fresh_init(w, g) for w, g in zip(b_worlds, gt_batch)], axis=0)
                unroll = 12

            loss, grads, final_batch = self._bptt_step(
                b_worlds, init_batch, gt_batch, unroll_steps=unroll, steady_reg=0.01 if use_pool_and_shocks else 0.0
            )
            history.append(loss)

            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * it / n_iters)))
            b1_c = 1.0 - 0.9**it
            b2_c = 1.0 - 0.999**it
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * (g * g)
                p -= cur_lr * (m[i] / b1_c) / (np.sqrt(v[i] / b2_c) + 1e-8)

            if use_pool_and_shocks:
                for pi, w, gt, st in zip(p_idx, b_worlds, gt_batch, final_batch):
                    pool_worlds[pi] = w
                    pool_gts[pi] = gt
                    pool_states[pi] = st.copy()

        return history

    # ---- KnowledgeCore Protocol Implementation ----

    def _single_ds(self, state: np.ndarray, obs: MazeWorld) -> np.ndarray:
        H, W = obs.shape
        goal_mask = np.zeros((1, H, W), dtype=bool)
        goal_mask[0, obs.goal[0], obs.goal[1]] = True
        raw, _ = self._forward_raw(state[None, ...], obs.walls[None, ...], obs.hazards[None, ...], goal_mask)
        free = (~obs.walls) & (~goal_mask[0])
        ds = (self.gamma * (raw[0] - state) if self.contractive else raw[0]) * free[..., None].astype(np.float32)
        return ds

    def system1_propose(self, obs: MazeWorld) -> np.ndarray:
        H, W = obs.shape
        s = np.zeros((H, W, C_STATE), dtype=np.float32)
        if self.s1_core is not None and self.s1_core.trained:
            s[..., 0] = self.s1_core.system1_propose(obs) / VAL_SCALE
        else:
            s[..., 0] = V_WALL_NORM * 0.95
        s[obs.walls, 0] = V_WALL_NORM
        s[obs.walls, 1:] = 0.0
        s[obs.goal[0], obs.goal[1], 0] = 0.0
        s[obs.goal[0], obs.goal[1], 1:] = 1.0
        return s

    def compute_wound(self, state: np.ndarray, obs: MazeWorld) -> np.ndarray:
        return np.abs(self._single_ds(state, obs)[..., 0]).astype(np.float32)

    def expand_active_region(self, wounded_mask: np.ndarray, obs: MazeWorld) -> np.ndarray:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        active = binary_dilation(wounded_mask, structure=struct) & (~obs.walls)
        active[obs.goal] = False
        return active

    def system2_local_step(self, state: np.ndarray, obs: MazeWorld, active_mask: np.ndarray) -> np.ndarray:
        ds = self._single_ds(state, obs)
        out = state.copy()
        out[active_mask] = np.clip(state[active_mask] + ds[active_mask], -3.0, V_WALL_NORM + 0.5)
        out[obs.walls, 0] = V_WALL_NORM
        out[obs.walls, 1:] = 0.0
        out[obs.goal[0], obs.goal[1], 0] = 0.0
        out[obs.goal[0], obs.goal[1], 1:] = 1.0
        return out

    def inject_shock(self, prev_state: np.ndarray, new_obs: MazeWorld) -> np.ndarray:
        out = prev_state.copy()
        was_wall = prev_state[..., 0] >= V_WALL_NORM - 0.05
        newly_opened = was_wall & (~new_obs.walls)
        out[newly_opened, 0] = V_WALL_NORM
        out[newly_opened, 1:] = 0.0
        out[new_obs.walls, 0] = V_WALL_NORM
        out[new_obs.walls, 1:] = 0.0
        out[new_obs.goal[0], new_obs.goal[1], 0] = 0.0
        out[new_obs.goal[0], new_obs.goal[1], 1:] = 1.0
        return out

    def is_contradiction(self, state: np.ndarray, obs: MazeWorld) -> bool:
        return False

    def macro_candidates(self, state: np.ndarray, obs: MazeWorld, wound: np.ndarray) -> list[np.ndarray]:
        return []

    def readout_value(self, state: np.ndarray) -> np.ndarray:
        return (state[..., 0] * VAL_SCALE).astype(np.float32)

    def estimate_local_jacobian_max_eig(self, state: np.ndarray, obs: MazeWorld) -> float:
        if self.contractive:
            return float(-np.min(self.gamma))
        H, W = obs.shape
        goal_mask = np.zeros((1, H, W), dtype=bool)
        goal_mask[0, obs.goal[0], obs.goal[1]] = True
        _, cache = self._forward_raw(state[None, ...], obs.walls[None, ...], obs.hazards[None, ...], goal_mask)
        free = ((~obs.walls) & (~goal_mask[0])).ravel()
        mean_act = np.where(cache["pre_h"][free] > 0.0, 1.0, LEAKY).mean(axis=0)
        w1_self = self.w1[2 * self.edge_dim + 2 :]
        J_id = (self.w2.T * mean_act[None, :]) @ w1_self.T
        return float(np.linalg.eigvals(J_id).real.max())
