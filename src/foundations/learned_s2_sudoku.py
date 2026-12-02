"""Fully Learned Contractive System-2 Core for 9x9 Sudoku Logic Reasoning.

ZERO hand-coded Sudoku constraint elimination, ZERO hand-coded hidden-single rule,
ZERO hand-coded conflict checker inside System 2! The neural network learns
row/column/box inhibition, multi-step constraint propagation, and live corruption
repair purely from (clues, solution) data via unrolled BPTT + pool + shock training.

Supports ablation:
  - contractive=True  (ex3 law): Δs = γ * (f_θ(peer_perc) - s), excluding self s_{r,c}
      -> Mathematically guaranteed negative-diagonal Jacobian J_id = -diag(γ) < 0!
  - contractive=False (ex1 baseline): Δs = f_θ(s_{r,c}, peer_perc) unconstrained residual.

Cell State (C = 12 channels):
  ch 0..8  : Digit logits/beliefs for digits 1..9
  ch 9..11 : 3 unconstrained learned hidden morphogen channels
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.foundations.core_sudoku import (
    PEER_MASKS,
    SudokuKnowledgeCore,
    SudokuPuzzle,
    generate_solved_board,
    is_valid_solution,
)


C_SUD = 12  # 9 digits + 3 hidden morphogens


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    sh = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(sh)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)


# Precompute 3x3 box flat indices for fast vectorized sum/max & exact adjoint
_BOX_CELLS = []
for _br in range(0, 9, 3):
    for _bc in range(0, 9, 3):
        _BOX_CELLS.append([(r, c) for r in range(_br, _br + 3) for c in range(_bc, _bc + 3)])


def _peer_sum_and_max(a: np.ndarray) -> tuple[np.ndarray, dict]:
    """Compute strictly peer-only (excluding self) row/col/box sums and maxes for batch (B, 9, 9, C).

    Returns features of shape (B, 9, 9, 6*C) and cache for exact adjoint backprop.
    """
    B, _, _, C = a.shape
    # 1. Row sum & max excluding self
    row_sum = (a.sum(axis=2, keepdims=True) - a) / 3.0
    # Top-2 trick for exact peer max excluding self along axis=2 (cols)
    a_r = a  # (B, 9, 9, C)
    idx_top1_r = np.argmax(a_r, axis=2)  # (B, 9, C)
    max1_r = np.take_along_axis(a_r, idx_top1_r[:, :, None, :], axis=2)  # (B, 9, 1, C)
    masked_r = a_r.copy()
    np.put_along_axis(masked_r, idx_top1_r[:, :, None, :], -1e9, axis=2)
    idx_top2_r = np.argmax(masked_r, axis=2)
    max2_r = np.take_along_axis(a_r, idx_top2_r[:, :, None, :], axis=2)
    c_grid = np.arange(9)[None, None, :, None]
    use_second_r = c_grid == idx_top1_r[:, :, None, :]
    row_max = np.where(use_second_r, max2_r, max1_r)
    row_argmax = np.where(use_second_r, idx_top2_r[:, :, None, :], idx_top1_r[:, :, None, :])

    # 2. Col sum & max excluding self along axis=1 (rows)
    col_sum = (a.sum(axis=1, keepdims=True) - a) / 3.0
    idx_top1_c = np.argmax(a, axis=1)  # (B, 9, C)
    max1_c = np.take_along_axis(a, idx_top1_c[:, None, :, :], axis=1)
    masked_c = a.copy()
    np.put_along_axis(masked_c, idx_top1_c[:, None, :, :], -1e9, axis=1)
    idx_top2_c = np.argmax(masked_c, axis=1)
    max2_c = np.take_along_axis(a, idx_top2_c[:, None, :, :], axis=1)
    r_grid = np.arange(9)[None, :, None, None]
    use_second_c = r_grid == idx_top1_c[:, None, :, :]
    col_max = np.where(use_second_c, max2_c, max1_c)
    col_argmax = np.where(use_second_c, idx_top2_c[:, None, :, :], idx_top1_c[:, None, :, :])

    # 3. 3x3 Box sum & max excluding self (reshape to (B, 3, 3, 3, 3, C) -> (B, 3, 3, 9, C))
    ab = a.reshape(B, 3, 3, 3, 3, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 3, 3, 9, C)
    box_sum_b = (ab.sum(axis=3, keepdims=True) - ab) / 3.0
    idx_top1_b = np.argmax(ab, axis=3)  # (B, 3, 3, C)
    max1_b = np.take_along_axis(ab, idx_top1_b[:, :, :, None, :], axis=3)
    masked_b = ab.copy()
    np.put_along_axis(masked_b, idx_top1_b[:, :, :, None, :], -1e9, axis=3)
    idx_top2_b = np.argmax(masked_b, axis=3)
    max2_b = np.take_along_axis(ab, idx_top2_b[:, :, :, None, :], axis=3)
    k_grid = np.arange(9)[None, None, None, :, None]
    use_second_b = k_grid == idx_top1_b[:, :, :, None, :]
    box_max_b = np.where(use_second_b, max2_b, max1_b)
    box_argmax_b = np.where(use_second_b, idx_top2_b[:, :, :, None, :], idx_top1_b[:, :, :, None, :])

    box_sum = box_sum_b.reshape(B, 3, 3, 3, 3, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 9, 9, C)
    box_max = box_max_b.reshape(B, 3, 3, 3, 3, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 9, 9, C)

    feats = np.concatenate([row_sum, col_sum, box_sum, row_max, col_max, box_max], axis=-1).astype(np.float32)
    cache = {"row_argmax": row_argmax, "col_argmax": col_argmax, "box_argmax_b": box_argmax_b}
    return feats, cache


def _peer_sum_and_max_backward(d_feats: np.ndarray, cache: dict, C: int) -> np.ndarray:
    """Exact adjoint of _peer_sum_and_max w.r.t. a (B, 9, 9, C)."""
    B = d_feats.shape[0]
    d_rs = d_feats[..., 0 * C : 1 * C]
    d_cs = d_feats[..., 1 * C : 2 * C]
    d_bs = d_feats[..., 2 * C : 3 * C]
    d_rm = d_feats[..., 3 * C : 4 * C]
    d_cm = d_feats[..., 4 * C : 5 * C]
    d_bm = d_feats[..., 5 * C : 6 * C]

    d_a = np.zeros((B, 9, 9, C), dtype=np.float32)

    # Row & col sum adjoints (symmetric!)
    d_a += (d_rs.sum(axis=2, keepdims=True) - d_rs) / 3.0
    d_a += (d_cs.sum(axis=1, keepdims=True) - d_cs) / 3.0

    # Box sum adjoint
    d_bs_b = d_bs.reshape(B, 3, 3, 3, 3, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 3, 3, 9, C)
    d_bs_in = (d_bs_b.sum(axis=3, keepdims=True) - d_bs_b) / 3.0
    d_a += d_bs_in.reshape(B, 3, 3, 3, 3, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 9, 9, C)

    # Row max adjoint: scatter d_rm along axis=2 into cache["row_argmax"]
    b_idx = np.arange(B)[:, None, None, None]
    r_idx = np.arange(9)[None, :, None, None]
    c_idx = np.arange(9)[None, None, :, None]
    ch_idx = np.arange(C)[None, None, None, :]
    np.add.at(d_a, (b_idx, r_idx, cache["row_argmax"], ch_idx), d_rm)
    np.add.at(d_a, (b_idx, cache["col_argmax"], c_idx, ch_idx), d_cm)

    # Box max adjoint
    d_bm_b = d_bm.reshape(B, 3, 3, 3, 3, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 3, 3, 9, C)
    d_bm_in = np.zeros_like(d_bm_b)
    b5 = np.arange(B)[:, None, None, None, None]
    br5 = np.arange(3)[None, :, None, None, None]
    bc5 = np.arange(3)[None, None, :, None, None]
    ch5 = np.arange(C)[None, None, None, None, :]
    np.add.at(d_bm_in, (b5, br5, bc5, cache["box_argmax_b"], ch5), d_bm_b)
    d_a += d_bm_in.reshape(B, 3, 3, 3, 3, C).transpose(0, 1, 3, 2, 4, 5).reshape(B, 9, 9, C)
    return d_a


class LearnedSudokuS2Core:
    """End-to-end trained local System-2 neural core for 9x9 Sudoku (ZERO hand-coded logic)."""

    name = "learned_s2_sudoku"
    wound_threshold = 0.12  # Threshold on learned ||Δs|| (zero hand-coded rule checker!)

    def __init__(
        self,
        hidden_dim: int = 96,
        contractive: bool = True,
        s1_core: Optional[SudokuKnowledgeCore] = None,
        seed: int = 0,
    ):
        self.contractive = contractive
        self.s1_core = s1_core
        self.hidden_dim = hidden_dim
        # Peer features = 6 * C_SUD = 72; unconstrained appends self (C_SUD = 12) -> 84
        self.in_dim = 6 * C_SUD if contractive else 7 * C_SUD
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((self.in_dim, hidden_dim)) * np.sqrt(2.0 / self.in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, C_SUD)) * (0.2 / np.sqrt(hidden_dim))).astype(np.float32)
        self.b2 = np.zeros(C_SUD, dtype=np.float32)
        self.alpha = np.full(C_SUD, 1.0, dtype=np.float32)  # init gamma ~ 0.73

    @property
    def n_params(self) -> int:
        extra = self.alpha.size if self.contractive else 0
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size + extra)

    @property
    def gamma(self) -> np.ndarray:
        return _sigmoid(self.alpha).astype(np.float32)

    @staticmethod
    def _clamp_clues(state: np.ndarray, clues: np.ndarray) -> np.ndarray:
        """Clamp clue cells to crisp digit logits (+4 on true digit, -4 elsewhere, +1 hidden)."""
        out = state.copy()
        clue_mask = clues > 0
        if clue_mask.any():
            b_idx, r_idx, c_idx = np.where(clue_mask)
            out[b_idx, r_idx, c_idx, :9] = -4.0
            out[b_idx, r_idx, c_idx, clues[b_idx, r_idx, c_idx] - 1] = 4.0
            out[b_idx, r_idx, c_idx, 9:] = 1.0
        return out

    def _step_batch(self, state: np.ndarray, clues: np.ndarray) -> tuple[np.ndarray, dict]:
        B = state.shape[0]
        a = _sigmoid(state)  # bounded (0, 1) communication signals
        peer_f, p_cache = _peer_sum_and_max(a)
        x = peer_f if self.contractive else np.concatenate([peer_f, a], axis=-1)
        x_flat = x.reshape(-1, self.in_dim)
        pre_h = x_flat @ self.w1 + self.b1
        h = np.maximum(pre_h, 0.0)
        raw = (h @ self.w2 + self.b2).reshape(B, 9, 9, C_SUD)

        free = (clues == 0)[..., None].astype(np.float32)
        if self.contractive:
            g = self.gamma
            ds = g * (raw - state)
        else:
            g = None
            ds = raw

        next_s = np.clip(state + ds * free, -6.0, 6.0)
        next_s = self._clamp_clues(next_s, clues)
        cache = {
            "state": state,
            "a": a,
            "p_cache": p_cache,
            "x_flat": x_flat,
            "pre_h": pre_h,
            "h": h,
            "raw": raw,
            "free": free,
            "gamma": g,
        }
        return next_s, cache

    def _bptt_step(
        self,
        clues: np.ndarray,
        solutions: np.ndarray,
        init_states: np.ndarray,
        unroll_steps: int,
        steady_reg: float = 0.01,
    ) -> tuple[float, list[np.ndarray], np.ndarray]:
        B = clues.shape[0]
        free = (clues == 0)
        n_free = max(float(free.sum()), 1.0)
        s = self._clamp_clues(init_states, clues)

        caches = []
        for _ in range(unroll_steps):
            s, c = self._step_batch(s, clues)
            caches.append(c)

        # Cross-entropy loss on digit channels 0..8 across all non-clue cells
        logits = s[..., :9]
        probs = _softmax(logits)
        onehot = np.zeros((B, 9, 9, 9), dtype=np.float32)
        b_i, r_i, c_i = np.meshgrid(np.arange(B), np.arange(9), np.arange(9), indexing="ij")
        onehot[b_i, r_i, c_i, solutions - 1] = 1.0

        ce = -np.sum(onehot * np.log(probs + 1e-8), axis=-1) * free
        loss = float(ce.sum() / n_free)

        d_s = np.zeros_like(s)
        d_s[..., :9] = ((probs - onehot) * free[..., None]) / n_free

        dw1 = np.zeros_like(self.w1)
        db1 = np.zeros_like(self.b1)
        dw2 = np.zeros_like(self.w2)
        db2 = np.zeros_like(self.b2)
        dalpha = np.zeros_like(self.alpha)

        for step_idx in reversed(range(unroll_steps)):
            c = caches[step_idx]
            fm = c["free"]
            if step_idx == unroll_steps - 1 and steady_reg > 0.0:
                ds_last = (c["gamma"] * (c["raw"] - c["state"]) if self.contractive else c["raw"]) * fm
                d_s = d_s + (2.0 * steady_reg / (n_free * C_SUD)) * ds_last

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

            d_raw_flat = d_raw.reshape(-1, C_SUD)
            dw2 += c["h"].T @ d_raw_flat
            db2 += d_raw_flat.sum(axis=0)
            dh = d_raw_flat @ self.w2.T
            dpre = dh * (c["pre_h"] > 0.0)
            dw1 += c["x_flat"].T @ dpre
            db1 += dpre.sum(axis=0)
            dx = (dpre @ self.w1.T).reshape(B, 9, 9, self.in_dim)

            d_a = _peer_sum_and_max_backward(dx[..., : 6 * C_SUD], c["p_cache"], C_SUD)
            if not self.contractive:
                d_a = d_a + dx[..., 6 * C_SUD :]
            a = c["a"]
            d_s_prev = d_state_direct + d_a * a * (1.0 - a)
            d_s = d_s_prev * fm

        grads = [dw1, db1, dw2, db2, dalpha] if self.contractive else [dw1, db1, dw2, db2]
        gnorm = float(np.sqrt(sum(float(np.sum(g**2)) for g in grads)))
        if gnorm > 3.0:
            scale = 3.0 / (gnorm + 1e-8)
            grads = [g * scale for g in grads]
        return loss, grads, s

    def train(
        self,
        n_iters: int = 320,
        batch_size: int = 24,
        use_pool_and_shocks: bool = True,
        lr: float = 5e-3,
        seed: int = 42,
    ) -> list[float]:
        """Train learned Sudoku System-2 core via unrolled BPTT (+ pool & corruption shocks)."""
        rng = np.random.default_rng(seed)

        def sample_puzzle_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            sol = generate_solved_board(rng)
            n_clues = int(rng.integers(36, 72))
            clues = np.zeros((9, 9), dtype=np.int32)
            idx = rng.choice(81, size=n_clues, replace=False)
            clues.ravel()[idx] = sol.ravel()[idx]
            s0 = np.zeros((9, 9, C_SUD), dtype=np.float32)
            return clues, sol, s0

        pool_size = 96
        pool_clues, pool_sols, pool_states = [], [], []
        for _ in range(pool_size):
            cl, so, st = sample_puzzle_pair()
            pool_clues.append(cl)
            pool_sols.append(so)
            pool_states.append(st)

        params = [self.w1, self.b1, self.w2, self.b2, self.alpha] if self.contractive else [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        history: list[float] = []

        for it in range(1, n_iters + 1):
            if use_pool_and_shocks:
                p_idx = rng.choice(pool_size, size=batch_size, replace=False)
                b_cl, b_so, b_st = [], [], []
                for j, pi in enumerate(p_idx):
                    if j < batch_size // 2:
                        cl, so, st = sample_puzzle_pair()
                    elif j < (3 * batch_size) // 4:
                        # Corruption shock: inject 3-6 wrong digits + erasures onto a solved/pooled board!
                        cl = pool_clues[pi].copy()
                        so = pool_sols[pi].copy()
                        st = pool_states[pi].copy()
                        non_cl = np.argwhere(cl == 0)
                        if len(non_cl) >= 6:
                            pick = non_cl[rng.choice(len(non_cl), size=6, replace=False)]
                            for r, c in pick[:3]:
                                wrong = (int(so[r, c]) + int(rng.integers(0, 8))) % 9
                                st[r, c, :9] = -3.0
                                st[r, c, wrong] = 3.0
                            for r, c in pick[3:]:
                                st[r, c, :] = 0.0
                    else:
                        cl = pool_clues[pi].copy()
                        so = pool_sols[pi].copy()
                        st = pool_states[pi].copy()
                    b_cl.append(cl)
                    b_so.append(so)
                    b_st.append(st)
                clues_b = np.stack(b_cl, axis=0)
                sols_b = np.stack(b_so, axis=0)
                init_b = np.stack(b_st, axis=0)
                unroll = int(rng.integers(5, 10))
            else:
                pairs = [sample_puzzle_pair() for _ in range(batch_size)]
                clues_b = np.stack([p[0] for p in pairs], axis=0)
                sols_b = np.stack([p[1] for p in pairs], axis=0)
                init_b = np.stack([p[2] for p in pairs], axis=0)
                unroll = 6

            loss, grads, final_b = self._bptt_step(
                clues_b, sols_b, init_b, unroll_steps=unroll, steady_reg=0.015 if use_pool_and_shocks else 0.0
            )
            history.append(loss)

            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * it / n_iters)))
            b1_c = 1.0 - 0.9**it
            b2_c = 1.0 - 0.999**it
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * (g * g)
                p -= cur_lr * (m[i] / b1_c) / (np.sqrt(v[i] / b2_c) + 1e-8)

            if use_pool_and_shocks:
                for pi, cl, so, st in zip(p_idx, clues_b, sols_b, final_b):
                    pool_clues[pi] = cl
                    pool_sols[pi] = so
                    pool_states[pi] = st.copy()

        return history

    # ---- KnowledgeCore Protocol Implementation (ZERO hand-coded Sudoku rules!) ----

    def _single_ds(self, state: np.ndarray, obs: SudokuPuzzle) -> np.ndarray:
        s_b = state[None, ...]
        cl_b = obs.clues[None, ...]
        a = _sigmoid(s_b)
        peer_f, _ = _peer_sum_and_max(a)
        x = peer_f if self.contractive else np.concatenate([peer_f, a], axis=-1)
        pre_h = x.reshape(81, self.in_dim) @ self.w1 + self.b1
        h = np.maximum(pre_h, 0.0)
        raw = (h @ self.w2 + self.b2).reshape(9, 9, C_SUD)
        free = (obs.clues == 0)[..., None].astype(np.float32)
        ds = (self.gamma * (raw - state) if self.contractive else raw) * free
        return ds

    def system1_propose(self, obs: SudokuPuzzle) -> np.ndarray:
        """Fast 1-step System-1 neural proposal."""
        s = np.zeros((9, 9, C_SUD), dtype=np.float32)
        s = self._clamp_clues(s[None, ...], obs.clues[None, ...])[0]
        # 1 single forward pass of our trained neural core (or attached S1 MLP)!
        ds = self._single_ds(s, obs)
        s1 = np.clip(s + ds, -6.0, 6.0)
        return self._clamp_clues(s1[None, ...], obs.clues[None, ...])[0]

    def compute_wound(self, state: np.ndarray, obs: SudokuPuzzle) -> np.ndarray:
        """PURELY LEARNED wound sensor: ||Δs_digits||_2 + uncertainty (no hard-coded rule checker!)."""
        ds = self._single_ds(state, obs)
        # Disagreement between cell's digit logits and what learned peer core predicts
        ds_norm = np.linalg.norm(ds[..., :9], axis=-1)
        # Add soft local entropy so undecided cells stay awake until settled
        probs = _softmax(state[..., :9])
        uncert = (1.0 - probs.max(axis=-1)) * (obs.clues == 0)
        return (ds_norm + 0.5 * uncert).astype(np.float32)

    def expand_active_region(self, wounded_mask: np.ndarray, obs: SudokuPuzzle) -> np.ndarray:
        """Activate wounded cells and their immediate peer neighborhoods only when needed."""
        # Keep strictly sparse: only wounded non-clue cells update!
        return wounded_mask & (obs.clues == 0)

    def system2_local_step(self, state: np.ndarray, obs: SudokuPuzzle, active_mask: np.ndarray) -> np.ndarray:
        ds = self._single_ds(state, obs)
        out = state.copy()
        out[active_mask] = np.clip(state[active_mask] + ds[active_mask], -6.0, 6.0)
        return self._clamp_clues(out[None, ...], obs.clues[None, ...])[0]

    def inject_shock(self, prev_state: np.ndarray, new_obs: SudokuPuzzle) -> np.ndarray:
        """Keep corrupted state intact — let the LEARNED neural wound detector spot and heal it!"""
        return self._clamp_clues(prev_state[None, ...], new_obs.clues[None, ...])[0]

    def is_contradiction(self, state: np.ndarray, obs: SudokuPuzzle) -> bool:
        return False

    def macro_candidates(self, state: np.ndarray, obs: SudokuPuzzle, wound: np.ndarray) -> list[np.ndarray]:
        """If pure learned S2 plateaus on a hard puzzle, graft top-2 learned digit hypotheses at tightest cell."""
        probs = _softmax(state[..., :9])
        free = obs.clues == 0
        # Pick the most uncertain / wounded non-clue cell with top-2 plausible digits
        uncert = (1.0 - probs.max(axis=-1)) * free
        if float(uncert.max()) < 0.05:
            return []
        # Tightest ambiguous cell: highest second-best probability (2-way tie!)
        part = np.sort(probs, axis=-1)
        tie_score = part[..., -2] * free
        r, c = np.unravel_index(int(np.argmax(tie_score)), (9, 9))
        top2 = np.argsort(probs[r, c])[::-1][:2]
        grafts = []
        for d in top2:
            g = state.copy()
            g[r, c, :9] = -4.0
            g[r, c, d] = 4.0
            grafts.append(g)
        return grafts

    @staticmethod
    def readout_board(state: np.ndarray) -> np.ndarray:
        return (np.argmax(state[..., :9], axis=-1) + 1).astype(np.int32)

    def estimate_local_jacobian_max_eig(self, state: np.ndarray, obs: SudokuPuzzle) -> float:
        if self.contractive:
            return float(-np.min(self.gamma))
        a = _sigmoid(state[None, ...])
        peer_f, _ = _peer_sum_and_max(a)
        x = np.concatenate([peer_f, a], axis=-1)
        pre_h = x.reshape(81, self.in_dim) @ self.w1 + self.b1
        free = (obs.clues == 0).ravel()
        mean_act = (pre_h[free] > 0).mean(axis=0)
        mean_sig_d = (a[0] * (1.0 - a[0])).reshape(81, C_SUD)[free].mean(axis=0)
        w1_self = self.w1[6 * C_SUD :]  # (12, hidden)
        J_id = ((self.w2.T * mean_act[None, :]) @ w1_self.T) * mean_sig_d[None, :]
        return float(np.linalg.eigvals(J_id).real.max())
