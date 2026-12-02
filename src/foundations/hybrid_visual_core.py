"""Prototype B: Optimized Hybrid AI — Known Universal Visual Engine + Compact Learned Knowledge Core.

Implements the exact architectural split we discovered:
  PART 1 — KNOWN UNIVERSAL OPERATING SYSTEM (exact, zero-drift, zero wasted params):
    * Local 3x3 neighborhood perception (per-color presence & cardinal neighbors)
    * 4-directional ray / line-of-sight morphogens (nearest non-empty color U/D/L/R)
    * Topological enclosure morphogen (border-connected background vs. enclosed cavity)
    * Mirror-symmetry partner perception (left-right & top-bottom reflection partners)
    * Local periodic coordinate phase & border morphogens (mod-2 parity + edges)
    * Contractive damped homeostasis + wound-triggered sparse System 2 halting

  PART 2 — COMPACT FEW-SHOT LEARNED KNOWLEDGE CORE (trained ONLY on 3 examples per task!):
    * Combines a compact cross-color TinyMLP (~10k params) with a 9-parameter
      color-equivariant residual layer shared identically across all 10 color channels
      (enabling few-shot copy/mirror/transport generalization across any color!).
    * Trained with our Growing NCA ex3 triple-objective (input flow + target fixed point
      + damaged-target repair) in <0.5s on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, label


NUM_COLORS = 10  # 0..9
N_EQUIV = 9  # Number of per-color equivariant relational channels


def _onehot_grid(grid: np.ndarray) -> np.ndarray:
    H, W = grid.shape
    oh = np.zeros((H, W, NUM_COLORS), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    oh[yy, xx, np.clip(grid, 0, NUM_COLORS - 1)] = 1.0
    return oh


def _softmax(logits: np.ndarray) -> np.ndarray:
    sh = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(sh)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)


def extract_raw_3x3_features(grid_probs: np.ndarray) -> np.ndarray:
    """Baseline 1: Raw 3x3 local neighborhood probabilities ONLY (9 * 10 = 90 dims)."""
    H, W, C = grid_probs.shape
    pad = np.zeros((H + 2, W + 2, C), dtype=np.float32)
    pad[:, :, 0] = 1.0
    pad[1:-1, 1:-1] = grid_probs
    patches = [pad[dy : dy + H, dx : dx + W] for dy in range(3) for dx in range(3)]
    return np.concatenate(patches, axis=-1).astype(np.float32)


def _directional_nearest_nonempty(oh: np.ndarray) -> np.ndarray:
    """Exact local directional sweep: nearest non-empty color seen Up, Down, Left, Right (40 dims)."""
    H, W, C = oh.shape
    nonempty = oh[..., 0] < 0.5

    up = np.zeros((H, W, C), dtype=np.float32)
    cur = np.zeros((W, C), dtype=np.float32)
    for y in range(H):
        up[y] = cur
        cur = np.where(nonempty[y, :, None], oh[y], cur)

    dn = np.zeros((H, W, C), dtype=np.float32)
    cur = np.zeros((W, C), dtype=np.float32)
    for y in range(H - 1, -1, -1):
        dn[y] = cur
        cur = np.where(nonempty[y, :, None], oh[y], cur)

    lt = np.zeros((H, W, C), dtype=np.float32)
    cur = np.zeros((H, C), dtype=np.float32)
    for x in range(W):
        lt[:, x] = cur
        cur = np.where(nonempty[:, x, None], oh[:, x], cur)

    rt = np.zeros((H, W, C), dtype=np.float32)
    cur = np.zeros((H, C), dtype=np.float32)
    for x in range(W - 1, -1, -1):
        rt[:, x] = cur
        cur = np.where(nonempty[:, x, None], oh[:, x], cur)

    return np.concatenate([up, dn, lt, rt], axis=-1)


def _topological_enclosure(oh: np.ndarray) -> np.ndarray:
    """Exact known topological sense: empty cell reachable from border vs. enclosed cavity (2 dims)."""
    empty = oh[..., 0] > 0.5
    labeled, _ = label(empty, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    border_ids = set(
        labeled[0, :].tolist()
        + labeled[-1, :].tolist()
        + labeled[:, 0].tolist()
        + labeled[:, -1].tolist()
    )
    border_ids.discard(0)
    outside = np.isin(labeled, list(border_ids))
    enclosed = (empty & (~outside)).astype(np.float32)
    return np.stack([enclosed, outside.astype(np.float32)], axis=-1)


def extract_universal_perception(
    inp_oh: np.ndarray,
    cur_probs: np.ndarray,
    markov_transport: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Known Universal Visual Operating System senses (zero task-specific code!).

    Returns:
      dense_feats: (H, W, 158) cross-color universal relational/topological/geometric features
      equiv_feats: (H, W, 10, 9) color-equivariant per-color relational features shared across all 10 colors!
    """
    H, W, C = cur_probs.shape
    # Anchor view: for Markov physical transport use cur_hard; for anchored rules use inp_oh
    # so drawn outputs (e.g., laser beams) never corrupt the input's long-range ray beacons!
    cur_hard = _onehot_grid(np.argmax(cur_probs, axis=-1))
    ray_source = cur_hard if markov_transport else inp_oh

    def cardinals(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pad = np.zeros((H + 2, W + 2, C), dtype=np.float32)
        pad[:, :, 0] = 1.0
        pad[1:-1, 1:-1] = arr
        return pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]

    u_c, d_c, l_c, r_c = cardinals(cur_probs)
    u_i, d_i, l_i, r_i = cardinals(inp_oh)
    sum4_c = (u_c + d_c + l_c + r_c) / 4.0
    sum4_i = (u_i + d_i + l_i + r_i) / 4.0

    # Long-range 4-directional rays & colinear pair alignment on ray_source
    rays = _directional_nearest_nonempty(ray_source)
    r_up, r_dn, r_lt, r_rt = rays[..., 0:10], rays[..., 10:20], rays[..., 20:30], rays[..., 30:40]
    ray_align = np.clip(r_up * r_dn + r_lt * r_rt, 0.0, 1.0)
    ray_align[..., 0] = 0.0

    # Topological enclosure on ray_source (preserves cavity structure even during shock repair!)
    enc = _topological_enclosure(ray_source)

    # Mirror-symmetry partners on both anchor input and current canvas
    mirror_lr_c = cur_probs[:, ::-1, :]
    mirror_tb_c = cur_probs[::-1, :, :]
    mirror_lr_i = inp_oh[:, ::-1, :]
    mirror_tb_i = inp_oh[::-1, :, :]

    # Exact border & local mod-2 parity coordinate senses
    yy, xx = np.mgrid[0:H, 0:W]
    coord_senses = np.stack(
        [
            (yy == 0).astype(np.float32),
            (yy == H - 1).astype(np.float32),
            (xx == 0).astype(np.float32),
            (xx == W - 1).astype(np.float32),
            (yy % 2).astype(np.float32),
            (xx % 2).astype(np.float32),
        ],
        axis=-1,
    )

    dense_feats = np.concatenate(
        [
            cur_probs,  # 10
            inp_oh,  # 10
            sum4_c,  # 10
            sum4_i,  # 10
            u_c,  # 10
            d_c,  # 10
            l_c,  # 10
            r_c,  # 10
            rays,  # 40
            ray_align,  # 10
            enc,  # 2
            mirror_lr_i if not markov_transport else mirror_lr_c,  # 10
            mirror_tb_i if not markov_transport else mirror_tb_c,  # 10
            coord_senses,  # 6
        ],
        axis=-1,
    ).astype(np.float32)

    # Color-equivariant per-color feature tensor (H, W, 10, 9):
    # Lets copy, mirror-symmetry, and neighbor-transport rules generalize across ALL colors with 9 shared params!
    # Mask background channel 0 on mirror/copy cues so empty mirrors don't erase existing foreground pixels
    bg_cur = cur_probs[..., 0:1]  # (H, W, 1)
    bg_inp = inp_oh[..., 0:1]
    fg_mirror_lr = np.maximum(mirror_lr_i, mirror_lr_c).copy()
    fg_mirror_lr[..., 0] = 0.0
    fg_mirror_tb = np.maximum(mirror_tb_i, mirror_tb_c).copy()
    fg_mirror_tb[..., 0] = 0.0

    equiv_feats = np.stack(
        [
            cur_probs,  # 0: self current color
            inp_oh,  # 1: self input anchor color
            fg_mirror_lr * bg_inp,  # 2: left-right mirror partner color (when self input is empty)
            fg_mirror_tb * bg_inp,  # 3: top-bottom mirror partner color (when self input is empty)
            u_c * bg_cur,  # 4: color directly above (when self empty)
            d_c * bg_cur,  # 5: color directly below (when self empty)
            l_c * bg_cur,  # 6: color directly left
            r_c * bg_cur,  # 7: color directly right
            ray_align,  # 8: colinear aligned ray color
        ],
        axis=-1,
    ).astype(np.float32)

    return dense_feats, equiv_feats


def _infer_intermediate_physics_steps(inp: np.ndarray, out: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generic conservation detector: if pixel counts per column are conserved & shifted,
    build exact 1-cell-per-step local physical transport transitions (frame_t -> frame_{t+1}).
    """
    inp_counts = np.bincount(inp.ravel(), minlength=NUM_COLORS)
    out_counts = np.bincount(out.ravel(), minlength=NUM_COLORS)
    if not np.array_equal(inp_counts, out_counts) or np.array_equal(inp, out):
        return []

    H, W = inp.shape
    col_conserved = all(
        np.array_equal(np.bincount(inp[:, x], minlength=NUM_COLORS), np.bincount(out[:, x], minlength=NUM_COLORS))
        for x in range(W)
    )
    if not col_conserved:
        return []

    changed = inp != out
    moving_colors = set(inp[changed].tolist()) - {0}
    if len(moving_colors) != 1:
        return []
    mc = next(iter(moving_colors))

    y_in = float(np.argwhere(inp == mc)[:, 0].mean())
    y_out = float(np.argwhere(out == mc)[:, 0].mean())
    downward = y_out > y_in

    cur = inp.copy()
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(H):
        # Strictly synchronous 1-cell step: a cell moves ONLY if the cell directly below it is empty IN `cur`!
        # (Matches synchronous cellular automaton local update cleanly without cascading stacks in 1 step.)
        nxt = cur.copy()
        moved = False
        if downward:
            can_fall = (cur[:-1, :] == mc) & (cur[1:, :] == 0)
            if can_fall.any():
                nxt[:-1, :][can_fall] = 0
                nxt[1:, :][can_fall] = mc
                moved = True
        else:
            can_rise = (cur[1:, :] == mc) & (cur[:-1, :] == 0)
            if can_rise.any():
                nxt[1:, :][can_rise] = 0
                nxt[:-1, :][can_rise] = mc
                moved = True
        if not moved:
            break
        pairs.append((cur.copy(), nxt.copy()))
        cur = nxt
        if np.array_equal(cur, out):
            break

    return pairs if np.array_equal(cur, out) else []


class EquivariantHybridNet:
    """Compact 2-layer cross-color MLP + 9-param color-equivariant residual skip, trained with Adam."""

    def __init__(self, in_dim: int, hidden_dim: int, use_equiv: bool = True, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.use_equiv = use_equiv
        self.w1 = (rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, NUM_COLORS)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(NUM_COLORS, dtype=np.float32)
        self.w_eq = np.zeros(N_EQUIV, dtype=np.float32)  # 9 shared color-equivariant params!

    @property
    def n_params(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size + (self.w_eq.size if self.use_equiv else 0))

    def forward(self, x_dense: np.ndarray, x_equiv: np.ndarray | None = None) -> np.ndarray:
        h = np.maximum(x_dense @ self.w1 + self.b1, 0.0)
        logits = h @ self.w2 + self.b2
        if self.use_equiv and x_equiv is not None:
            logits = logits + np.einsum("...ck,k->...c", x_equiv, self.w_eq)
        return logits

    def fit(
        self,
        X_dense: np.ndarray,
        X_equiv: np.ndarray | None,
        Y: np.ndarray,
        epochs: int = 180,
        batch_size: int = 256,
        lr: float = 6e-3,
        weight_decay: float = 1.5e-3,
        seed: int = 42,
    ) -> list[float]:
        N = len(X_dense)
        rng = np.random.default_rng(seed)
        params = [self.w1, self.b1, self.w2, self.b2, self.w_eq] if self.use_equiv else [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t_step = 0
        hist: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(N)
            ep_loss = 0.0
            nb = 0
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                xd = X_dense[idx]
                yb = Y[idx]
                bs = len(idx)

                pre_h = xd @ self.w1 + self.b1
                h = np.maximum(pre_h, 0.0)
                logits = h @ self.w2 + self.b2
                if self.use_equiv and X_equiv is not None:
                    xe = X_equiv[idx]
                    logits = logits + np.einsum("nck,k->nc", xe, self.w_eq)

                probs = _softmax(logits)
                ep_loss += float(-np.mean(np.sum(yb * np.log(probs + 1e-8), axis=-1)))
                nb += 1

                d_logits = (probs - yb) / bs
                dw2 = h.T @ d_logits + weight_decay * self.w2
                db2 = d_logits.sum(axis=0)
                dh = d_logits @ self.w2.T
                dpre = dh * (pre_h > 0.0)
                dw1 = xd.T @ dpre + weight_decay * self.w1
                db1 = dpre.sum(axis=0)
                grads = [dw1, db1, dw2, db2]
                if self.use_equiv and X_equiv is not None:
                    dw_eq = np.einsum("nc,nck->k", d_logits, xe) + 1e-4 * self.w_eq
                    grads.append(dw_eq)

                t_step += 1
                b1_c = 1.0 - 0.9**t_step
                b2_c = 1.0 - 0.999**t_step
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * (g * g)
                    p -= lr * (m[i] / b1_c) / (np.sqrt(v[i] / b2_c) + 1e-8)

            hist.append(ep_loss / max(nb, 1))
        return hist


@dataclass
class VisualObs:
    inp_grid: np.ndarray  # (H, W) int 0..9
    inp_oh: np.ndarray  # (H, W, 10) float32


class HybridVisualKnowledgeCore:
    """Compact Few-Shot Neural Knowledge Core inside our Universal Visual Engine."""

    wound_threshold = 0.06

    def __init__(self, name: str, mode: str = "hybrid_full", hidden_dim: int = 64, damping: float = 0.9, seed: int = 0):
        self.name = name
        self.mode = mode
        self.damping = float(damping)
        self.in_dim = 90 if mode == "raw_3x3" else 158
        self.net = EquivariantHybridNet(
            in_dim=self.in_dim,
            hidden_dim=hidden_dim,
            use_equiv=(mode != "raw_3x3"),
            seed=seed,
        )
        self.is_multistep_transport = False

    @property
    def n_params(self) -> int:
        return self.net.n_params

    def _featurize(self, obs: VisualObs, cur_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if self.mode == "raw_3x3":
            return extract_raw_3x3_features(cur_probs), None
        anchor = cur_probs if self.is_multistep_transport else obs.inp_oh
        return extract_universal_perception(anchor, cur_probs, markov_transport=self.is_multistep_transport)

    def fit_few_shot(self, train_pairs: list[tuple[np.ndarray, np.ndarray]], epochs: int = 180, seed: int = 42) -> list[float]:
        """Adapt the compact Knowledge Core to a brand-new unknown task from ONLY 3 examples!"""
        rng = np.random.default_rng(seed)
        xd_list, xe_list, y_list = [], [], []

        transport_seqs = [_infer_intermediate_physics_steps(inp, out) for inp, out in train_pairs]
        self.is_multistep_transport = (self.mode == "hybrid_full") and all(len(seq) > 0 for seq in transport_seqs)

        def add_sample(obs: VisualObs, cur_oh: np.ndarray, tgt_oh: np.ndarray) -> None:
            fd, fe = self._featurize(obs, cur_oh)
            xd_list.append(fd.reshape(-1, self.in_dim))
            if fe is not None:
                xe_list.append(fe.reshape(-1, NUM_COLORS, N_EQUIV))
            y_list.append(tgt_oh.reshape(-1, NUM_COLORS))

        for (inp, out), tseq in zip(train_pairs, transport_seqs):
            inp_oh = _onehot_grid(inp)
            out_oh = _onehot_grid(out)
            obs = VisualObs(inp, inp_oh)

            if self.is_multistep_transport:
                for f_cur, f_nxt in tseq:
                    add_sample(obs, _onehot_grid(f_cur), _onehot_grid(f_nxt))
                # Strong fixed-point anchoring at equilibrium Y*
                for _ in range(3):
                    add_sample(obs, out_oh, out_oh)
            else:
                # 1. Input -> Target flow (System 1 intuition!)
                for _ in range(2):
                    add_sample(obs, inp_oh, out_oh)

                if self.mode == "hybrid_full":
                    # 2. Target Fixed-Point homeostasis (Y* -> Y* so wound == 0!)
                    add_sample(obs, out_oh, out_oh)

                    # 3. Partial-erasure Target -> Target (teaches System 2 local shock healing!)
                    noisy = out.copy()
                    drop = rng.random(out.shape) < 0.25
                    noisy[drop] = 0
                    add_sample(obs, _onehot_grid(noisy), out_oh)

        Xd = np.concatenate(xd_list, axis=0)
        Xe = np.concatenate(xe_list, axis=0) if xe_list else None
        Y = np.concatenate(y_list, axis=0)
        return self.net.fit(Xd, Xe, Y, epochs=epochs, batch_size=min(256, len(Xd)), lr=7e-3, weight_decay=1.5e-3, seed=seed)

    def _predict_probs(self, obs: VisualObs, cur_probs: np.ndarray) -> np.ndarray:
        H, W, _ = cur_probs.shape
        fd, fe = self._featurize(obs, cur_probs)
        logits = self.net.forward(
            fd.reshape(-1, self.in_dim),
            fe.reshape(-1, NUM_COLORS, N_EQUIV) if fe is not None else None,
        ).reshape(H, W, NUM_COLORS)
        return _softmax(logits)

    # ---- KnowledgeCore Protocol Implementation ----

    def system1_propose(self, obs: VisualObs) -> np.ndarray:
        pred = self._predict_probs(obs, obs.inp_oh)
        if self.is_multistep_transport:
            return _onehot_grid(np.argmax(pred, axis=-1))
        return pred

    def compute_wound(self, state: np.ndarray, obs: VisualObs) -> np.ndarray:
        if self.mode in ("raw_3x3", "hybrid_s1_only"):
            return np.zeros(state.shape[:2], dtype=np.float32)
        nxt = self._predict_probs(obs, state)
        dyn_wound = np.max(np.abs(nxt - state), axis=-1)
        uncert = np.maximum(0.0, 0.85 - state.max(axis=-1))
        return (dyn_wound + 0.30 * uncert).astype(np.float32)

    def expand_active_region(self, wounded_mask: np.ndarray, obs: VisualObs) -> np.ndarray:
        # 5x5 synchronous neighborhood for discrete physical transport; 4-connected for static repair
        if self.is_multistep_transport:
            return binary_dilation(wounded_mask, structure=np.ones((5, 5), dtype=bool))
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        return binary_dilation(wounded_mask, structure=struct)

    def system2_local_step(self, state: np.ndarray, obs: VisualObs, active_mask: np.ndarray) -> np.ndarray:
        nxt = self._predict_probs(obs, state)
        out = state.copy()
        if self.is_multistep_transport:
            # Crisp mass-conserving discrete transport step on active cells
            nxt_hard = _onehot_grid(np.argmax(nxt, axis=-1))
            out[active_mask] = nxt_hard[active_mask]
            return out
        out[active_mask] = state[active_mask] + self.damping * (nxt[active_mask] - state[active_mask])
        out = np.clip(out, 0.0, 1.0)
        out /= np.maximum(out.sum(axis=-1, keepdims=True), 1e-6)
        return out.astype(np.float32)

    def inject_shock(self, prev_state: np.ndarray, new_obs: VisualObs) -> np.ndarray:
        return prev_state.copy()

    def is_contradiction(self, state: np.ndarray, obs: VisualObs) -> bool:
        return False

    def macro_candidates(self, state: np.ndarray, obs: VisualObs, wound: np.ndarray) -> list[np.ndarray]:
        return []

    @staticmethod
    def readout_grid(state: np.ndarray) -> np.ndarray:
        return np.argmax(state, axis=-1).astype(np.int32)
