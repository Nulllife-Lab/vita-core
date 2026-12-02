"""Knowledge Core #2: Wound-Triggered System 1 / System 2 Symbolic Reasoner (9x9 Sudoku).

Demonstrates:
  - Compact trained System-1 Knowledge Core (TinyMLP, ~4.5k params) operating on
    strictly local relational perception: [self(9), row_peers(9), col_peers(9), box_peers(9), is_clue(1)].
  - System 1 alone produces an instant 1-step full-board guess; if all constraints
    hold (wound == 0), the engine halts in 0 System 2 steps!
  - Local Wound Sensor flags any cell that is ambiguous, empty (dead end), or
    clashes with a row/col/3x3-box peer.
  - Sparse System 2 Relaxation implements our extracted Activator-Inhibitor law:
      * Inhibitor brake (H10-like): decided peers suppress their digit across row/col/box.
      * Activator promoter (H5-like): unique remaining candidate in a house gets promoted.
  - Bottom-Up Macro-Wound Escalation: on hard puzzles where local relaxation plateaus,
    grafts a hypothesis at the tightest wounded cell ordered by the trained System-1 MLP!
  - Live Corruption / Erasure Healing: corrupting digits or erasing cells triggers
    localized wound repair back to a valid board.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.foundations.cognitive_engine import TinyMLP


# Precompute peer masks for every (r, c) cell on 9x9 grid
def _build_peer_masks() -> np.ndarray:
    peers = np.zeros((9, 9, 9, 9), dtype=bool)
    for r in range(9):
        for c in range(9):
            peers[r, c, r, :] = True
            peers[r, c, :, c] = True
            br, bc = (r // 3) * 3, (c // 3) * 3
            peers[r, c, br : br + 3, bc : bc + 3] = True
            peers[r, c, r, c] = False
    return peers


PEER_MASKS = _build_peer_masks()


@dataclass
class SudokuPuzzle:
    """9x9 Sudoku observation: clues in 0..9 (0 = empty) plus optional ground-truth solution."""

    clues: np.ndarray  # (9, 9) int in 0..9
    solution: Optional[np.ndarray] = None  # (9, 9) int in 1..9

    def copy(self) -> "SudokuPuzzle":
        return SudokuPuzzle(
            clues=self.clues.copy(),
            solution=self.solution.copy() if self.solution is not None else None,
        )


def generate_solved_board(rng: np.random.Generator) -> np.ndarray:
    """Generate a uniformly valid random 9x9 solved Sudoku via band/stack/digit symmetries."""
    base = np.array([[(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)], dtype=np.int32)
    # Shuffle digits
    digits = rng.permutation(9) + 1
    board = digits[base - 1]
    # Shuffle rows within bands and bands themselves
    row_order = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
    col_order = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
    board = board[row_order][:, col_order]
    if rng.random() < 0.5:
        board = board.T
    return board.copy()


def generate_sudoku_puzzle(difficulty: str = "medium", rng: Optional[np.random.Generator] = None) -> SudokuPuzzle:
    """Generate a 9x9 Sudoku puzzle with controlled clue density: 'easy', 'medium', or 'hard'."""
    if rng is None:
        rng = np.random.default_rng()
    sol = generate_solved_board(rng)
    # Clue counts: easy (70 clues: mostly 1-step System 1), medium (46 clues: local System 2), hard (25 clues: macro System 2)
    n_clues = {"easy": 70, "medium": 46, "hard": 25}[difficulty]
    clues = np.zeros((9, 9), dtype=np.int32)
    idx = rng.choice(81, size=n_clues, replace=False)
    clues.ravel()[idx] = sol.ravel()[idx]
    return SudokuPuzzle(clues=clues, solution=sol)


def is_valid_solution(board: np.ndarray, clues: Optional[np.ndarray] = None) -> bool:
    """Verify 9x9 Sudoku board satisfies all row, col, 3x3 box, and clue constraints."""
    if board.shape != (9, 9) or board.min() < 1 or board.max() > 9:
        return False
    if clues is not None:
        m = clues > 0
        if not np.all(board[m] == clues[m]):
            return False
    target = set(range(1, 10))
    for i in range(9):
        if set(board[i, :].tolist()) != target or set(board[:, i].tolist()) != target:
            return False
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            if set(board[br : br + 3, bc : bc + 3].ravel().tolist()) != target:
                return False
    return True


def board_from_state(state: np.ndarray) -> np.ndarray:
    """Decode crisp 1..9 digit board from (9, 9, 9) continuous belief state."""
    return (np.argmax(state, axis=-1) + 1).astype(np.int32)


def _house_peer_sums(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly local peer sums (excluding self) across each row, col, and 3x3 box."""
    row_tot = P.sum(axis=1, keepdims=True) - P
    col_tot = P.sum(axis=0, keepdims=True) - P
    box_tot = np.empty_like(P)
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            s = P[br : br + 3, bc : bc + 3].sum(axis=(0, 1), keepdims=True)
            box_tot[br : br + 3, bc : bc + 3] = s - P[br : br + 3, bc : bc + 3]
    return row_tot, col_tot, box_tot


def extract_sudoku_features(P: np.ndarray, clue_mask: np.ndarray) -> np.ndarray:
    """Local relational perception per cell: [self(9), row_peers(9), col_peers(9), box_peers(9), is_clue(1)] = 37."""
    row_p, col_p, box_p = _house_peer_sums(P)
    feats = np.concatenate(
        [P, row_p / 3.0, col_p / 3.0, box_p / 3.0, clue_mask.astype(np.float32)[..., None]],
        axis=-1,
    )
    return feats.astype(np.float32)


def _clues_to_init_belief(clues: np.ndarray) -> np.ndarray:
    """Convert clue board into initial (9, 9, 9) state: one-hot on clues, uniform 1/9 on empty."""
    P = np.full((9, 9, 9), 1.0 / 9.0, dtype=np.float32)
    for r in range(9):
        for c in range(9):
            d = int(clues[r, c])
            if d > 0:
                P[r, c] = 0.0
                P[r, c, d - 1] = 1.0
    return P


class SudokuKnowledgeCore:
    """Trained System-1 Relational Neural Core + Activator-Inhibitor System-2 Core."""

    name = "sudoku_reasoner"
    wound_threshold = 0.05

    def __init__(self, hidden_dim: int = 96, seed: int = 0):
        self.mlp = TinyMLP(in_dim=37, hidden_dim=hidden_dim, out_dim=9, seed=seed)
        self.trained = False

    @property
    def n_params(self) -> int:
        return self.mlp.n_params

    def train(self, n_boards: int = 350, epochs: int = 90, seed: int = 42) -> list[float]:
        """Train the compact System-1 Knowledge Core to predict missing digits from peer perception."""
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        for i in range(n_boards):
            sol = generate_solved_board(rng)
            # Sample across varying clue densities (from near-complete to medium)
            n_clues = int(rng.integers(32, 76))
            clues = np.zeros((9, 9), dtype=np.int32)
            idx = rng.choice(81, size=n_clues, replace=False)
            clues.ravel()[idx] = sol.ravel()[idx]

            # Build sharp clue-only one-hot tensor (0 on empty cells so peers reflect known clues)
            P_known = np.zeros((9, 9, 9), dtype=np.float32)
            for r in range(9):
                for c in range(9):
                    if clues[r, c] > 0:
                        P_known[r, c, clues[r, c] - 1] = 1.0
            feats = extract_sudoku_features(P_known, clues > 0)
            empty = clues == 0
            xs.append(feats[empty])

            onehot = np.zeros((9, 9, 9), dtype=np.float32)
            for r in range(9):
                for c in range(9):
                    onehot[r, c, sol[r, c] - 1] = 1.0
            ys.append(onehot[empty])

        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)
        hist = self.mlp.fit(X, Y, loss="ce", epochs=epochs, batch_size=512, lr=4e-3, seed=seed)
        self.trained = True
        return hist

    def _neural_probs(self, state: np.ndarray, clue_mask: np.ndarray) -> np.ndarray:
        """Evaluate trained System-1 MLP on current confident cells."""
        # Feed confident/decided cells into peer perception (matches training distribution)
        decided = (state.max(axis=-1) > 0.85) | clue_mask
        P_known = np.zeros_like(state)
        best_d = np.argmax(state, axis=-1)
        for r in range(9):
            for c in range(9):
                if decided[r, c]:
                    P_known[r, c, best_d[r, c]] = 1.0
        feats = extract_sudoku_features(P_known, clue_mask)
        logits = self.mlp.forward(feats.reshape(81, 37)).reshape(9, 9, 9)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        ex = np.exp(shifted)
        return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)

    def system1_propose(self, obs: SudokuPuzzle) -> np.ndarray:
        """Fast 1-step System 1 intuition from the trained relational MLP."""
        clue_mask = obs.clues > 0
        P0 = _clues_to_init_belief(obs.clues)
        probs = self._neural_probs(P0, clue_mask)

        # If System 1's crisp argmax already solves the ENTIRE board with 0 conflicts,
        # snap it to crisp one-hot so the engine halts in 0 System 2 steps!
        pred_board = np.where(clue_mask, obs.clues, np.argmax(probs, axis=-1) + 1)
        if is_valid_solution(pred_board, obs.clues):
            out = np.zeros((9, 9, 9), dtype=np.float32)
            for r in range(9):
                for c in range(9):
                    out[r, c, pred_board[r, c] - 1] = 1.0
            return out

        # Otherwise, keep every digit feasible (>= 0.04 > 0.02) while preserving System-1's
        # soft prior (max <= 0.85 < 0.90) so wrong hunches never lock as axioms in System 2!
        out = 0.45 * probs + 0.55 * (1.0 / 9.0)
        out = out / np.maximum(out.sum(axis=-1, keepdims=True), 1e-6)
        for r in range(9):
            for c in range(9):
                if clue_mask[r, c]:
                    out[r, c] = 0.0
                    out[r, c, obs.clues[r, c] - 1] = 1.0
        return out.astype(np.float32)

    @staticmethod
    def _decided_onehot(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Identify crisp decided cells (max prob > 0.90 and single dominant digit)."""
        max_p = state.max(axis=-1)
        is_decided = max_p > 0.90
        oh = np.zeros_like(state)
        best_d = np.argmax(state, axis=-1)
        ys, xs = np.where(is_decided)
        oh[ys, xs, best_d[ys, xs]] = 1.0
        return is_decided, oh

    def compute_wound(self, state: np.ndarray, obs: SudokuPuzzle) -> np.ndarray:
        """Local wound map: ambiguity + peer conflict + dead-end (zero feasible digits)."""
        is_decided, oh = self._decided_onehot(state)
        row_d, col_d, box_d = _house_peer_sums(oh)
        peer_any = np.clip(row_d + col_d + box_d, 0.0, 1.0)

        # 1. Ambiguity wound: undecided cells (1 - max_prob)
        max_p = state.max(axis=-1)
        amb_wound = np.where(is_decided, 0.0, 1.0 - max_p)

        # 2. Conflict wound: decided cell clashes with a decided peer on the same digit
        conflict_wound = np.sum(oh * peer_any, axis=-1) * 2.0

        # 3. Dead-end wound: cell has lost all probability mass (contradiction!)
        mass = state.sum(axis=-1)
        dead_wound = np.where(mass < 0.1, 3.0, 0.0)

        return (amb_wound + conflict_wound + dead_wound).astype(np.float32)

    def expand_active_region(self, wounded_mask: np.ndarray, obs: SudokuPuzzle) -> np.ndarray:
        """Only wounded non-clue cells need to compute updates (true sparse compute!)."""
        return wounded_mask & (obs.clues == 0)

    def system2_local_step(self, state: np.ndarray, obs: SudokuPuzzle, active_mask: np.ndarray) -> np.ndarray:
        """Sparse Activator-Inhibitor relaxation ONLY on active_mask cells."""
        out = state.copy()
        is_decided, oh = self._decided_onehot(state)
        row_d, col_d, box_d = _house_peer_sums(oh)
        # Inhibitor Brake (H10-like): any digit claimed by a decided peer is forbidden
        inhibited = (row_d + col_d + box_d) > 0.5

        # Apply inhibitor brake to active cells
        feas = np.where(inhibited, 0.0, state)
        # Keep only genuinely feasible candidates (threshold tiny noise)
        feas_bin = (feas > 0.02).astype(np.float32)

        # Activator Promoter (H5-like): Hidden Single detection across row, col, or 3x3 box!
        row_f, col_f, box_f = _house_peer_sums(feas_bin)
        # If cell (r,c) is feasible for digit d AND zero peers in its row/col/box are feasible for d -> promote!
        hidden_single = (feas_bin > 0.5) & ((row_f < 0.5) | (col_f < 0.5) | (box_f < 0.5))

        for r, c in np.argwhere(active_mask):
            vec = feas[r, c].copy()
            hs_digits = np.where(hidden_single[r, c])[0]
            if len(hs_digits) == 1:
                # Unique activator promotion -> snap cleanly to that digit!
                vec[:] = 0.0
                vec[hs_digits[0]] = 1.0
            elif len(hs_digits) > 1:
                # Contradiction: two distinct digits both forced into the same cell -> mark dead-end
                vec[:] = 0.0
            else:
                s = float(vec.sum())
                if s > 1e-6:
                    vec /= s
                    # If only 1 feasible digit survives inhibition (naked single), sharpen cleanly
                    alive_d = np.where(vec > 0.02)[0]
                    if len(alive_d) == 1:
                        vec[:] = 0.0
                        vec[alive_d[0]] = 1.0
                else:
                    vec[:] = 0.0
            out[r, c] = vec

        # Re-lock clue anchors
        clue_mask = obs.clues > 0
        for r, c in np.argwhere(clue_mask):
            out[r, c] = 0.0
            out[r, c, obs.clues[r, c] - 1] = 1.0
        return out

    def is_contradiction(self, state: np.ndarray, obs: SudokuPuzzle) -> bool:
        """Detect dead-end cell (0 feasible digits) or peer clash among decided cells."""
        if np.any(state.sum(axis=-1) < 0.1):
            return True
        _, oh = self._decided_onehot(state)
        row_d, col_d, box_d = _house_peer_sums(oh)
        if np.any(oh * (row_d + col_d + box_d) > 0.5):
            return True
        return False

    def macro_candidates(self, state: np.ndarray, obs: SudokuPuzzle, wound: np.ndarray) -> list[np.ndarray]:
        """Bottom-Up Macro-Wound Escalation: pick tightest wounded cell (MRV), rank digits by System-1 MLP!"""
        is_decided, _ = self._decided_onehot(state)
        undecided = (~is_decided) & (obs.clues == 0)
        if not undecided.any():
            return []

        # Minimum Remaining Values (tightest wound!)
        feas_counts = (state > 0.02).sum(axis=-1)
        pts = np.argwhere(undecided)
        best_pt = min(pts, key=lambda p: (int(feas_counts[p[0], p[1]]), -float(state[p[0], p[1]].max())))
        r, c = int(best_pt[0]), int(best_pt[1])
        cand_digits = np.where(state[r, c] > 0.02)[0]
        if len(cand_digits) == 0:
            return []

        # Rank candidate digits using the trained System-1 MLP intuition!
        neural_p = self._neural_probs(state, obs.clues > 0)[r, c]
        ordered = sorted(cand_digits.tolist(), key=lambda d: float(neural_p[d]), reverse=True)

        grafts: list[np.ndarray] = []
        for d in ordered:
            g = state.copy()
            g[r, c] = 0.0
            g[r, c, d] = 1.0
            grafts.append(g)
        return grafts

    def inject_shock(self, prev_state: np.ndarray, new_obs: SudokuPuzzle) -> np.ndarray:
        """Inject live erasure/corruption shock into a persistent solved board."""
        out = prev_state.copy()
        # Any cell whose clue was erased (in shock test) or conflicts with peers gets reset to uncertain
        is_decided, oh = self._decided_onehot(out)
        row_d, col_d, box_d = _house_peer_sums(oh)
        conflicted = np.sum(oh * (row_d + col_d + box_d), axis=-1) > 0.5
        reset_mask = (conflicted | (out.sum(axis=-1) < 0.1)) & (new_obs.clues == 0)
        out[reset_mask] = 1.0 / 9.0
        # Enforce intact clue anchors
        for r, c in np.argwhere(new_obs.clues > 0):
            out[r, c] = 0.0
            out[r, c, new_obs.clues[r, c] - 1] = 1.0
        return out
