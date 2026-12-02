"""Universal Morphogenetic System 1 / System 2 Cognitive Engine (Prototype A).

Implements the exact 6 Growing NCA principles as a domain-agnostic cognitive engine:
  1. Optimized Knowledge Core (compact trained weights + local relational laws).
  2. System 1: Fast 1-step feedforward intuition from trained local weights.
  3. Wound Sensor: Local prediction-error / constraint-contradiction map.
  4. System 2: Sparse, localized iterative relaxation ONLY on wounded neighborhoods
     until the contractive fixed point is restored (native adaptive halting).
  5. Online World-Shock Repair: Heals live environment edits starting from the
     persistent world state without recomputing intact regions.
  6. Bottom-Up Macro-Wound Escalation: When a local wound plateaus in multi-way
     ambiguity, grafts a hypothesis at the tightest wounded site and prunes
     contradictions via the wound brake.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np


class TinyMLP:
    """Compact 2-layer ReLU MLP trained in pure NumPy (Adam) for Knowledge Cores."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, out_dim)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(out_dim, dtype=np.float32)

    @property
    def n_params(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(x @ self.w1 + self.b1, 0.0)
        return h @ self.w2 + self.b2

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        loss: str = "mse",
        epochs: int = 120,
        batch_size: int = 512,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> list[float]:
        """Train compact Knowledge Core weights with Adam."""
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        N = len(X)
        rng = np.random.default_rng(seed)

        params = [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t_step = 0
        history: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(N)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X[idx], Y[idx]
                bs = len(xb)

                # Forward
                pre_h = xb @ self.w1 + self.b1
                h = np.maximum(pre_h, 0.0)
                logits = h @ self.w2 + self.b2

                if loss == "mse":
                    diff = logits - yb
                    batch_loss = float(np.mean(diff**2))
                    d_logits = (2.0 / bs) * diff
                elif loss == "ce":
                    # Softmax cross-entropy against one-hot or soft targets yb
                    shifted = logits - logits.max(axis=-1, keepdims=True)
                    ex = np.exp(shifted)
                    probs = ex / np.sum(ex, axis=-1, keepdims=True)
                    batch_loss = float(-np.mean(np.sum(yb * np.log(probs + 1e-8), axis=-1)))
                    d_logits = (probs - yb) / bs
                else:
                    raise ValueError(f"Unsupported loss: {loss}")

                epoch_loss += batch_loss
                n_batches += 1

                # Backward
                dw2 = h.T @ d_logits + weight_decay * self.w2
                db2 = d_logits.sum(axis=0)
                dh = d_logits @ self.w2.T
                dpre = dh * (pre_h > 0.0)
                dw1 = xb.T @ dpre + weight_decay * self.w1
                db1 = dpre.sum(axis=0)

                grads = [dw1, db1, dw2, db2]
                t_step += 1
                b1_c = 1.0 - 0.9**t_step
                b2_c = 1.0 - 0.999**t_step
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * (g * g)
                    p -= lr * (m[i] / b1_c) / (np.sqrt(v[i] / b2_c) + 1e-8)

            history.append(epoch_loss / max(n_batches, 1))
        return history


class KnowledgeCore(Protocol):
    """Domain-specific Knowledge Core plugged into the universal cognitive engine."""

    name: str
    wound_threshold: float

    def system1_propose(self, obs: Any) -> Any:
        """Fast 1-step neural intuition producing an initial world state."""
        ...

    def compute_wound(self, state: Any, obs: Any) -> np.ndarray:
        """Return per-cell nonnegative wound / contradiction map."""
        ...

    def expand_active_region(self, wounded_mask: np.ndarray, obs: Any) -> np.ndarray:
        """Dilate wounded cells to their immediate local communication neighborhood."""
        ...

    def system2_local_step(self, state: Any, obs: Any, active_mask: np.ndarray) -> Any:
        """Perform 1 contractive damped local relaxation step ONLY on active_mask cells."""
        ...

    def inject_shock(self, prev_state: Any, new_obs: Any) -> Any:
        """Merge a live observation change into an existing persistent world state."""
        ...

    def is_contradiction(self, state: Any, obs: Any) -> bool:
        """Return True if the state hit an unrecoverable local contradiction (brake trigger)."""
        ...

    def macro_candidates(self, state: Any, obs: Any, wound: np.ndarray) -> list[Any]:
        """Generate localized hypothesis grafts at the tightest persistent plateau wound."""
        ...


@dataclass
class CognitiveTrace:
    """Full execution trace measuring System 1 vs. System 2 adaptive compute."""

    mode: str  # 'system1_only', 'system2_local', 'system2_macro'
    final_state: Any
    s1_state: Any
    s1_wound: np.ndarray
    final_wound: np.ndarray
    s2_steps: int
    macro_branches: int
    total_cells: int
    s2_cell_updates: int
    dense_equivalent_updates: int
    wound_history: list[float] = field(default_factory=list)
    active_frac_history: list[float] = field(default_factory=list)
    snapshots: list[tuple[int, Any, np.ndarray]] = field(default_factory=list)

    @property
    def sparse_compute_ratio(self) -> float:
        """Fraction of cell updates actually executed vs dense full-grid iteration."""
        if self.dense_equivalent_updates == 0:
            return 0.0
        return self.s2_cell_updates / self.dense_equivalent_updates

    @property
    def healed(self) -> bool:
        return float(self.final_wound.max()) <= 1e-2


class MorphogeneticCognitiveEngine:
    """Universal Wound-Triggered System 1 / System 2 Engine."""

    def __init__(
        self,
        core: KnowledgeCore,
        max_s2_steps: int = 80,
        plateau_window: int = 6,
        plateau_eps: float = 1e-4,
        max_macro_nodes: int = 64,
    ):
        self.core = core
        self.max_s2_steps = max_s2_steps
        self.plateau_window = plateau_window
        self.plateau_eps = plateau_eps
        self.max_macro_nodes = max_macro_nodes

    def _relax_locally(
        self,
        init_state: Any,
        obs: Any,
        max_steps: int,
        record_snaps: bool = False,
    ) -> tuple[Any, np.ndarray, int, int, list[float], list[float], list[tuple[int, Any, np.ndarray]]]:
        state = init_state
        wound = self.core.compute_wound(state, obs)
        wound_hist = [float(wound.sum())]
        active_hist: list[float] = []
        snaps: list[tuple[int, Any, np.ndarray]] = []
        if record_snaps:
            snaps.append((0, state.copy() if hasattr(state, "copy") else state, wound.copy()))

        thr = self.core.wound_threshold
        total_updates = 0
        steps = 0

        for step in range(1, max_steps + 1):
            if float(wound.max()) <= thr:
                break
            wounded_mask = wound > thr
            active_mask = self.core.expand_active_region(wounded_mask, obs)
            n_active = int(active_mask.sum())
            if n_active == 0:
                break

            state = self.core.system2_local_step(state, obs, active_mask)
            wound = self.core.compute_wound(state, obs)
            steps = step
            total_updates += n_active
            wound_hist.append(float(wound.sum()))
            active_hist.append(n_active / wound.size)

            if record_snaps and step in (1, 3, 6, 12, 24, 48, max_steps):
                snaps.append((step, state.copy() if hasattr(state, "copy") else state, wound.copy()))

            if self.core.is_contradiction(state, obs):
                break

            # Detect local plateau (wound stopped shrinking -> needs macro escalation if available)
            if len(wound_hist) > self.plateau_window:
                delta = abs(wound_hist[-1] - wound_hist[-1 - self.plateau_window])
                if delta < self.plateau_eps:
                    break

        return state, wound, steps, total_updates, wound_hist, active_hist, snaps

    def solve(self, obs: Any, record_snaps: bool = False) -> CognitiveTrace:
        """Run System 1 intuition -> Wound Gate -> Sparse System 2 -> Optional Macro Escalation."""
        s1_state = self.core.system1_propose(obs)
        s1_wound = self.core.compute_wound(s1_state, obs)
        total_cells = int(s1_wound.size)

        # Fast path: System 1 already consistent -> HALT in 0 System 2 steps!
        if float(s1_wound.max()) <= self.core.wound_threshold:
            return CognitiveTrace(
                mode="system1_only",
                final_state=s1_state,
                s1_state=s1_state,
                s1_wound=s1_wound,
                final_wound=s1_wound,
                s2_steps=0,
                macro_branches=0,
                total_cells=total_cells,
                s2_cell_updates=0,
                dense_equivalent_updates=0,
                wound_history=[float(s1_wound.sum())],
                active_frac_history=[0.0],
                snapshots=[(0, s1_state, s1_wound)] if record_snaps else [],
            )

        # System 2 local sparse relaxation
        state, wound, steps, updates, w_hist, a_hist, snaps = self._relax_locally(
            s1_state, obs, max_steps=self.max_s2_steps, record_snaps=record_snaps
        )

        # If healed locally -> done!
        if float(wound.max()) <= self.core.wound_threshold and not self.core.is_contradiction(state, obs):
            return CognitiveTrace(
                mode="system2_local",
                final_state=state,
                s1_state=s1_state,
                s1_wound=s1_wound,
                final_wound=wound,
                s2_steps=steps,
                macro_branches=0,
                total_cells=total_cells,
                s2_cell_updates=updates,
                dense_equivalent_updates=steps * total_cells,
                wound_history=w_hist,
                active_frac_history=a_hist,
                snapshots=snaps,
            )

        # Bottom-Up Macro-Wound Escalation: plateau detected, try localized hypothesis grafts
        macro_branches = 0
        stack: list[tuple[Any, np.ndarray]] = [(state, wound)]
        best_state, best_wound = state, wound
        total_steps = steps
        total_updates = updates

        while stack and macro_branches < self.max_macro_nodes:
            cur_state, cur_wound = stack.pop()
            candidates = self.core.macro_candidates(cur_state, obs, cur_wound)
            # Push in reverse so best candidate is explored first (DFS)
            for cand in reversed(candidates):
                macro_branches += 1
                c_state, c_wound, c_steps, c_upd, _, _, _ = self._relax_locally(
                    cand, obs, max_steps=max(20, self.max_s2_steps // 2), record_snaps=False
                )
                total_steps += c_steps
                total_updates += c_upd

                if self.core.is_contradiction(c_state, obs):
                    continue  # Pruned immediately by the contradiction brake!

                if float(c_wound.max()) <= self.core.wound_threshold:
                    w_hist.append(float(c_wound.sum()))
                    if record_snaps:
                        snaps.append((total_steps, c_state, c_wound))
                    return CognitiveTrace(
                        mode="system2_macro",
                        final_state=c_state,
                        s1_state=s1_state,
                        s1_wound=s1_wound,
                        final_wound=c_wound,
                        s2_steps=total_steps,
                        macro_branches=macro_branches,
                        total_cells=total_cells,
                        s2_cell_updates=total_updates,
                        dense_equivalent_updates=total_steps * total_cells,
                        wound_history=w_hist,
                        active_frac_history=a_hist,
                        snapshots=snaps,
                    )

                if float(c_wound.sum()) < float(best_wound.sum()):
                    best_state, best_wound = c_state, c_wound
                stack.append((c_state, c_wound))

        return CognitiveTrace(
            mode="system2_macro" if macro_branches > 0 else "system2_local",
            final_state=best_state,
            s1_state=s1_state,
            s1_wound=s1_wound,
            final_wound=best_wound,
            s2_steps=total_steps,
            macro_branches=macro_branches,
            total_cells=total_cells,
            s2_cell_updates=total_updates,
            dense_equivalent_updates=total_steps * total_cells,
            wound_history=w_hist,
            active_frac_history=a_hist,
            snapshots=snaps,
        )

    def repair_after_shock(self, prev_state: Any, new_obs: Any, record_snaps: bool = False) -> CognitiveTrace:
        """Online World-Shock Repair: heal ONLY the perturbed region of an existing persistent world state."""
        shocked_state = self.core.inject_shock(prev_state, new_obs)
        shock_wound = self.core.compute_wound(shocked_state, new_obs)
        total_cells = int(shock_wound.size)

        if float(shock_wound.max()) <= self.core.wound_threshold:
            return CognitiveTrace(
                mode="system1_only",
                final_state=shocked_state,
                s1_state=shocked_state,
                s1_wound=shock_wound,
                final_wound=shock_wound,
                s2_steps=0,
                macro_branches=0,
                total_cells=total_cells,
                s2_cell_updates=0,
                dense_equivalent_updates=0,
                wound_history=[float(shock_wound.sum())],
                active_frac_history=[0.0],
                snapshots=[(0, shocked_state, shock_wound)] if record_snaps else [],
            )

        state, wound, steps, updates, w_hist, a_hist, snaps = self._relax_locally(
            shocked_state, new_obs, max_steps=self.max_s2_steps, record_snaps=record_snaps
        )
        if float(wound.max()) <= self.core.wound_threshold and not self.core.is_contradiction(state, new_obs):
            return CognitiveTrace(
                mode="system2_local",
                final_state=state,
                s1_state=shocked_state,
                s1_wound=shock_wound,
                final_wound=wound,
                s2_steps=steps,
                macro_branches=0,
                total_cells=total_cells,
                s2_cell_updates=updates,
                dense_equivalent_updates=steps * total_cells,
                wound_history=w_hist,
                active_frac_history=a_hist,
                snapshots=snaps,
            )

        # If a severe shock created a plateau ambiguity, allow macro escalation
        macro_branches = 0
        stack: list[tuple[Any, np.ndarray]] = [(state, wound)]
        best_state, best_wound = state, wound
        total_steps, total_updates = steps, updates
        while stack and macro_branches < self.max_macro_nodes:
            cur_state, cur_wound = stack.pop()
            for cand in reversed(self.core.macro_candidates(cur_state, new_obs, cur_wound)):
                macro_branches += 1
                c_state, c_wound, c_steps, c_upd, _, _, _ = self._relax_locally(
                    cand, new_obs, max_steps=max(20, self.max_s2_steps // 2), record_snaps=False
                )
                total_steps += c_steps
                total_updates += c_upd
                if self.core.is_contradiction(c_state, new_obs):
                    continue
                if float(c_wound.max()) <= self.core.wound_threshold:
                    w_hist.append(float(c_wound.sum()))
                    return CognitiveTrace(
                        mode="system2_macro",
                        final_state=c_state,
                        s1_state=shocked_state,
                        s1_wound=shock_wound,
                        final_wound=c_wound,
                        s2_steps=total_steps,
                        macro_branches=macro_branches,
                        total_cells=total_cells,
                        s2_cell_updates=total_updates,
                        dense_equivalent_updates=total_steps * total_cells,
                        wound_history=w_hist,
                        active_frac_history=a_hist,
                        snapshots=snaps,
                    )
                if float(c_wound.sum()) < float(best_wound.sum()):
                    best_state, best_wound = c_state, c_wound
                stack.append((c_state, c_wound))

        return CognitiveTrace(
            mode="system2_macro" if macro_branches > 0 else "system2_local",
            final_state=best_state,
            s1_state=shocked_state,
            s1_wound=shock_wound,
            final_wound=best_wound,
            s2_steps=total_steps,
            macro_branches=macro_branches,
            total_cells=total_cells,
            s2_cell_updates=total_updates,
            dense_equivalent_updates=total_steps * total_cells,
            wound_history=w_hist,
            active_frac_history=a_hist,
            snapshots=snaps,
        )
