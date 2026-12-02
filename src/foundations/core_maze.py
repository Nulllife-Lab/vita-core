"""Knowledge Core #1: Self-Healing 2D Navigation World Model (Maze + Hazards).

Demonstrates:
  - Compact trained System-1 neural Knowledge Core (TinyMLP, ~3.6k params) trained
    on local 5x5 patches + goal morphogen vector to predict shortest-path value V(x,y)
    in 1 single forward pass.
  - Strictly local Bellman consistency wound sensor:
        wound(p) = |V(p) - (cost(p) + min_{q in N4(p)} V(q))|
  - Sparse System 2 relaxation: ONLY wounded corridors wake up and propagate
    value morphogens until optimal policy is achieved.
  - Online World-Shock Repair: dropping a new blocking wall or punching a shortcut
    tunnel heals ONLY the affected basin while intact regions remain frozen (0 compute).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import binary_dilation

from src.foundations.cognitive_engine import TinyMLP


V_INF = 64.0  # Ceiling value for unreachable/wall cells


@dataclass
class MazeWorld:
    """2D Grid World observation: walls, hazard costs, and goal position."""

    walls: np.ndarray  # (H, W) bool
    hazards: np.ndarray  # (H, W) bool (extra movement cost +3)
    goal: tuple[int, int]  # (gy, gx)
    start: tuple[int, int]  # (sy, sx)

    @property
    def shape(self) -> tuple[int, int]:
        return self.walls.shape

    def step_cost(self) -> np.ndarray:
        return np.where(self.hazards, 4.0, 1.0).astype(np.float32)

    def copy(self) -> "MazeWorld":
        return MazeWorld(self.walls.copy(), self.hazards.copy(), self.goal, self.start)


def exact_dijkstra(world: MazeWorld, v_inf: float = V_INF) -> np.ndarray:
    """Ground-truth shortest-path value field V*(y, x) via Dijkstra (for training & evaluation)."""
    import heapq

    H, W = world.shape
    cost = world.step_cost()
    dist = np.full((H, W), v_inf, dtype=np.float32)
    gy, gx = world.goal
    if world.walls[gy, gx]:
        return dist
    dist[gy, gx] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, gy, gx)]
    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist[y, x] + 1e-6:
            continue
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and not world.walls[ny, nx]:
                nd = d + float(cost[ny, nx])
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    heapq.heappush(pq, (nd, ny, nx))
    return dist


def generate_maze_world(
    size: int = 16,
    difficulty: str = "medium",
    rng: Optional[np.random.Generator] = None,
) -> MazeWorld:
    """Generate an 'easy' (open), 'medium' (rooms/barriers), or 'hard' (winding maze) 2D world."""
    if rng is None:
        rng = np.random.default_rng()

    for _ in range(100):
        walls = np.zeros((size, size), dtype=bool)
        hazards = np.zeros((size, size), dtype=bool)
        # Border walls
        walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True

        if difficulty == "easy":
            # Open arena — System 1 intuition should solve in 0 System 2 steps!
            pass
        elif difficulty == "medium":
            # 2-3 partial barrier walls with doorways + a few hazard patches
            for _ in range(3):
                if rng.random() < 0.5:
                    y = int(rng.integers(3, size - 3))
                    x0 = int(rng.integers(1, size // 2))
                    x1 = int(rng.integers(size // 2, size - 1))
                    walls[y, x0:x1] = True
                    gap = int(rng.integers(x0, max(x0 + 1, x1)))
                    walls[y, gap] = False
                else:
                    x = int(rng.integers(3, size - 3))
                    y0 = int(rng.integers(1, size // 2))
                    y1 = int(rng.integers(size // 2, size - 1))
                    walls[y0:y1, x] = True
                    gap = int(rng.integers(y0, max(y0 + 1, y1)))
                    walls[gap, x] = False
            haz_mask = (rng.random((size, size)) < 0.06) & (~walls)
            hazards[haz_mask] = True
        elif difficulty == "hard":
            # Structured winding labyrinth (alternating baffles forcing long detours!)
            baffle_rows = list(range(3, size - 2, 3))
            for i, r in enumerate(baffle_rows):
                walls[r, 1 : size - 1] = True
                # Alternate doorway left vs right to create snake-like detours
                if i % 2 == 0:
                    gap = int(rng.integers(size - 4, size - 1))
                else:
                    gap = int(rng.integers(1, 4))
                walls[r, gap] = False
                if gap + 1 < size - 1 and rng.random() < 0.4:
                    walls[r, gap + 1] = False
            # Add a couple vertical partitions with gaps
            for _ in range(2):
                x = int(rng.integers(4, size - 4))
                y0 = int(rng.integers(2, size - 6))
                walls[y0 : y0 + 4, x] = True
                walls[y0 + int(rng.integers(0, 4)), x] = False
            haz_mask = (rng.random((size, size)) < 0.05) & (~walls)
            hazards[haz_mask] = True
        else:
            raise ValueError(f"Unknown difficulty: {difficulty}")

        free = np.argwhere(~walls)
        if len(free) < 10:
            continue
        if difficulty == "hard":
            # Place start near top-left and goal near bottom-right to force full traversal
            top_pts = free[free[:, 0] <= 2]
            bot_pts = free[free[:, 0] >= size - 3]
            if len(top_pts) == 0 or len(bot_pts) == 0:
                continue
            s_pt = top_pts[int(rng.integers(len(top_pts)))]
            g_pt = bot_pts[int(rng.integers(len(bot_pts)))]
        else:
            idx = rng.choice(len(free), size=2, replace=False)
            s_pt, g_pt = free[idx[0]], free[idx[1]]

        start = (int(s_pt[0]), int(s_pt[1]))
        goal = (int(g_pt[0]), int(g_pt[1]))
        hazards[goal] = False
        hazards[start] = False
        w = MazeWorld(walls=walls, hazards=hazards, goal=goal, start=start)
        gt = exact_dijkstra(w)
        if gt[start] < V_INF - 1.0 and gt[start] >= 4.0:
            return w

    raise RuntimeError("Failed to generate solvable maze world")


def extract_local_features(world: MazeWorld) -> np.ndarray:
    """Strictly local per-cell features: 5x5 wall/hazard patch + relative goal vector (54 dims)."""
    H, W = world.shape
    pad_w = np.pad(world.walls.astype(np.float32), 2, mode="constant", constant_values=1.0)
    pad_h = np.pad(world.hazards.astype(np.float32), 2, mode="constant", constant_values=0.0)
    gy, gx = world.goal

    # Add 2 strictly local directional cues: is there an obstacle on the immediate step toward goal?
    feats = np.empty((H, W, 56), dtype=np.float32)
    idx = 0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            feats[..., idx] = pad_w[2 + dy : 2 + dy + H, 2 + dx : 2 + dx + W]
            idx += 1
            feats[..., idx] = pad_h[2 + dy : 2 + dy + H, 2 + dx : 2 + dx + W]
            idx += 1

    yy, xx = np.mgrid[0:H, 0:W]
    rel_y = (yy - gy) / float(H)
    rel_x = (xx - gx) / float(W)
    manh = (np.abs(yy - gy) + np.abs(xx - gx)) / float(H + W)
    eucl = np.sqrt((yy - gy) ** 2 + (xx - gx) ** 2) / float(H)
    # Count interior walls inside local 5x5 (ignoring the outer arena frame)
    inner_walls = world.walls.copy()
    inner_walls[0, :] = inner_walls[-1, :] = inner_walls[:, 0] = inner_walls[:, -1] = False
    pad_iw = np.pad(inner_walls.astype(np.float32), 2, mode="constant", constant_values=0.0)
    local_iw = np.zeros((H, W), dtype=np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            local_iw += pad_iw[2 + dy : 2 + dy + H, 2 + dx : 2 + dx + W]
    feats[..., 50] = rel_y
    feats[..., 51] = rel_x
    feats[..., 52] = manh
    feats[..., 53] = eucl
    feats[..., 54] = local_iw / 25.0
    feats[..., 55] = (local_iw > 0).astype(np.float32)
    return feats


def trace_policy(V: np.ndarray, world: MazeWorld, max_steps: int = 128) -> tuple[bool, list[tuple[int, int]]]:
    """Follow strictly local greedy gradient descent on V(y, x) from start to goal."""
    H, W = world.shape
    y, x = world.start
    path = [(y, x)]
    visited = {(y, x)}
    for _ in range(max_steps):
        if (y, x) == world.goal:
            return True, path
        best_v = np.inf
        best_next = None
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and not world.walls[ny, nx]:
                if V[ny, nx] < best_v:
                    best_v = float(V[ny, nx])
                    best_next = (ny, nx)
        if best_next is None or best_next in visited:
            return False, path
        y, x = best_next
        visited.add((y, x))
        path.append((y, x))
    return False, path


class MazeWorldKnowledgeCore:
    """Trained System-1 Neural Core + Local Contractive Bellman System-2 Core."""

    name = "maze_world_model"
    wound_threshold = 0.08

    def __init__(self, hidden_dim: int = 64, damping: float = 0.9, seed: int = 0):
        self.mlp = TinyMLP(in_dim=56, hidden_dim=hidden_dim, out_dim=1, seed=seed)
        self.damping = float(damping)
        self.trained = False

    @property
    def n_params(self) -> int:
        return self.mlp.n_params

    def train(self, n_worlds: int = 240, size: int = 16, epochs: int = 90, seed: int = 42) -> list[float]:
        """Train the compact System-1 Knowledge Core on diverse 2D worlds."""
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        diffs = ["easy", "medium", "hard"]
        for i in range(n_worlds):
            w = generate_maze_world(size=size, difficulty=diffs[i % 3], rng=rng)
            gt = exact_dijkstra(w)
            feats = extract_local_features(w)
            free = (~w.walls) & (gt < V_INF - 1.0)
            xs.append(feats[free])
            # Predict residual above Manhattan distance (makes open-room System-1 razor sharp!)
            yy, xx = np.mgrid[0:size, 0:size]
            manh = (np.abs(yy - w.goal[0]) + np.abs(xx - w.goal[1])).astype(np.float32)
            detour_residual = (gt[free] - manh[free]) / float(size)
            ys.append(detour_residual[:, None])
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)
        hist = self.mlp.fit(X, Y, loss="mse", epochs=epochs, batch_size=512, lr=3e-3, seed=seed)
        self.trained = True
        return hist

    def system1_propose(self, obs: MazeWorld) -> np.ndarray:
        """1-step fast neural intuition predicting the full value field V(y, x)."""
        H, W = obs.shape
        feats = extract_local_features(obs)
        res = self.mlp.forward(feats.reshape(-1, 56)).reshape(H, W)
        yy, xx = np.mgrid[0:H, 0:W]
        manh = (np.abs(yy - obs.goal[0]) + np.abs(xx - obs.goal[1])).astype(np.float32)
        # Snap near-zero residual to exact 0 on open terrain (sharp System-1 fixed point)
        pred_res = np.where(np.abs(res) < 0.04, 0.0, np.maximum(res, 0.0)) * float(H)
        V = np.clip(manh + pred_res, 0.0, V_INF).astype(np.float32)
        V[obs.walls] = V_INF
        V[obs.goal] = 0.0
        return V

    @staticmethod
    def _bellman_target(V: np.ndarray, obs: MazeWorld) -> np.ndarray:
        """Strictly local 4-neighbor Bellman target: cost(p) + min_{q in N4(p)} V(q)."""
        pad = np.pad(V, 1, mode="constant", constant_values=V_INF)
        min_nbr = np.minimum(
            np.minimum(pad[:-2, 1:-1], pad[2:, 1:-1]),
            np.minimum(pad[1:-1, :-2], pad[1:-1, 2:]),
        )
        target = np.minimum(obs.step_cost() + min_nbr, V_INF).astype(np.float32)
        target[obs.walls] = V_INF
        target[obs.goal] = 0.0
        return target

    def compute_wound(self, state: np.ndarray, obs: MazeWorld) -> np.ndarray:
        """Local Bellman prediction-error wound map."""
        target = self._bellman_target(state, obs)
        wound = np.abs(state - target)
        wound[obs.walls] = 0.0
        wound[obs.goal] = 0.0
        return wound

    def expand_active_region(self, wounded_mask: np.ndarray, obs: MazeWorld) -> np.ndarray:
        """Activate wounded cells and their immediate 4-connected neighbors."""
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        active = binary_dilation(wounded_mask, structure=struct) & (~obs.walls)
        active[obs.goal] = False
        return active

    def system2_local_step(self, state: np.ndarray, obs: MazeWorld, active_mask: np.ndarray) -> np.ndarray:
        """Sparse damped Bellman contraction step ONLY on active_mask cells."""
        target = self._bellman_target(state, obs)
        out = state.copy()
        out[active_mask] = state[active_mask] + self.damping * (target[active_mask] - state[active_mask])
        out[obs.walls] = V_INF
        out[obs.goal] = 0.0
        return out

    def inject_shock(self, prev_state: np.ndarray, new_obs: MazeWorld) -> np.ndarray:
        """Merge a live wall addition/removal into the persistent world state."""
        out = prev_state.copy()
        # Newly placed walls become V_INF; newly opened cells start at V_INF so they
        # immediately pull exact shortest distance from their adjacent corridors!
        out[new_obs.walls] = V_INF
        out[new_obs.goal] = 0.0
        return out

    def is_contradiction(self, state: np.ndarray, obs: MazeWorld) -> bool:
        return False

    def macro_candidates(self, state: np.ndarray, obs: MazeWorld, wound: np.ndarray) -> list[np.ndarray]:
        return []
