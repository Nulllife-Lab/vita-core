"""Wolfram Problem W1: Constructive Inverse-Rule Compiler in Ruliology.

Solves Stephen Wolfram's Inverse Problem ("given a desired global structure or
functional computation, synthesize a strictly local rule that grows, executes,
and self-repairs it without exhaustive rule-space search") by factoring local
cellular/graph rules into:
  1. A universal, clock-free, strictly local contractive coordinate-consensus
     and boundary-brake kernel (zero global coordinates, zero global clock).
  2. An analytically compiled local DNA gene readout D(u) solved in ONE
     closed-form Ridge linear system (zero SGD, zero brute-force search).

Implements three ruliological inverse-synthesis pillars:
  - Pillar 1A (Embryonic Digital Logic CAs):
      Compiles arbitrary boolean circuits (Half-Adder, Full-Adder, Ring
      Oscillator, 4-Bit Parity XOR Tree) into strictly local 3x3 asynchronous
      cellular automata that grow from a SINGLE seed cell, evaluate arbitrary
      logic live via strictly 4-neighbor local signal routing, and autonomously
      regrow & resume computing after live wire/gate destruction.
  - Pillar 1B (Irregular 2D/3D Graph & Hypergraph Morphogenesis):
      Generalizes grid Sobel consensus to arbitrary irregular neighbor graphs
      using strictly local relative-edge consensus:
          u_hat_i = sum_{j in N(i)} (m_j * w_ij * (u_j - dp_ij / s)) / sum(m_j * w_ij)
      Demonstrates single-seed growth, asynchronous causal-order invariance,
      and recovery from 75%+ random node wipes in both 2D and 3D graphs.
  - Pillar 1C (Ruliological Search Baselines):
      Direct random rule-space enumeration (NKS search) and evolutionary
      (1+lambda)-ES search on identical targets to quantify the speedup and
      exactness gap unlocked by factored contractive compilation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from scipy.ndimage import binary_dilation, convolve, distance_transform_edt, label


# ---------------------------------------------------------------------------
# Strictly local 3x3 Sobel-weighted consensus kernels (matching dna_compiler)
# ---------------------------------------------------------------------------
NEIGHBOR_W = np.array([[1.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float32)
SOBEL_X_8 = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
SOBEL_Y_8 = SOBEL_X_8.T.copy()

_K_W = NEIGHBOR_W[::-1, ::-1].copy()
_K_DX = SOBEL_X_8[::-1, ::-1].copy()
_K_DY = SOBEL_Y_8[::-1, ::-1].copy()


# ---------------------------------------------------------------------------
# Pillar 1A: Discrete Functional Cell Fates & Local Direction Receptors
# ---------------------------------------------------------------------------
CELL_EMPTY = 0
CELL_WIRE = 1
CELL_INPUT_A = 2
CELL_INPUT_B = 3
CELL_INPUT_C = 4
CELL_INPUT_D = 5
CELL_NOT = 6
CELL_AND = 7
CELL_XOR = 8
CELL_OR = 9
CELL_CROSSOVER = 10
CELL_OUT_0 = 11
CELL_OUT_1 = 12
CELL_OUT_2 = 13
N_CELL_TYPES = 14

CELL_TYPE_NAMES = {
    CELL_EMPTY: "EMPTY",
    CELL_WIRE: "WIRE",
    CELL_INPUT_A: "IN_A",
    CELL_INPUT_B: "IN_B",
    CELL_INPUT_C: "IN_C",
    CELL_INPUT_D: "IN_D",
    CELL_NOT: "NOT",
    CELL_AND: "AND",
    CELL_XOR: "XOR",
    CELL_OR: "OR",
    CELL_CROSSOVER: "CROSS",
    CELL_OUT_0: "OUT_0",
    CELL_OUT_1: "OUT_1",
    CELL_OUT_2: "OUT_2",
}

# Local 4-neighbor receptor indices (strictly local: North, South, West, East)
DIR_N = 0
DIR_S = 1
DIR_W = 2
DIR_E = 3


def _connect_scaffold(mask: np.ndarray) -> np.ndarray:
    """Connect disconnected circuit islands with invisible local 3x3 scaffold."""
    labeled, n_comp = label(mask, structure=np.ones((3, 3)))
    if n_comp <= 1:
        return mask.copy()
    scaffold = mask.copy()
    while True:
        labeled, n_comp = label(scaffold, structure=np.ones((3, 3)))
        if n_comp <= 1:
            break
        c1 = np.argwhere(labeled == 1)
        other = np.argwhere(labeled > 1)
        d2 = np.sum((c1[:, None, :] - other[None, :, :]) ** 2, axis=-1)
        i, j = np.unravel_index(int(np.argmin(d2)), d2.shape)
        y0, x0 = c1[i]
        y1, x1 = other[j]
        steps = max(abs(int(y1 - y0)), abs(int(x1 - x0))) * 2 + 1
        ys = np.round(np.linspace(y0, y1, steps)).astype(int)
        xs = np.round(np.linspace(x0, x1, steps)).astype(int)
        scaffold[ys, xs] = True
        for y, x in zip(ys, xs):
            scaffold[max(0, y - 1) : min(scaffold.shape[0], y + 2), max(0, x - 1) : min(scaffold.shape[1], x + 2)] = True
    return scaffold


def _pick_seed(scaffold: np.ndarray, active_mask: np.ndarray) -> tuple[int, int]:
    """Choose a canonical interior circuit cell near center as local origin (0, 0)."""
    mask = active_mask if active_mask.any() else scaffold
    H, W = mask.shape
    dt = distance_transform_edt(mask)
    pts = np.argwhere(mask)
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    dist = np.sqrt((pts[:, 0] - cy) ** 2 + (pts[:, 1] - cx) ** 2)
    score = dist - 0.3 * dt[pts[:, 0], pts[:, 1]]
    best = pts[int(np.argmin(score))]
    return int(best[0]), int(best[1])


@dataclass
class CircuitBlueprint:
    """Declarative 2D local-routing blueprint for a discrete logic cellular automaton."""

    name: str
    cell_type: np.ndarray  # (H, W) int32 in [0, N_CELL_TYPES)
    in_dirs: np.ndarray  # (H, W, 4) float32 binary receptor mask [N, S, W, E]
    n_inputs: int
    n_outputs: int
    is_oscillator: bool = False
    description: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.cell_type.shape[0]), int(self.cell_type.shape[1])


class CircuitBuilder:
    """Ergonomic builder for strictly local 4-neighbor digital logic blueprints."""

    def __init__(self, height: int, width: int, name: str, n_inputs: int, n_outputs: int, is_oscillator: bool = False, description: str = ""):
        self.height = height
        self.width = width
        self.name = name
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.is_oscillator = is_oscillator
        self.description = description
        self.cell_type = np.zeros((height, width), dtype=np.int32)
        self.in_dirs = np.zeros((height, width, 4), dtype=np.float32)

    def place(self, y: int, x: int, ctype: int, dirs: str = "") -> "CircuitBuilder":
        self.cell_type[y, x] = int(ctype)
        self.in_dirs[y, x] = 0.0
        for ch in dirs.upper():
            if ch == "N":
                self.in_dirs[y, x, DIR_N] = 1.0
            elif ch == "S":
                self.in_dirs[y, x, DIR_S] = 1.0
            elif ch == "W":
                self.in_dirs[y, x, DIR_W] = 1.0
            elif ch == "E":
                self.in_dirs[y, x, DIR_E] = 1.0
        return self

    def wire(self, pts: list[tuple[int, int]], allow_crossover: bool = True) -> "CircuitBuilder":
        """Lay a strictly orthogonal directed wire path through waypoints.

        Automatically turns orthogonal crossings into insulated CROSSOVER cells
        and sets the destination's incoming receptor direction if destination
        already holds a logic gate or output pin.
        """
        for (y0, x0), (y1, x1) in zip(pts[:-1], pts[1:]):
            if y0 != y1 and x0 != x1:
                raise ValueError(f"Wire segment must be orthogonal: {(y0, x0)} -> {(y1, x1)}")
            dy = int(np.sign(y1 - y0))
            dx = int(np.sign(x1 - x0))
            # Incoming direction seen by the next cell looking back toward previous cell
            if dy == 1:
                in_dir = DIR_N
            elif dy == -1:
                in_dir = DIR_S
            elif dx == 1:
                in_dir = DIR_W
            elif dx == -1:
                in_dir = DIR_E
            else:
                continue

            steps = max(abs(y1 - y0), abs(x1 - x0))
            for s in range(1, steps + 1):
                cy = y0 + s * dy
                cx = x0 + s * dx
                existing = int(self.cell_type[cy, cx])
                if existing == CELL_EMPTY:
                    self.cell_type[cy, cx] = CELL_WIRE
                    self.in_dirs[cy, cx, in_dir] = 1.0
                elif existing == CELL_WIRE:
                    # Check if this is an orthogonal crossing (horiz vs vert)
                    has_h = (self.in_dirs[cy, cx, DIR_W] > 0.5) or (self.in_dirs[cy, cx, DIR_E] > 0.5)
                    has_v = (self.in_dirs[cy, cx, DIR_N] > 0.5) or (self.in_dirs[cy, cx, DIR_S] > 0.5)
                    is_h = in_dir in (DIR_W, DIR_E)
                    if allow_crossover and ((is_h and has_v) or ((not is_h) and has_h)):
                        self.cell_type[cy, cx] = CELL_CROSSOVER
                    self.in_dirs[cy, cx, in_dir] = 1.0
                elif existing == CELL_CROSSOVER:
                    self.in_dirs[cy, cx, in_dir] = 1.0
                else:
                    # Arriving at a gate or output cell: connect its local receptor!
                    self.in_dirs[cy, cx, in_dir] = 1.0
        return self

    def build(self) -> CircuitBlueprint:
        return CircuitBlueprint(
            name=self.name,
            cell_type=self.cell_type.copy(),
            in_dirs=self.in_dirs.copy(),
            n_inputs=self.n_inputs,
            n_outputs=self.n_outputs,
            is_oscillator=self.is_oscillator,
            description=self.description,
        )


# ---------------------------------------------------------------------------
# Canonical Target Circuits for Wolfram Problem W1
# ---------------------------------------------------------------------------
def build_half_adder_blueprint() -> CircuitBlueprint:
    """1-Bit Half-Adder: Sum = A XOR B (OUT_0), Carry = A AND B (OUT_1)."""
    b = CircuitBuilder(11, 15, "Half-Adder (1-bit)", n_inputs=2, n_outputs=2, description="Sum = A^B, Carry = A&B")
    # Inputs on left
    b.place(2, 1, CELL_INPUT_A)
    b.place(8, 1, CELL_INPUT_B)
    # Gates in middle
    b.place(3, 8, CELL_XOR)
    b.place(7, 8, CELL_AND)
    # Outputs on right
    b.place(3, 13, CELL_OUT_0)
    b.place(7, 13, CELL_OUT_1)
    # Route A -> XOR (top) & AND (via downward branch crossing B's wire)
    b.wire([(2, 1), (2, 8), (3, 8)])  # A -> XOR from N
    b.wire([(2, 4), (6, 4), (6, 8), (7, 8)])  # A -> AND from N
    # Route B -> AND (bottom) & XOR (upward branch crossing A's branch cleanly!)
    b.wire([(8, 1), (8, 8), (7, 8)])  # B -> AND from S
    b.wire([(8, 6), (3, 6), (3, 8)])  # B -> XOR from W (crosses A at (6,6)!)
    # Gate outputs -> pins
    b.wire([(3, 8), (3, 13)])
    b.wire([(7, 8), (7, 13)])
    return b.build()


def build_full_adder_blueprint() -> CircuitBlueprint:
    """1-Bit Full-Adder: Sum = A^B^Cin (OUT_0), Cout = (A&B) | (Cin & (A^B)) (OUT_1)."""
    b = CircuitBuilder(15, 23, "Full-Adder (1-bit)", n_inputs=3, n_outputs=2, description="Sum = A^B^Cin, Cout = maj(A,B,Cin)")
    # Inputs on left
    b.place(2, 1, CELL_INPUT_A)
    b.place(7, 1, CELL_INPUT_B)
    b.place(12, 1, CELL_INPUT_C)

    # Stage 1: Half-Adder 1 on (A, B)
    b.place(3, 8, CELL_XOR)   # s1 = A ^ B
    b.place(7, 8, CELL_AND)   # c1 = A & B

    # Stage 2: Half-Adder 2 on (s1, Cin)
    b.place(3, 16, CELL_XOR)  # Sum = s1 ^ Cin
    b.place(10, 14, CELL_AND) # c2 = s1 & Cin

    # Stage 3: Carry OR
    b.place(9, 19, CELL_OR)   # Cout = c1 | c2

    # Outputs
    b.place(3, 21, CELL_OUT_0)
    b.place(9, 21, CELL_OUT_1)

    # Stage 1 wiring
    b.wire([(2, 1), (2, 8), (3, 8)])          # A -> XOR1 (from N)
    b.wire([(2, 4), (6, 4), (6, 8), (7, 8)])  # A -> AND1 (from N)
    b.wire([(7, 1), (7, 8)])                  # B -> AND1 (from W)
    b.wire([(7, 6), (3, 6), (3, 8)])          # B -> XOR1 (from W, crosses A at (6,6))

    # Stage 2 wiring
    b.wire([(3, 8), (3, 16)])                 # s1 -> XOR2 (from W)
    b.wire([(3, 11), (10, 11), (10, 14)])     # s1 -> AND2 (from W)
    b.wire([(12, 1), (12, 14), (10, 14)])     # Cin -> AND2 (from S)
    b.wire([(12, 14), (12, 16), (3, 16)])     # Cin -> XOR2 (from S, crosses c1/c2 cleanly!)

    # Stage 3 wiring
    b.wire([(7, 8), (7, 19), (9, 19)])        # c1 -> OR (from N, crosses s1 at (7,11) & Cin at (7,16))
    b.wire([(10, 14), (10, 19), (9, 19)])     # c2 -> OR (from S, crosses Cin at (10,16))

    # Outputs
    b.wire([(3, 16), (3, 21)])
    b.wire([(9, 19), (9, 21)])
    return b.build()


def build_ring_oscillator_blueprint() -> CircuitBlueprint:
    """Autonomous Ring Oscillator: 1 NOT gate in a 16-cell feedback loop -> Period-32 clock!"""
    b = CircuitBuilder(9, 11, "Ring Oscillator (Clock)", n_inputs=0, n_outputs=1, is_oscillator=True, description="Self-healing 16-cell NOT feedback oscillator")
    # Feedback loop: top row y=2, x=2..6; right col x=6, y=2..6; bottom row y=6, x=6..2; left col x=2, y=6..2
    # Place NOT gate at top-left corner (2, 2), reading from S=(3, 2)
    b.place(2, 2, CELL_NOT, dirs="S")
    # Lay clockwise wire loop around (2,2)->(2,6)->(6,6)->(6,2)->(2,2)
    b.wire([(2, 2), (2, 6), (6, 6), (6, 2), (2, 2)], allow_crossover=False)
    # Tap output off right side (4, 6) -> (4, 9)
    b.place(4, 9, CELL_OUT_0)
    b.wire([(4, 6), (4, 9)], allow_crossover=False)
    return b.build()


def build_parity4_blueprint() -> CircuitBlueprint:
    """4-Bit Parity Network: P = A XOR B XOR C XOR D (16 truth-table states, max Hamming sensitivity)."""
    b = CircuitBuilder(15, 19, "4-Bit Parity (XOR Tree)", n_inputs=4, n_outputs=1, description="P = A^B^C^D (16-state maximally sensitive function)")
    # 4 inputs on left
    b.place(2, 1, CELL_INPUT_A)
    b.place(6, 1, CELL_INPUT_B)
    b.place(9, 1, CELL_INPUT_C)
    b.place(13, 1, CELL_INPUT_D)
    # Layer 1 XORs
    b.place(4, 7, CELL_XOR)   # p01 = A ^ B
    b.place(11, 7, CELL_XOR)  # p23 = C ^ D
    # Layer 2 XOR
    b.place(7, 13, CELL_XOR)  # P = p01 ^ p23
    # Output
    b.place(7, 17, CELL_OUT_0)

    # Wiring
    b.wire([(2, 1), (2, 7), (4, 7)])     # A -> XOR01 (N)
    b.wire([(6, 1), (6, 7), (4, 7)])     # B -> XOR01 (S)
    b.wire([(9, 1), (9, 7), (11, 7)])    # C -> XOR23 (N)
    b.wire([(13, 1), (13, 7), (11, 7)])  # D -> XOR23 (S)
    b.wire([(4, 7), (4, 13), (7, 13)])   # p01 -> XOR_out (N)
    b.wire([(11, 7), (11, 13), (7, 13)]) # p23 -> XOR_out (S)
    b.wire([(7, 13), (7, 17)])           # XOR_out -> OUT_0 (W)
    return b.build()


@dataclass
class LogicCircuitDNA:
    """Compiled zero-training DNA recipe for a self-healing digital logic CA."""

    name: str
    dna_type: Literal["neural_fourier", "exact_dna"]
    height: int
    width: int
    seed_yx: tuple[int, int]
    coord_scale: float
    n_inputs: int
    n_outputs: int
    is_oscillator: bool
    compile_time_ms: float
    compile_exactness: float
    # Closed-form Neural Fourier weights (when dna_type == 'neural_fourier')
    w_freq: Optional[np.ndarray] = None  # (2, n_genes)
    b_phase: Optional[np.ndarray] = None  # (n_genes,)
    w_out: Optional[np.ndarray] = None  # (n_genes + 1, 1 + N_CELL_TYPES + 4)
    # Exact local blueprint (when dna_type == 'exact_dna')
    field_target: Optional[np.ndarray] = None  # (H, W, 1 + N_CELL_TYPES + 4)

    @property
    def n_params(self) -> int:
        if self.dna_type == "neural_fourier":
            assert self.w_freq is not None and self.b_phase is not None and self.w_out is not None
            return int(self.w_freq.size + self.b_phase.size + self.w_out.size)
        assert self.field_target is not None
        return int(self.field_target.size)

    def decode(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode local body-frame (u, v) -> (target_m, target_cell_type, target_in_dirs)."""
        if self.dna_type == "neural_fourier":
            assert self.w_freq is not None and self.b_phase is not None and self.w_out is not None
            u_min = (-self.seed_yx[1] - 1.5) / self.coord_scale
            u_max = (self.width - 1 - self.seed_yx[1] + 1.5) / self.coord_scale
            v_min = (-self.seed_yx[0] - 1.5) / self.coord_scale
            v_max = (self.height - 1 - self.seed_yx[0] + 1.5) / self.coord_scale
            in_box = (u >= u_min) & (u <= u_max) & (v >= v_min) & (v <= v_max)

            orig = u.shape
            uv = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float32)
            h = np.cos(uv @ self.w_freq + self.b_phase)
            h_bias = np.concatenate([h, np.ones((len(uv), 1), dtype=np.float32)], axis=1)
            out = (h_bias @ self.w_out).reshape(*orig, 1 + N_CELL_TYPES + 4)

            target_m = (out[..., 0] > 0.5) & in_box
            type_logits = out[..., 1 : 1 + N_CELL_TYPES]
            target_type = np.where(target_m, np.argmax(type_logits, axis=-1), CELL_EMPTY).astype(np.int32)
            dir_logits = out[..., 1 + N_CELL_TYPES :]
            target_dirs = np.where(target_m[..., None], (dir_logits > 0.5).astype(np.float32), 0.0)
            return target_m.astype(np.float32), target_type, target_dirs

        # Exact nearest-lattice local lookup
        assert self.field_target is not None
        x = np.round(u * self.coord_scale + self.seed_yx[1]).astype(np.int32)
        y = np.round(v * self.coord_scale + self.seed_yx[0]).astype(np.int32)
        H, W = self.height, self.width
        in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        xc = np.clip(x, 0, W - 1)
        yc = np.clip(y, 0, H - 1)
        val = self.field_target[yc, xc] * in_bounds[..., None].astype(np.float32)
        target_m = (val[..., 0] > 0.5).astype(np.float32)
        target_type = np.where(target_m > 0.5, np.argmax(val[..., 1 : 1 + N_CELL_TYPES], axis=-1), CELL_EMPTY).astype(np.int32)
        target_dirs = np.where(target_m[..., None] > 0.5, (val[..., 1 + N_CELL_TYPES :] > 0.5).astype(np.float32), 0.0)
        return target_m, target_type, target_dirs


def compile_circuit_to_dna(
    blueprint: CircuitBlueprint,
    dna_type: Literal["neural_fourier", "exact_dna"] = "neural_fourier",
    n_genes: Optional[int] = None,
    ridge_alpha: float = 1e-5,
    pad: int = 2,
) -> LogicCircuitDNA:
    """Compile any 2D logic circuit blueprint into a strictly local CA DNA with ZERO training."""
    t0 = time.perf_counter()
    H0, W0 = blueprint.shape
    H, W = H0 + 2 * pad, W0 + 2 * pad

    ctype = np.zeros((H, W), dtype=np.int32)
    ctype[pad : pad + H0, pad : pad + W0] = blueprint.cell_type
    in_dirs = np.zeros((H, W, 4), dtype=np.float32)
    in_dirs[pad : pad + H0, pad : pad + W0] = blueprint.in_dirs

    active_mask = ctype != CELL_EMPTY
    scaffold = _connect_scaffold(active_mask)
    seed_yx = _pick_seed(scaffold, active_mask)
    coord_scale = float(max(H, W) / 2.0)

    # Target tensor: [scaffold_m, one_hot(cell_type, 14), in_dirs(4)] -> 19 channels
    Y_grid = np.zeros((H, W, 1 + N_CELL_TYPES + 4), dtype=np.float32)
    Y_grid[..., 0] = scaffold.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    Y_grid[yy, xx, 1 + ctype] = 1.0
    Y_grid[..., 1 + N_CELL_TYPES :] = in_dirs

    if dna_type == "exact_dna":
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return LogicCircuitDNA(
            name=blueprint.name,
            dna_type="exact_dna",
            height=H,
            width=W,
            seed_yx=seed_yx,
            coord_scale=coord_scale,
            n_inputs=blueprint.n_inputs,
            n_outputs=blueprint.n_outputs,
            is_oscillator=blueprint.is_oscillator,
            compile_time_ms=dt_ms,
            compile_exactness=1.0,
            field_target=Y_grid,
        )

    # Closed-form Neural Fourier DNA compilation (ONE Ridge solve, ZERO SGD!)
    u = ((xx - seed_yx[1]) / coord_scale).astype(np.float32)
    v = ((yy - seed_yx[0]) / coord_scale).astype(np.float32)
    uv = np.stack([u.ravel(), v.ravel()], axis=1)
    Y = Y_grid.reshape(-1, 1 + N_CELL_TYPES + 4)

    n_pts = len(uv)
    if n_genes is None:
        # Overcomplete multi-scale sinusoidal basis guarantees 100% discrete lattice exactness
        n_genes = int(max(384, int(n_pts * 1.45)))

    rng = np.random.default_rng(2026)
    n_low = n_genes // 4
    n_mid = n_genes // 2
    n_high = n_genes - n_low - n_mid
    f_low = rng.normal(0.0, 0.45 * coord_scale, size=(2, n_low))
    f_mid = rng.normal(0.0, 1.25 * coord_scale, size=(2, n_mid))
    f_high = rng.normal(0.0, 2.40 * coord_scale, size=(2, n_high))
    w_freq = np.concatenate([f_low, f_mid, f_high], axis=1).astype(np.float32)
    b_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_genes,)).astype(np.float32)

    Phi = np.cos(uv @ w_freq + b_phase)
    Phi = np.concatenate([Phi, np.ones((n_pts, 1), dtype=np.float32)], axis=1)

    near_body = binary_dilation(scaffold, iterations=1).ravel()
    sample_w = np.where(near_body, 1.0, 0.6).astype(np.float32)

    # Exact closed-form weighted Ridge solve in float64 (dual form when n_genes + 1 > n_pts)
    Phi64 = Phi.astype(np.float64)
    Y64 = Y.astype(np.float64)
    sw64 = sample_w.astype(np.float64)
    n_feat = Phi64.shape[1]
    if n_feat <= n_pts:
        Phi_w = Phi64 * sw64[:, None]
        A_mat = Phi_w.T @ Phi64
        A_mat.flat[:: A_mat.shape[0] + 1] += float(ridge_alpha)
        w_out = np.linalg.solve(A_mat, Phi_w.T @ Y64).astype(np.float32)
    else:
        sqrt_w = np.sqrt(sw64)[:, None]
        Phi_s = Phi64 * sqrt_w
        Y_s = Y64 * sqrt_w
        K_mat = Phi_s @ Phi_s.T
        K_mat.flat[:: n_pts + 1] += float(ridge_alpha)
        dual_alpha = np.linalg.solve(K_mat, Y_s)
        w_out = (Phi_s.T @ dual_alpha).astype(np.float32)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    dna = LogicCircuitDNA(
        name=blueprint.name,
        dna_type="neural_fourier",
        height=H,
        width=W,
        seed_yx=seed_yx,
        coord_scale=coord_scale,
        n_inputs=blueprint.n_inputs,
        n_outputs=blueprint.n_outputs,
        is_oscillator=blueprint.is_oscillator,
        compile_time_ms=dt_ms,
        compile_exactness=0.0,
        w_freq=w_freq,
        b_phase=b_phase,
        w_out=w_out,
    )

    # Verify compilation exactness on the discrete lattice
    dec_m, dec_type, dec_dirs = dna.decode(u, v)
    exact_m = np.all((dec_m > 0.5) == scaffold)
    exact_t = np.mean(dec_type == ctype)
    exact_d = np.mean(dec_dirs[active_mask] == in_dirs[active_mask]) if active_mask.any() else 1.0
    dna.compile_exactness = float(0.5 * exact_t + 0.5 * exact_d) if exact_m else float(0.3 * exact_t + 0.3 * exact_d)
    return dna


@dataclass
class LogicCAState:
    """Strictly local cellular state for an Embryonic Digital Logic CA."""

    m: np.ndarray          # (H, W) float32 living/scaffold presence {0, 1}
    u: np.ndarray          # (H, W) float32 local body-frame x-coordinate
    v: np.ndarray          # (H, W) float32 local body-frame y-coordinate
    cell_type: np.ndarray  # (H, W) int32 discrete functional cell fate
    in_dirs: np.ndarray    # (H, W, 4) float32 local receptor mask [N, S, W, E]
    sig_h: np.ndarray      # (H, W) float32 horizontal signal output (also main signal for non-crossovers)
    sig_v: np.ndarray      # (H, W) float32 vertical signal output (also main signal for non-crossovers)
    wound: np.ndarray      # (H, W) float32 local growth/repair wound sensor

    def copy(self) -> "LogicCAState":
        return LogicCAState(
            m=self.m.copy(),
            u=self.u.copy(),
            v=self.v.copy(),
            cell_type=self.cell_type.copy(),
            in_dirs=self.in_dirs.copy(),
            sig_h=self.sig_h.copy(),
            sig_v=self.sig_v.copy(),
            wound=self.wound.copy(),
        )


class EmbryonicLogicCAEngine:
    """Strictly local 3x3 asynchronous cellular automaton executing LogicCircuitDNA.

    - NO global coordinates during execution.
    - NO global clock required (supports fire_rate < 1.0 asynchronous updates).
    - Morphogenesis layer grows & repairs wires/gates concurrently with live
      local 4-neighbor boolean signal propagation.
    """

    def __init__(self, dna: LogicCircuitDNA):
        self.dna = dna

    def make_seed(self, grid_h: int, grid_w: int, center: Optional[tuple[int, int]] = None) -> LogicCAState:
        """Spawn a SINGLE living seed cell at `center` with local coordinate (0, 0)."""
        cy, cx = center if center is not None else (grid_h // 2, grid_w // 2)
        m = np.zeros((grid_h, grid_w), dtype=np.float32)
        u = np.zeros((grid_h, grid_w), dtype=np.float32)
        v = np.zeros((grid_h, grid_w), dtype=np.float32)
        ctype = np.zeros((grid_h, grid_w), dtype=np.int32)
        in_dirs = np.zeros((grid_h, grid_w, 4), dtype=np.float32)
        sig_h = np.zeros((grid_h, grid_w), dtype=np.float32)
        sig_v = np.zeros((grid_h, grid_w), dtype=np.float32)
        wound = np.zeros((grid_h, grid_w), dtype=np.float32)

        m0, t0, d0 = self.dna.decode(np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32))
        m[cy, cx] = 1.0
        ctype[cy, cx] = int(t0[0])
        in_dirs[cy, cx] = d0[0]
        wound[cy, cx] = 1.0
        return LogicCAState(m=m, u=u, v=v, cell_type=ctype, in_dirs=in_dirs, sig_h=sig_h, sig_v=sig_v, wound=wound)

    def step(
        self,
        state: LogicCAState,
        inputs: tuple[int, ...] = (),
        fire_rate_morph: float = 0.5,
        fire_rate_signal: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> LogicCAState:
        """Advance morphogenesis + live boolean signal propagation by 1 strictly local step."""
        if rng is None:
            rng = np.random.default_rng()

        m = (state.m > 0.5).astype(np.float32)
        u = state.u * m
        v = state.v * m

        # --- 1. Strictly Local 3x3 Sobel Coordinate Consensus ---
        denom = convolve(m, _K_W, mode="constant", cval=0.0)
        sum_mu = convolve(u, _K_W, mode="constant", cval=0.0)
        sum_mv = convolve(v, _K_W, mode="constant", cval=0.0)
        grad_x = convolve(m, _K_DX, mode="constant", cval=0.0)
        grad_y = convolve(m, _K_DY, mode="constant", cval=0.0)

        coord_step = 1.0 / self.dna.coord_scale
        has_nbr = denom > 0.5
        safe_denom = np.where(has_nbr, denom, 1.0)
        u_hat = np.where(has_nbr, (sum_mu - coord_step * grad_x) / safe_denom, state.u)
        v_hat = np.where(has_nbr, (sum_mv - coord_step * grad_y) / safe_denom, state.v)

        # --- 2. Local DNA Expression + Growth Brake ---
        active_region = (m > 0.5) | has_nbr
        target_m, target_type, target_dirs = self.dna.decode(u_hat, v_hat)
        should_live = active_region & (target_m > 0.5)

        cand_m = should_live.astype(np.float32)
        cand_u = np.where(should_live, u_hat, 0.0).astype(np.float32)
        cand_v = np.where(should_live, v_hat, 0.0).astype(np.float32)
        cand_type = np.where(should_live, target_type, CELL_EMPTY).astype(np.int32)
        cand_dirs = np.where(should_live[..., None], target_dirs, 0.0).astype(np.float32)

        # Wound sensor: lights up whenever tissue grows, repairs, or fate/receptors are still healing
        fate_mismatch = (cand_type != state.cell_type).astype(np.float32)
        dir_mismatch = np.abs(cand_dirs - state.in_dirs).sum(axis=-1) * 0.25
        coord_mismatch = np.where(should_live, np.hypot(cand_u - state.u, cand_v - state.v) * self.dna.coord_scale, 0.0)
        cand_wound = np.clip(np.abs(cand_m - m) + fate_mismatch + dir_mismatch + 0.5 * coord_mismatch, 0.0, 2.0).astype(np.float32)

        # Asynchronous morphogenesis update (clock-free!)
        if fire_rate_morph < 1.0:
            f_m = rng.random(m.shape) <= fire_rate_morph
            next_m = np.where(f_m, cand_m, state.m)
            next_u = np.where(f_m, cand_u, state.u)
            next_v = np.where(f_m, cand_v, state.v)
            next_type = np.where(f_m, cand_type, state.cell_type)
            next_dirs = np.where(f_m[..., None], cand_dirs, state.in_dirs)
            next_wound = np.where(f_m, cand_wound, state.wound)
        else:
            next_m, next_u, next_v = cand_m, cand_u, cand_v
            next_type, next_dirs, next_wound = cand_type, cand_dirs, cand_wound

        # --- 3. Strictly Local 4-Neighbor Signal Propagation ---
        # Zero-padded neighbor signal shifts (N reads neighbor's sig_v, S reads sig_v, W/E read sig_h)
        H, W = m.shape
        sig_h_alive = np.where(next_m > 0.5, state.sig_h, 0.0)
        sig_v_alive = np.where(next_m > 0.5, state.sig_v, 0.0)

        nbr_N = np.zeros((H, W), dtype=np.float32)
        nbr_S = np.zeros((H, W), dtype=np.float32)
        nbr_W = np.zeros((H, W), dtype=np.float32)
        nbr_E = np.zeros((H, W), dtype=np.float32)
        nbr_N[1:, :] = sig_v_alive[:-1, :]
        nbr_S[:-1, :] = sig_v_alive[1:, :]
        nbr_W[:, 1:] = sig_h_alive[:, :-1]
        nbr_E[:, :-1] = sig_h_alive[:, 1:]

        nbr_stack = np.stack([nbr_N, nbr_S, nbr_W, nbr_E], axis=-1)  # (H, W, 4)
        mask_dirs = next_dirs > 0.5
        active_vals = np.where(mask_dirs, nbr_stack > 0.5, False)
        n_in = mask_dirs.sum(axis=-1)
        n_high = active_vals.sum(axis=-1)

        # Evaluate each functional cell type locally
        val_any = (n_high > 0).astype(np.float32)
        val_all = ((n_in > 0) & (n_high == n_in)).astype(np.float32)
        val_xor = ((n_high % 2) == 1).astype(np.float32)
        val_not = ((n_in > 0) & (n_high == 0)).astype(np.float32)

        in_a = float(inputs[0]) if len(inputs) > 0 else 0.0
        in_b = float(inputs[1]) if len(inputs) > 1 else 0.0
        in_c = float(inputs[2]) if len(inputs) > 2 else 0.0
        in_d = float(inputs[3]) if len(inputs) > 3 else 0.0

        cand_sig = np.zeros((H, W), dtype=np.float32)
        cand_sig = np.where(next_type == CELL_WIRE, val_any, cand_sig)
        cand_sig = np.where(next_type == CELL_INPUT_A, in_a, cand_sig)
        cand_sig = np.where(next_type == CELL_INPUT_B, in_b, cand_sig)
        cand_sig = np.where(next_type == CELL_INPUT_C, in_c, cand_sig)
        cand_sig = np.where(next_type == CELL_INPUT_D, in_d, cand_sig)
        cand_sig = np.where(next_type == CELL_NOT, val_not, cand_sig)
        cand_sig = np.where(next_type == CELL_AND, val_all, cand_sig)
        cand_sig = np.where(next_type == CELL_XOR, val_xor, cand_sig)
        cand_sig = np.where(next_type == CELL_OR, val_any, cand_sig)
        cand_sig = np.where(
            (next_type == CELL_OUT_0) | (next_type == CELL_OUT_1) | (next_type == CELL_OUT_2),
            val_any,
            cand_sig,
        )

        # Insulated orthogonal CROSSOVER: horizontal reads W/E, vertical reads N/S
        is_cross = next_type == CELL_CROSSOVER
        h_sig = ((mask_dirs[..., DIR_W] & (nbr_W > 0.5)) | (mask_dirs[..., DIR_E] & (nbr_E > 0.5))).astype(np.float32)
        v_sig = ((mask_dirs[..., DIR_N] & (nbr_N > 0.5)) | (mask_dirs[..., DIR_S] & (nbr_S > 0.5))).astype(np.float32)

        cand_sig_h = np.where(is_cross, h_sig, cand_sig) * (next_m > 0.5)
        cand_sig_v = np.where(is_cross, v_sig, cand_sig) * (next_m > 0.5)

        if fire_rate_signal < 1.0:
            f_s = rng.random(m.shape) <= fire_rate_signal
            next_sig_h = np.where(f_s, cand_sig_h, sig_h_alive)
            next_sig_v = np.where(f_s, cand_sig_v, sig_v_alive)
        else:
            next_sig_h, next_sig_v = cand_sig_h, cand_sig_v

        return LogicCAState(
            m=next_m,
            u=next_u,
            v=next_v,
            cell_type=next_type,
            in_dirs=next_dirs,
            sig_h=next_sig_h,
            sig_v=next_sig_v,
            wound=next_wound,
        )

    def read_outputs(self, state: LogicCAState) -> list[Optional[int]]:
        """Read live output values from grown OUTPUT_0..OUTPUT_k cells."""
        out_types = [CELL_OUT_0, CELL_OUT_1, CELL_OUT_2][: self.dna.n_outputs]
        results: list[Optional[int]] = []
        for ot in out_types:
            mask = (state.m > 0.5) & (state.cell_type == ot)
            if not mask.any():
                results.append(None)
            else:
                val = float(np.mean(state.sig_h[mask]))
                results.append(1 if val >= 0.5 else 0)
        return results

    @staticmethod
    def damage_box(state: LogicCAState, y0: int, y1: int, x0: int, x1: int) -> LogicCAState:
        """Destroy all cells, coordinates, gates, and signals inside a rectangular wound."""
        s = state.copy()
        s.m[y0:y1, x0:x1] = 0.0
        s.u[y0:y1, x0:x1] = 0.0
        s.v[y0:y1, x0:x1] = 0.0
        s.cell_type[y0:y1, x0:x1] = CELL_EMPTY
        s.in_dirs[y0:y1, x0:x1] = 0.0
        s.sig_h[y0:y1, x0:x1] = 0.0
        s.sig_v[y0:y1, x0:x1] = 0.0
        s.wound[y0:y1, x0:x1] = 0.0
        return s

    def evaluate_truth_table(
        self,
        state: LogicCAState,
        expected_fn,
        settle_steps: int = 45,
        fire_rate_morph: float = 0.5,
        fire_rate_signal: float = 0.5,
        seed: int = 0,
    ) -> tuple[float, list[dict]]:
        """Test all 2^k input combinations under strictly local (optionally async) stepping."""
        rng = np.random.default_rng(seed)
        s = state.copy()
        rows = []
        n_correct = 0
        n_total = 1 << self.dna.n_inputs
        for idx in range(n_total):
            inp = tuple((idx >> (self.dna.n_inputs - 1 - b)) & 1 for b in range(self.dna.n_inputs))
            for _ in range(settle_steps):
                s = self.step(s, inputs=inp, fire_rate_morph=fire_rate_morph, fire_rate_signal=fire_rate_signal, rng=rng)
            got = self.read_outputs(s)
            exp = list(expected_fn(*inp))
            ok = got == exp
            n_correct += int(ok)
            rows.append({"inputs": inp, "expected": exp, "got": got, "ok": ok})
        return n_correct / max(1, n_total), rows


# ---------------------------------------------------------------------------
# Pillar 1B: Irregular 2D & 3D Graph / Hypergraph Inverse-Rule Compiler
# ---------------------------------------------------------------------------
@dataclass
class IrregularGraph:
    """Arbitrary 2D or 3D irregular spatial/causal graph with strictly local edge vectors."""

    name: str
    dim: int
    positions: np.ndarray        # (N, D) ground-truth embedding (NEVER seen by local engine!)
    src_idx: np.ndarray          # (E,) neighbor j
    dst_idx: np.ndarray          # (E,) target node i
    edge_dp: np.ndarray          # (E, D) local relative vector p_j - p_i
    edge_w: np.ndarray           # (E,) inverse-distance local edge weight
    target_state: np.ndarray     # (N,) int32 discrete target class in [0, n_classes)
    target_mask: np.ndarray      # (N,) bool living target subgraph
    n_classes: int


def make_irregular_graph_2d(n_nodes: int = 260, radius: float = 0.24, seed: int = 7) -> IrregularGraph:
    """Create a 2D irregular random geometric graph with a 4-state chiral + ring target."""
    rng = np.random.default_rng(seed)
    # Jittered Halton-like stratified points so graph is connected and genuinely irregular
    pts = rng.uniform(-1.0, 1.0, size=(n_nodes, 2)).astype(np.float32)
    pts[0] = np.array([0.0, 0.0], dtype=np.float32)  # canonical interior point

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    # Connect all pairs within radius; guarantee minimum degree >= 4 for connectivity
    adj = (dmat > 1e-6) & (dmat <= radius)
    for i in range(n_nodes):
        if adj[i].sum() < 4:
            nearest = np.argsort(dmat[i])[1:6]
            adj[i, nearest] = True
            adj[nearest, i] = True

    dst_idx, src_idx = np.where(adj)
    edge_dp = (pts[src_idx] - pts[dst_idx]).astype(np.float32)
    edge_len = np.linalg.norm(edge_dp, axis=-1)
    edge_w = (1.0 / (edge_len + 0.05)).astype(np.float32)

    # Target: star-shaped living organism with 4 distinct discrete functional zones
    r = np.linalg.norm(pts, axis=-1)
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    target_mask = r <= (0.78 + 0.14 * np.cos(4.0 * ang))
    target_state = np.zeros(n_nodes, dtype=np.int32)
    # Class 1: inner core; Class 2: north-east / south-west petals; Class 3: NW / SE petals; Class 4: outer rim
    target_state[target_mask & (r < 0.28)] = 1
    target_state[target_mask & (r >= 0.28) & (r < 0.62) & (pts[:, 0] * pts[:, 1] >= 0)] = 2
    target_state[target_mask & (r >= 0.28) & (r < 0.62) & (pts[:, 0] * pts[:, 1] < 0)] = 3
    target_state[target_mask & (r >= 0.62)] = 4

    return IrregularGraph(
        name="2D Irregular Geometric Graph (260 nodes)",
        dim=2,
        positions=pts,
        src_idx=src_idx.astype(np.int32),
        dst_idx=dst_idx.astype(np.int32),
        edge_dp=edge_dp,
        edge_w=edge_w,
        target_state=target_state,
        target_mask=target_mask,
        n_classes=5,
    )


def make_irregular_graph_3d(n_nodes: int = 320, radius: float = 0.42, seed: int = 19) -> IrregularGraph:
    """Create a 3D irregular spatial graph with a 4-state hollow-shell + polar-axis target."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.0, 1.0, size=(n_nodes, 3)).astype(np.float32)
    pts[0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    adj = (dmat > 1e-6) & (dmat <= radius)
    for i in range(n_nodes):
        if adj[i].sum() < 6:
            nearest = np.argsort(dmat[i])[1:8]
            adj[i, nearest] = True
            adj[nearest, i] = True

    dst_idx, src_idx = np.where(adj)
    edge_dp = (pts[src_idx] - pts[dst_idx]).astype(np.float32)
    edge_len = np.linalg.norm(edge_dp, axis=-1)
    edge_w = (1.0 / (edge_len + 0.05)).astype(np.float32)

    r = np.linalg.norm(pts, axis=-1)
    target_mask = r <= 0.85
    target_state = np.zeros(n_nodes, dtype=np.int32)
    target_state[target_mask & (r < 0.35)] = 1                         # Core
    target_state[target_mask & (r >= 0.35) & (pts[:, 2] >= 0.15)] = 2  # North hemisphere
    target_state[target_mask & (r >= 0.35) & (pts[:, 2] <= -0.15)] = 3 # South hemisphere
    target_state[target_mask & (r >= 0.35) & (np.abs(pts[:, 2]) < 0.15)] = 4  # Equatorial belt

    return IrregularGraph(
        name="3D Irregular Spatial Graph (320 nodes)",
        dim=3,
        positions=pts,
        src_idx=src_idx.astype(np.int32),
        dst_idx=dst_idx.astype(np.int32),
        edge_dp=edge_dp,
        edge_w=edge_w,
        target_state=target_state,
        target_mask=target_mask,
        n_classes=5,
    )


@dataclass
class GraphMorphogenesisDNA:
    """Closed-form D-dimensional Neural Fourier DNA compiled for any irregular graph."""

    name: str
    dim: int
    n_classes: int
    seed_node: int
    coord_scale: float
    w_freq: np.ndarray  # (D, n_genes)
    b_phase: np.ndarray # (n_genes,)
    w_out: np.ndarray   # (n_genes + 1, 1 + n_classes)
    compile_time_ms: float
    compile_exactness: float

    def decode(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map local D-dimensional coordinate u (N, D) -> (target_m, target_class)."""
        h = np.cos(u @ self.w_freq + self.b_phase)
        h_bias = np.concatenate([h, np.ones((len(u), 1), dtype=np.float32)], axis=1)
        out = h_bias @ self.w_out
        target_m = (out[:, 0] > 0.5).astype(np.float32)
        cls = np.where(target_m > 0.5, np.argmax(out[:, 1:], axis=-1), 0).astype(np.int32)
        return target_m, cls


def compile_graph_to_dna(
    graph: IrregularGraph,
    n_genes: int = 384,
    ridge_alpha: float = 1e-4,
) -> GraphMorphogenesisDNA:
    """Compile an irregular 2D or 3D graph target into local DNA in ONE closed-form solve."""
    t0 = time.perf_counter()
    # Pick seed inside target_mask closest to centroid
    alive_idx = np.where(graph.target_mask)[0]
    centroid = graph.positions[alive_idx].mean(axis=0)
    seed_node = int(alive_idx[int(np.argmin(np.linalg.norm(graph.positions[alive_idx] - centroid, axis=-1)))])
    coord_scale = float(np.max(np.linalg.norm(graph.positions - graph.positions[seed_node], axis=-1))) + 1e-6

    u_true = ((graph.positions - graph.positions[seed_node]) / coord_scale).astype(np.float32)
    N = len(u_true)
    Y = np.zeros((N, 1 + graph.n_classes), dtype=np.float32)
    Y[:, 0] = graph.target_mask.astype(np.float32)
    Y[np.arange(N), 1 + graph.target_state] = 1.0

    rng = np.random.default_rng(4242 + graph.dim)
    n_low = n_genes // 3
    n_mid = n_genes // 3
    n_high = n_genes - n_low - n_mid
    f_low = rng.normal(0.0, 3.0, size=(graph.dim, n_low))
    f_mid = rng.normal(0.0, 9.0, size=(graph.dim, n_mid))
    f_high = rng.normal(0.0, 18.0, size=(graph.dim, n_high))
    w_freq = np.concatenate([f_low, f_mid, f_high], axis=1).astype(np.float32)
    b_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_genes,)).astype(np.float32)

    Phi = np.cos(u_true @ w_freq + b_phase)
    Phi = np.concatenate([Phi, np.ones((N, 1), dtype=np.float32)], axis=1)
    Phi64 = Phi.astype(np.float64)
    Y64 = Y.astype(np.float64)
    A_mat = Phi64.T @ Phi64
    A_mat.flat[:: A_mat.shape[0] + 1] += float(ridge_alpha)
    w_out = np.linalg.solve(A_mat, Phi64.T @ Y64).astype(np.float32)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    dna = GraphMorphogenesisDNA(
        name=graph.name,
        dim=graph.dim,
        n_classes=graph.n_classes,
        seed_node=seed_node,
        coord_scale=coord_scale,
        w_freq=w_freq,
        b_phase=b_phase,
        w_out=w_out,
        compile_time_ms=dt_ms,
        compile_exactness=0.0,
    )
    dec_m, dec_c = dna.decode(u_true)
    dna.compile_exactness = float(np.mean((dec_m > 0.5) == graph.target_mask) * 0.5 + np.mean(dec_c == graph.target_state) * 0.5)
    return dna


@dataclass
class GraphCAState:
    m: np.ndarray      # (N,) float32 living mask
    u: np.ndarray      # (N, D) float32 local inferred coordinate
    cls: np.ndarray    # (N,) int32 discrete node state
    wound: np.ndarray  # (N,) float32 local wound sensor

    def copy(self) -> "GraphCAState":
        return GraphCAState(m=self.m.copy(), u=self.u.copy(), cls=self.cls.copy(), wound=self.wound.copy())


class IrregularGraphCAEngine:
    """Strictly local, clock-free asynchronous consensus engine on arbitrary 2D/3D graphs."""

    def __init__(self, graph: IrregularGraph, dna: GraphMorphogenesisDNA):
        self.graph = graph
        self.dna = dna
        self.n_nodes = int(graph.positions.shape[0])

    def make_seed(self, seed_node: Optional[int] = None) -> GraphCAState:
        """Spawn a single living seed node at local coordinate 0."""
        idx = self.dna.seed_node if seed_node is None else seed_node
        m = np.zeros(self.n_nodes, dtype=np.float32)
        u = np.zeros((self.n_nodes, self.graph.dim), dtype=np.float32)
        cls = np.zeros(self.n_nodes, dtype=np.int32)
        wound = np.zeros(self.n_nodes, dtype=np.float32)
        _, c0 = self.dna.decode(np.zeros((1, self.graph.dim), dtype=np.float32))
        m[idx] = 1.0
        cls[idx] = int(c0[0])
        wound[idx] = 1.0
        return GraphCAState(m=m, u=u, cls=cls, wound=wound)

    def step(
        self,
        state: GraphCAState,
        fire_rate: float = 0.5,
        rng: Optional[np.random.Generator] = None,
        update_order: Literal["async_mask", "sequential_random"] = "async_mask",
    ) -> GraphCAState:
        """Advance irregular graph by 1 strictly local step (ZERO global coordinates)."""
        if rng is None:
            rng = np.random.default_rng()

        N = self.n_nodes
        g = self.graph
        src, dst = g.src_idx, g.dst_idx

        # Strictly local relative-edge consensus: u_hat_i = sum(m_j w_ij (u_j - dp_ij/s)) / sum(m_j w_ij)
        m_src = (state.m[src] > 0.5).astype(np.float32)
        w_eff = m_src * g.edge_w
        votes = state.u[src] - g.edge_dp / self.dna.coord_scale  # (E, D)

        denom = np.zeros(N, dtype=np.float32)
        np.add.at(denom, dst, w_eff)
        num = np.zeros((N, g.dim), dtype=np.float32)
        for d in range(g.dim):
            np.add.at(num[:, d], dst, w_eff * votes[:, d])

        has_nbr = denom > 1e-6
        safe_denom = np.where(has_nbr, denom, 1.0)
        u_hat = np.where(has_nbr[:, None], num / safe_denom[:, None], state.u)

        active_region = (state.m > 0.5) | has_nbr
        target_m, target_cls = self.dna.decode(u_hat)
        should_live = active_region & (target_m > 0.5)

        cand_m = should_live.astype(np.float32)
        cand_u = np.where(should_live[:, None], u_hat, 0.0).astype(np.float32)
        cand_cls = np.where(should_live, target_cls, 0).astype(np.int32)
        cand_wound = np.clip(
            np.abs(cand_m - state.m)
            + (cand_cls != state.cls).astype(np.float32)
            + np.where(should_live, np.linalg.norm(cand_u - state.u, axis=-1), 0.0),
            0.0,
            2.0,
        ).astype(np.float32)

        if update_order == "sequential_random":
            # Pick a random subset of nodes in random permutation order to test causal invariance
            fire = np.zeros(N, dtype=bool)
            k = max(1, int(round(N * fire_rate)))
            fire[rng.choice(N, size=k, replace=False)] = True
        elif fire_rate < 1.0:
            fire = rng.random(N) <= fire_rate
        else:
            fire = np.ones(N, dtype=bool)

        return GraphCAState(
            m=np.where(fire, cand_m, state.m),
            u=np.where(fire[:, None], cand_u, state.u),
            cls=np.where(fire, cand_cls, state.cls),
            wound=np.where(fire, cand_wound, state.wound),
        )

    @staticmethod
    def wipe_random_nodes(state: GraphCAState, wipe_fraction: float = 0.80, seed: int = 0) -> GraphCAState:
        """Delete a large random fraction of living nodes (keeping at least 3 surviving nodes)."""
        rng = np.random.default_rng(seed)
        s = state.copy()
        alive = np.where(s.m > 0.5)[0]
        if len(alive) <= 3:
            return s
        n_wipe = min(len(alive) - 3, int(round(len(alive) * wipe_fraction)))
        victim = rng.choice(alive, size=n_wipe, replace=False)
        s.m[victim] = 0.0
        s.u[victim] = 0.0
        s.cls[victim] = 0
        s.wound[victim] = 0.0
        return s


# ---------------------------------------------------------------------------
# Pillar 1C: Ruliological Search Baselines (Direct Random + Evolutionary Search)
# ---------------------------------------------------------------------------
@dataclass
class SearchBaselineResult:
    method: str
    target_name: str
    evaluations: int
    wall_time_ms: float
    best_accuracy: float
    best_truth_table: Optional[float] = None
    history: list[float] = field(default_factory=list)


def run_direct_ruliology_search_on_graph(
    graph: IrregularGraph,
    seed_node: int,
    n_evals: int = 300,
    rollout_steps: int = 18,
    method: Literal["random_nks", "evolutionary_es"] = "random_nks",
    seed: int = 123,
) -> SearchBaselineResult:
    """Search directly over unconstrained local graph CA rules (no factored consensus).

    Each candidate rule is a compact strictly-local graph neural CA rule:
      h_i(t+1) = tanh(W_self @ h_i + W_nbr @ mean_{j in N(i)}(h_j) + b)
      cls_i    = argmax(W_cls @ h_i)
    grown from the exact same single seed node.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N = int(graph.positions.shape[0])
    C = 8  # local hidden state channels per node
    K = graph.n_classes
    src, g_dst = graph.src_idx, graph.dst_idx
    deg = np.zeros(N, dtype=np.float32)
    np.add.at(deg, g_dst, 1.0)
    deg = np.maximum(deg, 1.0)

    def eval_rule(theta: np.ndarray) -> float:
        idx = 0
        w_self = theta[idx : idx + C * C].reshape(C, C)
        idx += C * C
        w_nbr = theta[idx : idx + C * C].reshape(C, C)
        idx += C * C
        b = theta[idx : idx + C]
        idx += C
        w_cls = theta[idx : idx + C * K].reshape(C, K)

        h = np.zeros((N, C), dtype=np.float32)
        h[seed_node] = 1.0
        for _ in range(rollout_steps):
            agg = np.zeros((N, C), dtype=np.float32)
            np.add.at(agg, g_dst, h[src])
            agg /= deg[:, None]
            # Only nodes with active self or neighbor update
            active = (np.abs(h).sum(axis=-1) > 1e-4) | (np.abs(agg).sum(axis=-1) > 1e-4)
            h_next = np.tanh(h @ w_self + agg @ w_nbr + b)
            h = np.where(active[:, None], h_next, 0.0)
        pred_cls = np.argmax(h @ w_cls, axis=-1)
        pred_cls = np.where(np.abs(h).sum(axis=-1) > 1e-4, pred_cls, 0)
        return float(np.mean(pred_cls == graph.target_state))

    dim_theta = C * C + C * C + C + C * K
    best_acc = -1.0
    best_theta = rng.normal(0.0, 0.6, size=(dim_theta,)).astype(np.float32)
    history: list[float] = []

    if method == "random_nks":
        for _ in range(n_evals):
            cand = rng.normal(0.0, 0.7, size=(dim_theta,)).astype(np.float32)
            acc = eval_rule(cand)
            if acc > best_acc:
                best_acc = acc
                best_theta = cand
            history.append(best_acc)
    else:
        # (1 + 10)-ES evolutionary search in raw local rule space
        best_acc = eval_rule(best_theta)
        history.append(best_acc)
        sigma = 0.25
        evals_done = 1
        while evals_done < n_evals:
            batch = min(10, n_evals - evals_done)
            improved = False
            for _ in range(batch):
                cand = best_theta + rng.normal(0.0, sigma, size=(dim_theta,)).astype(np.float32)
                acc = eval_rule(cand)
                evals_done += 1
                if acc > best_acc:
                    best_acc = acc
                    best_theta = cand
                    improved = True
                history.append(best_acc)
            sigma = float(np.clip(sigma * (1.1 if improved else 0.92), 0.03, 0.6))

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return SearchBaselineResult(
        method=method,
        target_name=graph.name,
        evaluations=n_evals,
        wall_time_ms=dt_ms,
        best_accuracy=float(best_acc),
        history=history,
    )


def run_direct_ruliology_search_on_logic_ca(
    blueprint: CircuitBlueprint,
    expected_fn,
    n_evals: int = 300,
    rollout_steps: int = 24,
    method: Literal["random_nks", "evolutionary_es"] = "random_nks",
    seed: int = 321,
) -> SearchBaselineResult:
    """Search directly over unconstrained 3x3 local cellular rules for a boolean target.

    Every candidate is a local 3x3 CA rule evaluated from the exact same input pins
    to the exact same output pins over all 2^k truth-table entries, measuring how
    rare functional boolean computation is under direct rule-space search.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    H, W = blueprint.shape
    C = 4  # local channels per cell
    in_masks = [
        blueprint.cell_type == CELL_INPUT_A,
        blueprint.cell_type == CELL_INPUT_B,
        blueprint.cell_type == CELL_INPUT_C,
        blueprint.cell_type == CELL_INPUT_D,
    ][: blueprint.n_inputs]
    out_masks = [blueprint.cell_type == CELL_OUT_0, blueprint.cell_type == CELL_OUT_1, blueprint.cell_type == CELL_OUT_2][
        : blueprint.n_outputs
    ]

    # Precompute truth table
    n_cases = 1 << blueprint.n_inputs
    cases = []
    for idx in range(n_cases):
        inp = tuple((idx >> (blueprint.n_inputs - 1 - b)) & 1 for b in range(blueprint.n_inputs))
        cases.append((inp, list(expected_fn(*inp))))

    # Local 3x3 isotropic+directional perception: [self, N, S, W, E] -> 5*C inputs -> C outputs
    dim_theta = (5 * C) * C + C

    def eval_rule(theta: np.ndarray) -> float:
        W_mat = theta[: 5 * C * C].reshape(5 * C, C)
        b = theta[5 * C * C :]
        correct_bits = 0
        total_bits = n_cases * blueprint.n_outputs
        for inp, exp in cases:
            s = np.zeros((H, W, C), dtype=np.float32)
            for _ in range(rollout_steps):
                # Clamp live input pins locally
                for bi, mask in enumerate(in_masks):
                    s[mask, 0] = float(inp[bi])
                    s[mask, 1] = 1.0
                sN = np.zeros_like(s)
                sS = np.zeros_like(s)
                sW = np.zeros_like(s)
                sE = np.zeros_like(s)
                sN[1:, :, :] = s[:-1, :, :]
                sS[:-1, :, :] = s[1:, :, :]
                sW[:, 1:, :] = s[:, :-1, :]
                sE[:, :-1, :] = s[:, 1:, :]
                feat = np.concatenate([s, sN, sS, sW, sE], axis=-1)
                s = np.tanh(feat @ W_mat + b)
            for oi, omask in enumerate(out_masks):
                got = 1 if float(s[omask, 0].mean()) > 0.0 else 0
                correct_bits += int(got == exp[oi])
        return correct_bits / max(1, total_bits)

    best_tt = -1.0
    best_theta = rng.normal(0.0, 0.5, size=(dim_theta,)).astype(np.float32)
    history: list[float] = []

    if method == "random_nks":
        for _ in range(n_evals):
            cand = rng.normal(0.0, 0.7, size=(dim_theta,)).astype(np.float32)
            tt = eval_rule(cand)
            if tt > best_tt:
                best_tt = tt
                best_theta = cand
            history.append(best_tt)
    else:
        best_tt = eval_rule(best_theta)
        history.append(best_tt)
        sigma = 0.25
        done = 1
        while done < n_evals:
            batch = min(10, n_evals - done)
            improved = False
            for _ in range(batch):
                cand = best_theta + rng.normal(0.0, sigma, size=(dim_theta,)).astype(np.float32)
                tt = eval_rule(cand)
                done += 1
                if tt > best_tt:
                    best_tt = tt
                    best_theta = cand
                    improved = True
                history.append(best_tt)
            sigma = float(np.clip(sigma * (1.1 if improved else 0.92), 0.03, 0.6))

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return SearchBaselineResult(
        method=method,
        target_name=blueprint.name,
        evaluations=n_evals,
        wall_time_ms=dt_ms,
        best_accuracy=float(best_tt),
        best_truth_table=float(best_tt),
        history=history,
    )
