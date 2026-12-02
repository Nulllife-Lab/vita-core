"""6-Task ARC-Style Unknown-Rule Visual World-Model Benchmark Suite.

Every task provides ONLY 3 (input, output) training example grids + unseen test grids.
Colors are integers in 0..9 (0 = background/empty).

Tasks cover 6 genuinely distinct world-model & reasoning categories:
  1. object_outline    : Local morphological halo around colored shapes (System 1 easy)
  2. cavity_fill       : Topological enclosed-hole flood fill (needs enclosure sense)
  3. symmetry_complete : Global horizontal mirror completion of partial sprites
  4. laser_bridges     : Long-range aligned same-color pixel beam projection
  5. gravity_fall      : Multi-step physical falling blocks onto floor/stack
  6. pattern_repair    : Repeating 2D tiling with missing occluded cutout & noise
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.ndimage import binary_dilation, label


@dataclass
class VisualTask:
    """Few-shot visual world-model task: train_pairs (3 examples) + test_pairs (unseen)."""

    name: str
    category: str
    train_pairs: list[tuple[np.ndarray, np.ndarray]]
    test_pairs: list[tuple[np.ndarray, np.ndarray]]


def _gen_object_outline(rng: np.random.Generator, size: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Rule: Surround every blue (1) shape with a 1-px 4-connected yellow (4) outline."""
    inp = np.zeros((size, size), dtype=np.int32)
    for _ in range(int(rng.integers(2, 4))):
        h, w = int(rng.integers(2, 4)), int(rng.integers(2, 4))
        y = int(rng.integers(1, size - h - 1))
        x = int(rng.integers(1, size - w - 1))
        inp[y : y + h, x : x + w] = 1
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    halo = binary_dilation(inp == 1, structure=struct) & (inp == 0)
    out = inp.copy()
    out[halo] = 4
    return inp, out


def _gen_cavity_fill(rng: np.random.Generator, size: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Rule: Fill interior cavities enclosed by red (2) walls with green (3); leave outside empty."""
    inp = np.zeros((size, size), dtype=np.int32)
    for _ in range(int(rng.integers(1, 3))):
        h, w = int(rng.integers(4, 7)), int(rng.integers(4, 7))
        y = int(rng.integers(1, size - h))
        x = int(rng.integers(1, size - w))
        # Draw hollow rectangle
        inp[y : y + h, x] = 2
        inp[y : y + h, x + w - 1] = 2
        inp[y, x : x + w] = 2
        inp[y + h - 1, x : x + w] = 2
        # Clear interior in case of overlap
        inp[y + 1 : y + h - 1, x + 1 : x + w - 1] = 0
    # Add an open U-shape (NOT enclosed -> must NOT be filled!)
    uy, ux = int(rng.integers(1, size - 4)), int(rng.integers(1, size - 4))
    if np.all(inp[uy : uy + 3, ux : ux + 3] == 0):
        inp[uy : uy + 3, ux] = 2
        inp[uy : uy + 3, ux + 2] = 2
        inp[uy + 2, ux : ux + 3] = 2

    # Ground truth: flood-fill background (0) from grid border; unreachable 0s are cavities -> color 3
    bg = inp == 0
    labeled, _ = label(bg, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    border_labels = set(labeled[0, :].tolist() + labeled[-1, :].tolist() + labeled[:, 0].tolist() + labeled[:, -1].tolist())
    border_labels.discard(0)
    outside = np.isin(labeled, list(border_labels))
    cavities = bg & (~outside)
    out = inp.copy()
    out[cavities] = 3
    return inp, out


def _gen_symmetry_complete(rng: np.random.Generator, size: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Rule: Complete a partially erased left-right symmetric multi-color sprite."""
    half = size // 2
    full = np.zeros((size, size), dtype=np.int32)
    # Build colorful symmetric pattern in central region
    colors = [1, 2, 3, 4]
    for _ in range(int(rng.integers(7, 13))):
        y = int(rng.integers(1, size - 1))
        x = int(rng.integers(1, half))
        c = int(rng.choice(colors))
        full[y, x] = c
        full[y, size - 1 - x] = c
    # Erase random pixels from one side (keeping at least one side of every symmetric pair intact!)
    inp = full.copy()
    for y in range(size):
        for x in range(half):
            if full[y, x] > 0:
                r = rng.random()
                if r < 0.35:
                    inp[y, x] = 0
                elif r < 0.70:
                    inp[y, size - 1 - x] = 0
    return inp, full


def _gen_laser_bridges(rng: np.random.Generator, size: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Rule: Connect horizontally or vertically aligned pairs of magenta (6) beacons with cyan (8) beams."""
    inp = np.zeros((size, size), dtype=np.int32)
    out = np.zeros((size, size), dtype=np.int32)
    # Place 2-3 horizontal or vertical aligned pairs
    n_pairs = int(rng.integers(2, 4))
    for _ in range(n_pairs):
        if rng.random() < 0.5:
            y = int(rng.integers(1, size - 1))
            x0 = int(rng.integers(1, size // 2 - 1))
            x1 = int(rng.integers(size // 2 + 1, size - 1))
            if np.all(inp[y, x0 : x1 + 1] == 0):
                inp[y, x0] = 6
                inp[y, x1] = 6
                out[y, x0] = 6
                out[y, x1] = 6
                out[y, x0 + 1 : x1] = 8
        else:
            x = int(rng.integers(1, size - 1))
            y0 = int(rng.integers(1, size // 2 - 1))
            y1 = int(rng.integers(size // 2 + 1, size - 1))
            if np.all(inp[y0 : y1 + 1, x] == 0):
                inp[y0, x] = 6
                inp[y1, x] = 6
                out[y0, x] = 6
                out[y1, x] = 6
                out[y0 + 1 : y1, x] = 8
    # Also place 1-2 lone unaligned beacons (must NOT shoot beams!)
    for _ in range(2):
        y, x = int(rng.integers(1, size - 1)), int(rng.integers(1, size - 1))
        if inp[y, x] == 0 and np.all(inp[y, :] != 6) and np.all(inp[:, x] != 6):
            inp[y, x] = 6
            out[y, x] = 6
    return inp, out


def _gen_gravity_fall(rng: np.random.Generator, size: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Rule: Orange (7) particles fall straight down until resting on the floor or gray (5) platforms."""
    inp = np.zeros((size, size), dtype=np.int32)
    # Place 1-2 static gray platforms (color 5)
    for _ in range(int(rng.integers(1, 3))):
        py = int(rng.integers(size // 2, size - 2))
        px0 = int(rng.integers(1, size - 5))
        pw = int(rng.integers(3, 5))
        inp[py, px0 : min(size - 1, px0 + pw)] = 5
    # Drop orange blocks (color 7) at random heights above floor/platforms
    for x in range(1, size - 1):
        if rng.random() < 0.7:
            n_blocks = int(rng.integers(1, 3))
            free_ys = [y for y in range(0, size - 2) if inp[y, x] == 0]
            if len(free_ys) >= n_blocks:
                chosen = rng.choice(free_ys, size=n_blocks, replace=False)
                for y in chosen:
                    inp[int(y), x] = 7

    # Simulate exact gravity onto platforms / bottom floor
    out = inp.copy()
    moved = True
    while moved:
        moved = False
        for y in range(size - 2, -1, -1):
            for x in range(size):
                if out[y, x] == 7 and out[y + 1, x] == 0:
                    out[y + 1, x] = 7
                    out[y, x] = 0
                    moved = True
    return inp, out


def _gen_pattern_repair(rng: np.random.Generator, size: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Rule: Heal a 4x4 occluded cutout (color 9 = mask) inside a 2-color repeating checkerboard/stripe weave."""
    # Fixed repeating 2x2 motif across the task (unknown to the AI until it sees the 3 examples!)
    # Motif: [[1, 3], [3, 4]]
    motif = np.array([[1, 3], [3, 4]], dtype=np.int32)
    yy, xx = np.mgrid[0:size, 0:size]
    full = motif[yy % 2, xx % 2].copy()
    inp = full.copy()
    # Punch a 3x3 or 4x4 occluded missing hole (marked with 0 = empty)
    h, w = int(rng.integers(3, 5)), int(rng.integers(3, 5))
    y = int(rng.integers(1, size - h - 1))
    x = int(rng.integers(1, size - w - 1))
    inp[y : y + h, x : x + w] = 0
    return inp, full


TASK_GENERATORS: list[tuple[str, str, Callable[[np.random.Generator, int], tuple[np.ndarray, np.ndarray]]]] = [
    ("object_outline", "Local Morphology", _gen_object_outline),
    ("cavity_fill", "Topology / Enclosure", _gen_cavity_fill),
    ("symmetry_complete", "Global Geometry", _gen_symmetry_complete),
    ("laser_bridges", "Long-Range Rays", _gen_laser_bridges),
    ("gravity_fall", "Multi-Step Physics", _gen_gravity_fall),
    ("pattern_repair", "Occlusion Healing", _gen_pattern_repair),
]


def build_benchmark_suite(n_train: int = 3, n_test: int = 8, size: int = 12, seed: int = 2026) -> list[VisualTask]:
    """Generate the full 6-task few-shot visual benchmark suite."""
    rng = np.random.default_rng(seed)
    suite: list[VisualTask] = []
    for name, cat, fn in TASK_GENERATORS:
        train_pairs = [fn(rng, size) for _ in range(n_train)]
        test_pairs = [fn(rng, size) for _ in range(n_test)]
        suite.append(VisualTask(name=name, category=cat, train_pairs=train_pairs, test_pairs=test_pairs))
    return suite
