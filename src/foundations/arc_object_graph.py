"""Object-Level Graph Morphogenesis Module (Architecture AI-4) for Real ARC-AGI.

Promotes connected-component objects to first-class graph nodes with exact
geometric/topological invariants (area, holes, canonical shape, symmetry, borders)
and infers general object-level morphogenesis rules purely from a task's 2–5
training examples (ZERO task hardcoding, strict 100% train-example verification):

  Op A — Object-Node Fate / Recolor / Filter Core (coherent whole-object fate)
  Op B — Object Rigid Motion & Slide-Until-Collision Physics (constant shift & gravity/attraction)
  Op C — DNA Template Stamping (grow a unique source sprite at every marker seed)
  Op D — Multi-Object / Tile Consensus Denoising (majority consensus across repeated motifs)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.ndimage import binary_dilation, label


NUM_COLORS = 10


def detect_bg(grid: np.ndarray) -> int:
    counts = np.bincount(grid.ravel(), minlength=NUM_COLORS)
    if counts[0] >= 0.20 * grid.size:
        return 0
    return int(np.argmax(counts))


@dataclass
class GridObject:
    """First-class object node in the Object Morphogenesis Graph."""

    obj_id: int
    pixels: np.ndarray  # (K, 2) int (y, x)
    colors: np.ndarray  # (K,) int
    y0: int
    x0: int
    y1: int
    x1: int
    mask: np.ndarray  # (bh, bw) bool
    patch: np.ndarray  # (bh, bw) int (bg outside mask)
    dominant_color: int
    n_colors: int
    area: int
    n_holes: int
    touches_border: bool
    is_rect: bool
    shape_key: tuple[int, int, bytes]
    canon_shape_key: tuple[int, int, bytes]  # rotation/reflection invariant!

    @property
    def height(self) -> int:
        return self.y1 - self.y0 + 1

    @property
    def width(self) -> int:
        return self.x1 - self.x0 + 1

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.y0 + self.y1), 0.5 * (self.x0 + self.x1))


def _canonical_mask_key(mask: np.ndarray) -> tuple[int, int, bytes]:
    """D4 dihedral-invariant canonical key for a binary object shape."""
    best = None
    cur = mask
    for _ in range(4):
        for variant in (cur, np.fliplr(cur)):
            key = (int(variant.shape[0]), int(variant.shape[1]), variant.astype(np.uint8).tobytes())
            if best is None or key < best:
                best = key
        cur = np.rot90(cur)
    assert best is not None
    return best


def _count_holes(mask: np.ndarray) -> int:
    """Exact topological count of interior holes in a binary object mask."""
    H, W = mask.shape
    pad = np.zeros((H + 2, W + 2), dtype=bool)
    pad[1:-1, 1:-1] = mask
    bg = ~pad
    lab, n = label(bg, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    # Component containing (0, 0) is the exterior; all other bg components are interior holes!
    ext = int(lab[0, 0])
    return max(0, int(n) - (1 if ext > 0 else 0))


def extract_objects(
    grid: np.ndarray,
    bg: Optional[int] = None,
    mode: str = "same_color_4",
) -> list[GridObject]:
    """Extract connected-component objects under 'same_color_4', 'same_color_8', or 'multicolor_8'."""
    H, W = grid.shape
    if bg is None:
        bg = detect_bg(grid)

    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    struct8 = np.ones((3, 3), dtype=int)
    objs: list[GridObject] = []
    oid = 0

    def add_component(comp_mask: np.ndarray) -> None:
        nonlocal oid
        pts = np.argwhere(comp_mask)
        if len(pts) == 0:
            return
        oid += 1
        ys, xs = pts[:, 0], pts[:, 1]
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        sub_mask = comp_mask[y0 : y1 + 1, x0 : x1 + 1]
        sub_patch = np.where(sub_mask, grid[y0 : y1 + 1, x0 : x1 + 1], bg)
        cols = grid[ys, xs]
        cnts = np.bincount(cols, minlength=NUM_COLORS)
        dom = int(np.argmax(cnts))
        n_cols = int((cnts > 0).sum())
        area = len(pts)
        holes = _count_holes(sub_mask)
        border = bool(y0 == 0 or x0 == 0 or y1 == H - 1 or x1 == W - 1)
        is_rect = bool(area == (y1 - y0 + 1) * (x1 - x0 + 1))
        s_key = (int(sub_mask.shape[0]), int(sub_mask.shape[1]), sub_mask.astype(np.uint8).tobytes())
        c_key = _canonical_mask_key(sub_mask)
        objs.append(
            GridObject(
                obj_id=oid,
                pixels=pts,
                colors=cols,
                y0=y0,
                x0=x0,
                y1=y1,
                x1=x1,
                mask=sub_mask,
                patch=sub_patch,
                dominant_color=dom,
                n_colors=n_cols,
                area=area,
                n_holes=holes,
                touches_border=border,
                is_rect=is_rect,
                shape_key=s_key,
                canon_shape_key=c_key,
            )
        )

    if mode == "multicolor_8":
        fg = grid != bg
        lab, n = label(fg, structure=struct8)
        for k in range(1, n + 1):
            add_component(lab == k)
    else:
        st = struct4 if mode == "same_color_4" else struct8
        for col in range(NUM_COLORS):
            if col == bg:
                continue
            m = grid == col
            if not m.any():
                continue
            lab, n = label(m, structure=st)
            for k in range(1, n + 1):
                add_component(lab == k)

    return objs


def _object_node_features(objs: list[GridObject], grid: np.ndarray, bg: int) -> np.ndarray:
    """Build rich per-object relational & topological feature vectors (N_obj, 42)."""
    if not objs:
        return np.zeros((0, 42), dtype=np.float32)

    H, W = grid.shape
    areas = [o.area for o in objs]
    max_a, min_a = max(areas), min(areas)
    holes = [o.n_holes for o in objs]
    max_h = max(holes)
    col_counts = np.bincount([o.dominant_color for o in objs], minlength=NUM_COLORS)
    shape_counts: dict = {}
    canon_counts: dict = {}
    for o in objs:
        shape_counts[o.shape_key] = shape_counts.get(o.shape_key, 0) + 1
        canon_counts[o.canon_shape_key] = canon_counts.get(o.canon_shape_key, 0) + 1

    # Rank objects by area
    uniq_areas = sorted(set(areas))
    struct8 = np.ones((3, 3), dtype=bool)
    feats = []
    for o in objs:
        c_oh = np.zeros(NUM_COLORS, dtype=np.float32)
        c_oh[o.dominant_color] = 1.0

        # Touching neighbor colors (strictly outside object's own pixels)
        obj_full = np.zeros((H, W), dtype=bool)
        obj_full[o.pixels[:, 0], o.pixels[:, 1]] = True
        ring = binary_dilation(obj_full, structure=struct8) & (~obj_full)
        nbr_oh = np.zeros(NUM_COLORS, dtype=np.float32)
        if ring.any():
            for nc in np.unique(grid[ring]):
                if nc != bg:
                    nbr_oh[int(nc)] = 1.0

        # Also check horizontal/vertical symmetry of the object itself
        sym_lr = float(np.array_equal(o.mask, np.fliplr(o.mask)))
        sym_tb = float(np.array_equal(o.mask, np.flipud(o.mask)))
        rank_a = uniq_areas.index(o.area) / max(1.0, len(uniq_areas) - 1)

        geom = np.array(
            [
                o.area / float(H * W),
                min(o.area, 16) / 16.0,
                float(o.area == max_a),
                float(o.area == min_a),
                float(o.area == 1),
                float(o.area == 2),
                float(o.area == 3),
                float(o.area == 4),
                rank_a,
                float(o.n_holes > 0),
                min(o.n_holes, 4) / 4.0,
                float(o.n_holes == max_h and max_h > 0),
                float(o.is_rect),
                float(o.touches_border),
                float(o.height == o.width),
                float(o.height > o.width),
                float(o.width > o.height),
                float(shape_counts[o.shape_key] == 1),
                float(canon_counts[o.canon_shape_key] == 1),
                float(col_counts[o.dominant_color] == 1),
                sym_lr,
                sym_tb,
            ],
            dtype=np.float32,
        )
        feats.append(np.concatenate([c_oh, nbr_oh, geom]))
    return np.stack(feats, axis=0)


# ============================================================================
# Operator A: Object-Node Fate (Coherent Whole-Object Recoloring / Filtering)
# ============================================================================

def try_object_fate_core(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> Optional[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Learn a coherent per-object color/deletion rule verified 100% exact on all train_pairs."""
    for seg_mode in ("same_color_4", "same_color_8"):
        X_all, Y_all = [], []
        valid_struct = True
        for inp, out in train_pairs:
            bg = detect_bg(inp)
            # Only applies if background pixels stay unchanged (pure object fate!)
            if not np.all(out[inp == bg] == bg):
                valid_struct = False
                break
            objs = extract_objects(inp, bg=bg, mode=seg_mode)
            if not objs:
                valid_struct = False
                break
            F = _object_node_features(objs, inp, bg)
            for idx, o in enumerate(objs):
                out_cols = out[o.pixels[:, 0], o.pixels[:, 1]]
                # Every pixel in object must map uniformly to one target color (or bg=delete)
                if len(np.unique(out_cols)) != 1:
                    valid_struct = False
                    break
                tgt = int(out_cols[0])
                y_oh = np.zeros(NUM_COLORS, dtype=np.float32)
                y_oh[tgt] = 1.0
                X_all.append(F[idx])
                Y_all.append(y_oh)
            if not valid_struct:
                break

        if not valid_struct or len(X_all) < 2:
            continue

        X = np.stack(X_all, axis=0)
        Y = np.stack(Y_all, axis=0)
        Xb = np.concatenate([X, np.ones((len(X), 1), dtype=np.float32)], axis=1)

        # Try tight regularization first (Occam), then looser
        for alpha in (1.5, 0.2):
            A = Xb.T @ Xb
            A.flat[:: A.shape[0] + 1] += alpha
            W = np.linalg.solve(A, Xb.T @ Y).astype(np.float32)

            def make_fn(W_mat: np.ndarray, mode_s: str) -> Callable[[np.ndarray], np.ndarray]:
                def apply(grid: np.ndarray) -> np.ndarray:
                    bg_g = detect_bg(grid)
                    res = np.full_like(grid, bg_g)
                    objs_g = extract_objects(grid, bg=bg_g, mode=mode_s)
                    if not objs_g:
                        return res
                    Fg = _object_node_features(objs_g, grid, bg_g)
                    Fgb = np.concatenate([Fg, np.ones((len(Fg), 1), dtype=np.float32)], axis=1)
                    preds = np.argmax(Fgb @ W_mat, axis=-1)
                    for o, tc in zip(objs_g, preds):
                        res[o.pixels[:, 0], o.pixels[:, 1]] = int(tc)
                    return res

                return apply

            fn = make_fn(W, seg_mode)
            if all(np.array_equal(fn(x), y) for x, y in train_pairs):
                return f"obj_fate_{seg_mode}", fn
    return None


# ============================================================================
# Operator B: Object-Graph Rigid Motion & Slide-Until-Collision Physics
# ============================================================================

def _slide_objects(
    grid: np.ndarray,
    bg: int,
    dy: int,
    dx: int,
    seg_mode: str,
    moving_colors: Optional[set[int]] = None,
    max_steps: Optional[int] = None,
    leave_trail: bool = False,
) -> np.ndarray:
    """Slide objects along (dy, dx) until hitting border or another object (or max_steps)."""
    H, W = grid.shape
    objs = extract_objects(grid, bg=bg, mode=seg_mode)
    if not objs:
        return grid.copy()

    # Separate static vs moving objects
    static_grid = np.full((H, W), bg, dtype=np.int32)
    movers: list[GridObject] = []
    for o in objs:
        if moving_colors is None or o.dominant_color in moving_colors:
            movers.append(o)
        else:
            static_grid[o.pixels[:, 0], o.pixels[:, 1]] = o.colors

    # Sort movers front-to-back along motion direction so stacked objects collide cleanly
    movers.sort(key=lambda o: -(o.y1 * dy + o.x1 * dx))
    canvas = static_grid.copy()
    limit = max_steps if max_steps is not None else max(H, W)

    for o in movers:
        pts = o.pixels.copy()
        if leave_trail:
            canvas[pts[:, 0], pts[:, 1]] = o.colors
        for _ in range(limit):
            nxt = pts + np.array([[dy, dx]], dtype=np.int32)
            if np.any(nxt[:, 0] < 0) or np.any(nxt[:, 0] >= H) or np.any(nxt[:, 1] < 0) or np.any(nxt[:, 1] >= W):
                break
            if np.any(canvas[nxt[:, 0], nxt[:, 1]] != bg):
                break
            pts = nxt
            if leave_trail:
                canvas[pts[:, 0], pts[:, 1]] = o.colors
        canvas[pts[:, 0], pts[:, 1]] = o.colors
    return canvas


def try_object_motion_core(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> Optional[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Infer exact rigid shift or slide-until-collision (gravity/attraction/trail) from train_pairs."""
    # Quick screen: check if all train_pairs preserve pixel counts (pure motion) OR are monotone growing (trails)
    inp0, out0 = train_pairs[0]
    bg0 = detect_bg(inp0)
    is_conserved = all(
        np.array_equal(np.bincount(x.ravel(), minlength=NUM_COLORS), np.bincount(y.ravel(), minlength=NUM_COLORS))
        for x, y in train_pairs
    )
    is_growing = all(np.all((x == bg0) | (x == y)) for x, y in train_pairs)
    if not (is_conserved or is_growing):
        return None

    # Determine which colors actually changed across training pairs
    changed_cols: set[int] = set()
    for x, y in train_pairs:
        bg = detect_bg(x)
        diff = x != y
        changed_cols.update(set(x[diff].tolist()) - {bg})
        changed_cols.update(set(y[diff].tolist()) - {bg})

    color_subsets: list[Optional[set[int]]] = [None]
    if 0 < len(changed_cols) < 4:
        color_subsets.append(changed_cols)

    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for seg_mode in ("same_color_4", "multicolor_8"):
        for c_sub in color_subsets:
            for dy, dx in dirs:
                # 1. Slide until collision (gravity / wall attraction)
                for trail in ((False,) if is_conserved else (True,)):
                    if all(
                        np.array_equal(
                            _slide_objects(x, detect_bg(x), dy, dx, seg_mode, c_sub, None, trail), y
                        )
                        for x, y in train_pairs
                    ):
                        def make_slide(dy_=dy, dx_=dx, sm_=seg_mode, cs_=c_sub, tr_=trail):
                            return lambda g: _slide_objects(g, detect_bg(g), dy_, dx_, sm_, cs_, None, tr_)
                        return f"obj_slide_{dy}_{dx}", make_slide()

                # 2. Fixed small step shift (k = 1..3)
                if is_conserved and abs(dy) + abs(dx) <= 2:
                    for k in (1, 2, 3):
                        if all(
                            np.array_equal(
                                _slide_objects(x, detect_bg(x), dy, dx, seg_mode, c_sub, k, False), y
                            )
                            for x, y in train_pairs
                        ):
                            def make_shift(dy_=dy, dx_=dx, sm_=seg_mode, cs_=c_sub, k_=k):
                                return lambda g: _slide_objects(g, detect_bg(g), dy_, dx_, sm_, cs_, k_, False)
                            return f"obj_shift_{dy*k}_{dx*k}", make_shift()
    return None


# ============================================================================
# Operator C: DNA Template Stamping (Grow Unique Source Sprite at Marker Seeds)
# ============================================================================

def try_dna_stamp_core(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> Optional[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Detect if output stamps a unique input 'template' object onto every marker seed dot."""
    # Check if every training input has 1 largest multi-color (or area>=3) template + >=1 single-pixel seeds
    seed_colors_seen: set[int] = set()
    rel_offsets: Optional[tuple[int, int]] = None
    recolor_to_seed = False
    keep_template = True

    def find_template_and_seeds(grid: np.ndarray) -> tuple[Optional[GridObject], list[GridObject], int]:
        bg = detect_bg(grid)
        objs = extract_objects(grid, bg=bg, mode="multicolor_8")
        if len(objs) < 2:
            return None, [], bg
        objs_sorted = sorted(objs, key=lambda o: -o.area)
        tmpl = objs_sorted[0]
        seeds = [o for o in objs_sorted[1:] if o.area == 1]
        if tmpl.area < 3 or len(seeds) == 0 or len(seeds) != len(objs_sorted) - 1:
            return None, [], bg
        return tmpl, seeds, bg

    # Verify hypothesis on training pair 0 and check consistency across all pairs
    tmpl0, seeds0, bg0 = find_template_and_seeds(train_pairs[0][0])
    if tmpl0 is None:
        return None

    # Try anchoring template at each pixel inside template (relative to seed dot)
    # Candidate anchor offsets: every pixel of tmpl0 that could align with a seed dot!
    anchor_candidates = [(int(p[0] - tmpl0.y0), int(p[1] - tmpl0.x0)) for p in tmpl0.pixels]
    # Also try bounding-box center and top-left
    anchor_candidates.append((tmpl0.height // 2, tmpl0.width // 2))
    anchor_candidates.append((0, 0))
    # Deduplicate
    anchor_candidates = list(dict.fromkeys(anchor_candidates))

    for ay, ax in anchor_candidates[:20]:
        for recolor in (False, True):
            for keep_t in (True, False):
                def make_stamper(ay_=ay, ax_=ax, rec_=recolor, kt_=keep_t):
                    def apply(grid: np.ndarray) -> np.ndarray:
                        t, seeds, bg = find_template_and_seeds(grid)
                        if t is None:
                            return grid.copy()
                        H, W = grid.shape
                        res = np.full((H, W), bg, dtype=np.int32)
                        if kt_:
                            res[t.pixels[:, 0], t.pixels[:, 1]] = t.colors
                        for s in seeds:
                            sy, sx = int(s.pixels[0, 0]), int(s.pixels[0, 1])
                            sc = int(s.colors[0])
                            for py, px, pc in zip(t.pixels[:, 0], t.pixels[:, 1], t.colors):
                                ny = sy + int(py - t.y0) - ay_
                                nx = sx + int(px - t.x0) - ax_
                                if 0 <= ny < H and 0 <= nx < W:
                                    res[ny, nx] = sc if rec_ else int(pc)
                        return res

                    return apply

                fn = make_stamper()
                if all(np.array_equal(fn(x), y) for x, y in train_pairs):
                    return f"dna_stamp_{ay}_{ax}", fn
    return None


# ============================================================================
# Operator D: Multi-Tile / Periodic Consensus Denoising (fixes noisy tiled grids!)
# ============================================================================

def _denoise_by_object_consensus(grid: np.ndarray, bg: int, seg_mode: str = "multicolor_8") -> np.ndarray:
    """Cluster objects of identical/similar bounding boxes and replace each with pixel-wise majority consensus."""
    H, W = grid.shape
    objs = extract_objects(grid, bg=bg, mode=seg_mode)
    if len(objs) < 2:
        return grid.copy()

    # Group objects with identical (height, width) (or within 1px) that have >=2 members
    by_hw: dict[tuple[int, int], list[GridObject]] = {}
    for o in objs:
        if o.area >= 4:
            by_hw.setdefault((o.height, o.width), []).append(o)

    out = grid.copy()
    changed = False
    for (bh, bw), group in by_hw.items():
        if len(group) < 2:
            continue
        # Pixel-wise majority vote across all patches in the group!
        stack = np.stack([o.patch for o in group], axis=0)  # (M, bh, bw)
        consensus = np.empty((bh, bw), dtype=np.int32)
        for y in range(bh):
            for x in range(bw):
                consensus[y, x] = int(np.argmax(np.bincount(stack[:, y, x], minlength=NUM_COLORS)))
        for o in group:
            out[o.y0 : o.y1 + 1, o.x0 : o.x1 + 1] = consensus
            changed = True
    return out if changed else grid.copy()


def _denoise_by_global_period(grid: np.ndarray, bg: int) -> np.ndarray:
    """Find best 2D grid period (py, px) and restore every cell by majority consensus across periodic copies."""
    H, W = grid.shape
    best_score = 0.70
    best_grid = None
    for py in range(2, min(10, H // 2 + 1)):
        for px in range(2, min(10, W // 2 + 1)):
            # Score agreement of periodic buckets
            agree = 0
            total = 0
            cand = np.empty_like(grid)
            for ry in range(py):
                for rx in range(px):
                    vals = grid[ry::py, rx::px].ravel()
                    if len(vals) < 2:
                        continue
                    cnts = np.bincount(vals, minlength=NUM_COLORS)
                    maj = int(np.argmax(cnts))
                    agree += int(cnts[maj])
                    total += len(vals)
                    cand[ry::py, rx::px] = maj
            if total > 0:
                sc = agree / total
                if sc > best_score:
                    best_score = sc
                    best_grid = cand
    return best_grid if best_grid is not None else grid.copy()


def try_consensus_denoise_core(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> Optional[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Detect if task denoises repeated tiles/objects via majority consensus."""
    for name, fn in [
        ("obj_consensus_mc8", lambda g: _denoise_by_object_consensus(g, detect_bg(g), "multicolor_8")),
        ("obj_consensus_4c", lambda g: _denoise_by_object_consensus(g, detect_bg(g), "same_color_4")),
        ("periodic_consensus", lambda g: _denoise_by_global_period(g, detect_bg(g))),
    ]:
        if all(np.array_equal(fn(x), y) for x, y in train_pairs):
            return name, fn
    return None


def try_object_graph_morphogenesis(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> Optional[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """Run all 4 general Object-Level Graph Morphogenesis cores with strict 100% train verification."""
    for finder in (
        try_object_fate_core,
        try_object_motion_core,
        try_dna_stamp_core,
        try_consensus_denoise_core,
    ):
        res = finder(train_pairs)
        if res is not None:
            return res
    return None
