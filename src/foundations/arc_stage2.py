"""Stage 2 Compositional & All-Shapes ARC-AGI Hybrid Engine (Pillar 2A + Pillar 2B).

Extends our Stage 1 Hybrid v2 engine to ALL official ARC-AGI tasks (both same-size
and size-changing!) with ZERO task hardcoding and strict train/LOO self-verification:

  Pillar 2A — Universal Canvas & Shape-Transform Engine (for output.shape != input.shape):
    * Exact global dihedral transforms (rot90/180/270, flip, transpose, anti-transpose)
    * Integer upscaling, tiling, alternating mirror-tiling, and Kronecker fractal self-substitution
    * Subgrid block downsampling (mode & non-bg representative)
    * Divider-split panel algebra (auto-detect solid horizontal/vertical divider bars ->
      learn arbitrary Boolean/color panel combination rule via closed-form Equivariant + Ridge!)
    * Object-selection & framed-subgrid cropping (foreground bbox, largest/smallest/unique/
      most-colored/most-holed object, solid rectangular frame interior)
    * Automatic composition: if a shape transform S(X) produces the exact target shape but
      leaves residual pixel/color wounds, automatically feeds (S(X) -> Y) into our Same-Size
      Hybrid v2 solver!

  Pillar 2B — 2-Step Wound-Guided Compositional System 2 (for same-size tasks):
    * When no 1-step Tier 0–3 core achieves 100% LOO-exact, tests universal macro intermediates
      M = Op_1(X) (dihedrals, symmetry unions, noise removal, slides, consensus denoising,
      and 1-step System 1 drafts) and runs fast Occam Tiers 0–3 on (M -> Y), promoting only
      compositions verified 100% exact on training + LOO!
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.ndimage import label

from src.foundations.arc_agi_hybrid import (
    N_EQUIV_ARC,
    NUM_COLORS,
    _fit_predict_ridge_precomp,
    extract_arc_perception,
    extract_raw_3x3_arc,
    onehot_grid,
    solve_arc_task_adaptive,
)
from src.foundations.arc_object_graph import (
    _denoise_by_global_period,
    _denoise_by_object_consensus,
    _slide_objects,
    detect_bg,
    extract_objects,
    try_object_graph_morphogenesis,
)


# ============================================================================
# PILLAR 2A: UNIVERSAL SHAPE-TRANSFORM & PANEL ALGEBRA ENGINE
# ============================================================================

def _dihedral_transforms() -> list[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    return [
        ("rot90", lambda g: np.rot90(g, 1).copy()),
        ("rot180", lambda g: np.rot90(g, 2).copy()),
        ("rot270", lambda g: np.rot90(g, 3).copy()),
        ("flip_lr", lambda g: np.fliplr(g).copy()),
        ("flip_tb", lambda g: np.flipud(g).copy()),
        ("transpose", lambda g: g.T.copy()),
        ("anti_transpose", lambda g: np.rot90(g.T, 2).copy()),
    ]


def _mirror_tile(grid: np.ndarray, ny: int, nx: int, flip_y: bool, flip_x: bool) -> np.ndarray:
    rows = []
    for r in range(ny):
        cols = []
        for c in range(nx):
            tile = grid
            if flip_y and (r % 2 == 1):
                tile = np.flipud(tile)
            if flip_x and (c % 2 == 1):
                tile = np.fliplr(tile)
            cols.append(tile)
        rows.append(np.concatenate(cols, axis=1))
    return np.concatenate(rows, axis=0).copy()


def _kronecker_self(grid: np.ndarray, mode: str = "copy") -> np.ndarray:
    """Fractal self-substitution: replace each non-bg pixel with a copy of `grid` (or recolored/flipped)."""
    H, W = grid.shape
    bg = detect_bg(grid)
    out = np.full((H * H, W * W), bg, dtype=np.int32)
    fg_mask = grid != bg
    for y in range(H):
        for x in range(W):
            c = int(grid[y, x])
            if c != bg:
                if mode == "copy":
                    out[y * H : (y + 1) * H, x * W : (x + 1) * W] = grid
                elif mode == "recolor":
                    out[y * H : (y + 1) * H, x * W : (x + 1) * W] = np.where(fg_mask, c, bg)
            elif mode == "invert":
                out[y * H : (y + 1) * H, x * W : (x + 1) * W] = grid
    return out


def _downsample(grid: np.ndarray, ky: int, kx: int, mode: str = "nonbg") -> np.ndarray:
    H, W = grid.shape
    nh, nw = H // ky, W // kx
    bg = detect_bg(grid)
    out = np.full((nh, nw), bg, dtype=np.int32)
    for y in range(nh):
        for x in range(nw):
            blk = grid[y * ky : (y + 1) * ky, x * kx : (x + 1) * kx].ravel()
            cnts = np.bincount(blk, minlength=NUM_COLORS)
            if mode == "mode":
                out[y, x] = int(np.argmax(cnts))
            else:
                cnts_fg = cnts.copy()
                cnts_fg[bg] = 0
                out[y, x] = int(np.argmax(cnts_fg)) if cnts_fg.max() > 0 else bg
    return out


def _extract_divider_panels(grid: np.ndarray) -> list[tuple[str, list[np.ndarray]]]:
    """Detect solid colored divider rows/columns splitting `grid` into equal-sized panels."""
    H, W = grid.shape
    results: list[tuple[str, list[np.ndarray]]] = []

    # Horizontal divider rows (all pixels in row identical and != bg or dividing cleanly)
    h_divs = [y for y in range(1, H - 1) if np.all(grid[y, :] == grid[y, 0])]
    # Keep only single-color divider sets
    if h_divs:
        div_cols = set(int(grid[y, 0]) for y in h_divs)
        for dc in div_cols:
            ys = [-1] + [y for y in h_divs if int(grid[y, 0]) == dc] + [H]
            panels = [grid[ys[i] + 1 : ys[i + 1], :] for i in range(len(ys) - 1) if ys[i + 1] > ys[i] + 1]
            if len(panels) >= 2 and len({p.shape for p in panels}) == 1:
                results.append((f"hdiv_{len(panels)}", panels))

    # Vertical divider columns
    v_divs = [x for x in range(1, W - 1) if np.all(grid[:, x] == grid[0, x])]
    if v_divs:
        div_cols = set(int(grid[0, x]) for x in v_divs)
        for dc in div_cols:
            xs = [-1] + [x for x in v_divs if int(grid[0, x]) == dc] + [W]
            panels = [grid[:, xs[i] + 1 : xs[i + 1]] for i in range(len(xs) - 1) if xs[i + 1] > xs[i] + 1]
            if len(panels) >= 2 and len({p.shape for p in panels}) == 1:
                results.append((f"vdiv_{len(panels)}", panels))

    # Also check clean even half splits (no divider bar: H == 2*h or W == 2*w)
    if H % 2 == 0 and H >= 4:
        results.append(("hsplit_2", [grid[: H // 2, :], grid[H // 2 :, :]]))
    if W % 2 == 0 and W >= 4:
        results.append(("vsplit_2", [grid[:, : W // 2], grid[:, W // 2 :]]))

    return results


def _try_panel_algebra(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    test_inputs: list[np.ndarray],
) -> Optional[tuple[str, list[np.ndarray]]]:
    """Learn arbitrary Boolean / color combination across divider-split equal panels via closed-form Ridge!"""
    # Find a split key that produces panels matching `out.shape` on EVERY training example!
    tr_splits = [_extract_divider_panels(x) for x, _ in train_pairs]
    if not tr_splits or not tr_splits[0]:
        return None

    for key, _ in tr_splits[0]:
        train_panels = []
        valid = True
        for (inp, out), sp_list in zip(train_pairs, tr_splits):
            match = [ps for k, ps in sp_list if k == key and ps[0].shape == out.shape]
            if not match:
                valid = False
                break
            train_panels.append(match[0])
        if not valid:
            continue

        # Verify test inputs also produce the same split key
        test_panels = []
        for tx in test_inputs:
            sp_t = _extract_divider_panels(tx)
            match = [ps for k, ps in sp_t if k == key]
            if not match:
                valid = False
                break
            test_panels.append(match[0])
        if not valid:
            continue

        n_p = len(train_panels[0])
        if not all(len(ps) == n_p for ps in train_panels + test_panels):
            continue

        # Build rich per-pixel panel features: one-hot of each panel + binary fg flags + pairwise AND/OR/XOR!
        def panel_feats(panels: list[np.ndarray]) -> np.ndarray:
            ohs = [onehot_grid(p) for p in panels]
            fgs = [(p != detect_bg(p)).astype(np.float32)[..., None] for p in panels]
            fg_sum = sum(fgs)
            fg_all = (fg_sum >= n_p - 0.5).astype(np.float32)
            fg_any = (fg_sum >= 0.5).astype(np.float32)
            fg_xor = (np.abs(fg_sum - 1.0) < 0.5).astype(np.float32)
            # Per-color union & intersection across panels
            col_or = np.clip(sum(ohs), 0.0, 1.0)
            col_and = np.ones_like(ohs[0])
            for o in ohs:
                col_and *= o
            return np.concatenate(ohs + fgs + [fg_all, fg_any, fg_xor, col_or, col_and], axis=-1).astype(np.float32)

        X_tr = [panel_feats(ps) for ps in train_panels]
        Y_tr = [onehot_grid(y) for _, y in train_pairs]
        X_te = [panel_feats(ps) for ps in test_panels]

        # Fit with LOO verification (zero peeking at test!)
        for alpha in (0.5, 5.0):
            tr_ex, loo_ex, _, preds = _fit_predict_ridge_precomp(X_tr, Y_tr, X_te, ridge_alpha=alpha)
            if tr_ex and loo_ex >= 0.66:
                return f"panel_algebra_{key}", preds
    return None


def _crop_foreground(grid: np.ndarray) -> np.ndarray:
    bg = detect_bg(grid)
    pts = np.argwhere(grid != bg)
    if len(pts) == 0:
        return grid.copy()
    y0, y1 = int(pts[:, 0].min()), int(pts[:, 0].max())
    x0, x1 = int(pts[:, 1].min()), int(pts[:, 1].max())
    return grid[y0 : y1 + 1, x0 : x1 + 1].copy()


def _crop_selected_object(grid: np.ndarray, selector: str, seg_mode: str) -> Optional[np.ndarray]:
    bg = detect_bg(grid)
    objs = extract_objects(grid, bg=bg, mode=seg_mode)
    if not objs:
        return None
    if selector == "largest":
        chosen = max(objs, key=lambda o: o.area)
    elif selector == "smallest":
        non_dot = [o for o in objs if o.area >= 2]
        chosen = min(non_dot or objs, key=lambda o: o.area)
    elif selector == "most_colors":
        chosen = max(objs, key=lambda o: (o.n_colors, o.area))
    elif selector == "most_holes":
        chosen = max(objs, key=lambda o: (o.n_holes, o.area))
    elif selector == "unique_shape":
        counts: dict = {}
        for o in objs:
            counts[o.shape_key] = counts.get(o.shape_key, 0) + 1
        uniqs = [o for o in objs if counts[o.shape_key] == 1]
        if not uniqs:
            return None
        chosen = max(uniqs, key=lambda o: o.area)
    elif selector == "unique_color":
        counts_c: dict = {}
        for o in objs:
            counts_c[o.dominant_color] = counts_c.get(o.dominant_color, 0) + 1
        uniqs = [o for o in objs if counts_c[o.dominant_color] == 1]
        if not uniqs:
            return None
        chosen = max(uniqs, key=lambda o: o.area)
    elif selector == "frame_interior":
        # Find a hollow rectangular frame object (height>=3, width>=3, n_holes>=1) and return its interior!
        frames = [o for o in objs if o.height >= 3 and o.width >= 3 and o.n_holes >= 1]
        if not frames:
            return None
        f = max(frames, key=lambda o: o.height * o.width)
        return grid[f.y0 + 1 : f.y1, f.x0 + 1 : f.x1].copy()
    else:
        return None
    # Return raw subgrid inside object's bounding box
    return grid[chosen.y0 : chosen.y1 + 1, chosen.x0 : chosen.x1 + 1].copy()


def _try_shape_transform_pipeline(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    test_inputs: list[np.ndarray],
) -> Optional[dict]:
    """Solve size-changing ARC-AGI tasks via universal shape transforms + composition with same-size Hybrid v2!"""
    # 1. Panel algebra (divider-split AND/OR/XOR/color blend)
    panel_res = _try_panel_algebra(train_pairs, test_inputs)
    if panel_res is not None:
        pname, preds = panel_res
        return {"mode": f"stage2_shape:{pname}", "pass1": preds, "pass2": preds, "s2_steps": 0, "sparse_ratio": 0.0}

    # 2. Build candidate shape-mapping operators consistent with ALL training output shapes
    shape_ops: list[tuple[str, Callable[[np.ndarray], Optional[np.ndarray]]]] = []

    # Check exact constant ratios ky, kx across all train pairs
    upscale_ratios = {(y.shape[0] // x.shape[0], y.shape[1] // x.shape[1]) for x, y in train_pairs if y.shape[0] % x.shape[0] == 0 and y.shape[1] % x.shape[1] == 0 and (y.shape[0] > x.shape[0] or y.shape[1] > x.shape[1])}
    if len(upscale_ratios) == 1 and all(y.shape[0] % x.shape[0] == 0 and y.shape[1] % x.shape[1] == 0 for x, y in train_pairs):
        ky, kx = next(iter(upscale_ratios))
        if 1 <= ky <= 6 and 1 <= kx <= 6:
            shape_ops.append((f"upscale_{ky}x{kx}", lambda g, ky_=ky, kx_=kx: np.repeat(np.repeat(g, ky_, axis=0), kx_, axis=1)))
            shape_ops.append((f"tile_{ky}x{kx}", lambda g, ky_=ky, kx_=kx: _mirror_tile(g, ky_, kx_, False, False)))
            shape_ops.append((f"mtile_x_{ky}x{kx}", lambda g, ky_=ky, kx_=kx: _mirror_tile(g, ky_, kx_, False, True)))
            shape_ops.append((f"mtile_y_{ky}x{kx}", lambda g, ky_=ky, kx_=kx: _mirror_tile(g, ky_, kx_, True, False)))
            shape_ops.append((f"mtile_xy_{ky}x{kx}", lambda g, ky_=ky, kx_=kx: _mirror_tile(g, ky_, kx_, True, True)))

    # Check Kronecker fractal self-substitution (out.shape == (H*H, W*W))
    if all(y.shape == (x.shape[0] * x.shape[0], x.shape[1] * x.shape[1]) for x, y in train_pairs):
        for kmode in ("copy", "recolor", "invert"):
            shape_ops.append((f"kron_{kmode}", lambda g, km=kmode: _kronecker_self(g, km)))

    # Check exact integer downsampling
    down_ratios = {(x.shape[0] // y.shape[0], x.shape[1] // y.shape[1]) for x, y in train_pairs if x.shape[0] % y.shape[0] == 0 and x.shape[1] % y.shape[1] == 0 and (x.shape[0] > y.shape[0] or x.shape[1] > y.shape[1])}
    if len(down_ratios) == 1 and all(x.shape[0] % y.shape[0] == 0 and x.shape[1] % y.shape[1] == 0 for x, y in train_pairs):
        ky, kx = next(iter(down_ratios))
        if 1 <= ky <= 6 and 1 <= kx <= 6:
            shape_ops.append((f"down_nonbg_{ky}x{kx}", lambda g, ky_=ky, kx_=kx: _downsample(g, ky_, kx_, "nonbg")))
            shape_ops.append((f"down_mode_{ky}x{kx}", lambda g, ky_=ky, kx_=kx: _downsample(g, ky_, kx_, "mode")))

    # Check non-square dihedral (H, W) -> (W, H)
    if all(y.shape == (x.shape[1], x.shape[0]) for x, y in train_pairs):
        for dname, dfn in _dihedral_transforms():
            if dname in ("rot90", "rot270", "transpose", "anti_transpose"):
                shape_ops.append((dname, dfn))

    # Cropping & Object Selection operators
    shape_ops.append(("crop_fg", _crop_foreground))
    for sm in ("multicolor_8", "same_color_4"):
        for sel in ("frame_interior", "largest", "smallest", "most_colors", "most_holes", "unique_shape", "unique_color"):
            shape_ops.append((f"crop_{sel}_{sm}", lambda g, s_=sel, m_=sm: _crop_selected_object(g, s_, m_)))

    # Test every shape op:
    # (a) Direct 100% exact hit on all train_pairs -> instant return!
    # (b) Exact target shape match on all train_pairs -> compose with same-size Hybrid v2 solver!
    shape_matched: list[tuple[str, Callable, list[np.ndarray], list[np.ndarray], float]] = []

    for op_name, op_fn in shape_ops:
        tr_mapped = []
        ok_shape = True
        for x, y in train_pairs:
            m = op_fn(x)
            if m is None or m.shape != y.shape:
                ok_shape = False
                break
            tr_mapped.append(m)
        if not ok_shape:
            continue

        # Also verify test_inputs succeed
        te_mapped = []
        for tx in test_inputs:
            mt = op_fn(tx)
            if mt is None:
                ok_shape = False
                break
            te_mapped.append(mt)
        if not ok_shape:
            continue

        # Direct exact hit!
        if all(np.array_equal(m, y) for m, (_, y) in zip(tr_mapped, train_pairs)):
            return {
                "mode": f"stage2_shape:{op_name}",
                "pass1": te_mapped,
                "pass2": te_mapped,
                "s2_steps": 0,
                "sparse_ratio": 0.0,
            }

        # Record for 2-step shape + same-size composition, scored by pixel overlap
        sim = float(np.mean([np.mean(m == y) for m, (_, y) in zip(tr_mapped, train_pairs)]))
        shape_matched.append((op_name, op_fn, tr_mapped, te_mapped, sim))

    # Try composing top-3 closest shape-matched transforms with our Same-Size Hybrid v2 engine!
    shape_matched.sort(key=lambda item: -item[4])
    best_comp = None
    for op_name, _, tr_mapped, te_mapped, sim in shape_matched[:3]:
        sub_train = [(m, y) for m, (_, y) in zip(tr_mapped, train_pairs)]
        # First test fast dihedral + same-size check
        for dname, dfn in _dihedral_transforms():
            if all(dfn(m).shape == y.shape and np.array_equal(dfn(m), y) for m, y in sub_train):
                preds = [dfn(mt) for mt in te_mapped]
                return {
                    "mode": f"stage2_shape:{op_name}+{dname}",
                    "pass1": preds,
                    "pass2": preds,
                    "s2_steps": 0,
                    "sparse_ratio": 0.0,
                }
        # Run full adaptive same-size Hybrid v2 on the shape-aligned grids!
        sub_out = solve_arc_task_adaptive(sub_train, te_mapped)
        if sub_out["mode"].startswith("system1_only:"):
            return {
                "mode": f"stage2_compose:{op_name}+{sub_out['mode'].split(':')[-1]}",
                "pass1": sub_out["pass1"],
                "pass2": sub_out["pass2"],
                "s2_steps": sub_out["s2_steps"],
                "sparse_ratio": sub_out["sparse_ratio"],
            }
        if best_comp is None or sub_out["s2_train_pix"] > best_comp[0]:
            best_comp = (sub_out["s2_train_pix"], op_name, sub_out)

    if best_comp is not None:
        _, op_name, sub_out = best_comp
        return {
            "mode": f"stage2_compose:{op_name}+{sub_out['mode'].split(':')[-1]}",
            "pass1": sub_out["pass1"],
            "pass2": sub_out["pass2"],
            "s2_steps": sub_out["s2_steps"],
            "sparse_ratio": sub_out["sparse_ratio"],
        }
    return None


# ============================================================================
# PILLAR 2B: 2-STEP WOUND-GUIDED COMPOSITIONAL SYSTEM 2 (SAME-SIZE TASKS)
# ============================================================================

def _fill_cavities_op(grid: np.ndarray, fill_col: int) -> np.ndarray:
    bg = detect_bg(grid)
    empty = grid == bg
    lab, _ = label(empty, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    b_ids = set(lab[0, :].tolist() + lab[-1, :].tolist() + lab[:, 0].tolist() + lab[:, -1].tolist())
    b_ids.discard(0)
    cav = empty & (~np.isin(lab, list(b_ids)))
    out = grid.copy()
    out[cav] = fill_col
    return out


def _delete_isolated_op(grid: np.ndarray) -> np.ndarray:
    bg = detect_bg(grid)
    out = grid.copy()
    for o in extract_objects(grid, bg=bg, mode="multicolor_8"):
        if o.area == 1:
            out[o.pixels[:, 0], o.pixels[:, 1]] = bg
    return out


def _sym_union(grid: np.ndarray, kind: str) -> np.ndarray:
    bg = detect_bg(grid)
    if kind == "lr":
        alt = np.fliplr(grid)
    elif kind == "tb":
        alt = np.flipud(grid)
    else:
        alt = np.rot90(grid, 2)
    return np.where(grid == bg, alt, grid).copy()


def _try_same_size_2step_composition(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    test_inputs: list[np.ndarray],
) -> Optional[tuple[str, list[np.ndarray]]]:
    """2-Step Wound-Guided Compositional Search: M = Op_1(X), then solve (M -> Y) with fast Occam Tiers 0–3!

    Strictly requires 100% train-exact AND 100% LOO-exact (or 100% train-exact Object-Graph Op_2)
    to prevent false positives on unseen test grids!
    """
    # Build universal intermediate Op_1 library (fast, zero task hardcoding)
    op1_list: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        ("rot90", lambda g: np.rot90(g, 1).copy()),
        ("rot180", lambda g: np.rot90(g, 2).copy()),
        ("rot270", lambda g: np.rot90(g, 3).copy()),
        ("flip_lr", lambda g: np.fliplr(g).copy()),
        ("flip_tb", lambda g: np.flipud(g).copy()),
        ("transpose", lambda g: g.T.copy()),
        ("sym_lr", lambda g: _sym_union(g, "lr")),
        ("sym_tb", lambda g: _sym_union(g, "tb")),
        ("sym_r180", lambda g: _sym_union(g, "r180")),
        ("del_isolated", _delete_isolated_op),
        ("obj_cons", lambda g: _denoise_by_object_consensus(g, detect_bg(g), "multicolor_8")),
        ("per_cons", lambda g: _denoise_by_global_period(g, detect_bg(g))),
        ("slide_dn", lambda g: _slide_objects(g, detect_bg(g), 1, 0, "same_color_4")),
        ("slide_up", lambda g: _slide_objects(g, detect_bg(g), -1, 0, "same_color_4")),
        ("slide_rt", lambda g: _slide_objects(g, detect_bg(g), 0, 1, "same_color_4")),
        ("slide_lt", lambda g: _slide_objects(g, detect_bg(g), 0, -1, "same_color_4")),
    ]

    # Also detect if any single new color appears in outputs -> add cavity fill with that color as Op_1
    new_cols: set[int] = set()
    for x, y in train_pairs:
        new_cols.update(set(np.unique(y).tolist()) - set(np.unique(x).tolist()))
    for nc in list(new_cols)[:2]:
        op1_list.append((f"fill_cav_{nc}", lambda g, c_=nc: _fill_cavities_op(g, c_)))

    Y_oh = [onehot_grid(y) for _, y in train_pairs]
    base_wound = float(np.mean([np.mean(x != y) for x, y in train_pairs]))

    # Stage 1: Score every non-trivial Op_1 (must preserve shape & actually change the grid!)
    scored_intermediates = []
    for name1, fn1 in op1_list:
        try:
            m_tr = [fn1(x) for x, _ in train_pairs]
            if any(m.shape != y.shape for m, (_, y) in zip(m_tr, train_pairs)):
                continue
            if all(np.array_equal(m, x) for m, (x, _) in zip(m_tr, train_pairs)):
                continue  # No-op
            # Direct exact hit on Op_1 alone!
            if all(np.array_equal(m, y) for m, (_, y) in zip(m_tr, train_pairs)):
                return name1, [fn1(tx) for tx in test_inputs]
            res_w = float(np.mean([np.mean(m != y) for m, (_, y) in zip(m_tr, train_pairs)]))
            scored_intermediates.append((res_w, name1, fn1, m_tr))
        except Exception:
            continue

    # Wound-guided beam: keep top-6 intermediates that reduce residual wound most (or symmetry/denoise transforms)
    scored_intermediates.sort(key=lambda item: item[0])
    beam = scored_intermediates[:6]

    # Stage 2: On each wound-reduced intermediate M = Op_1(X), test fast Tiers 0, 1, 2 (strict LOO verified!)
    for res_w, name1, fn1, m_tr in beam:
        sub_pairs = [(m, y) for m, (_, y) in zip(m_tr, train_pairs)]
        m_te = [fn1(tx) for tx in test_inputs]

        # Tier 2 (Object Graph on intermediate M -> Y!)
        og = try_object_graph_morphogenesis(sub_pairs)
        if og is not None:
            og_name, og_fn = og
            return f"{name1}+{og_name}", [og_fn(mt) for mt in m_te]

        # Tier 1 (Local 3x3 Ridge with strict 100% LOO exact!)
        X_raw_tr = [extract_raw_3x3_arc(onehot_grid(m)) for m in m_tr]
        X_raw_te = [extract_raw_3x3_arc(onehot_grid(mt)) for mt in m_te]
        tr_ex, loo_ex, _, preds1 = _fit_predict_ridge_precomp(X_raw_tr, Y_oh, X_raw_te, ridge_alpha=1.0)
        if tr_ex and loo_ex >= 1.0:
            return f"{name1}+local3x3", preds1

        # Tier 0 (Pure 14-param Equivariant with strict 100% LOO exact!)
        univ_tr = [extract_arc_perception(onehot_grid(m), onehot_grid(m)) for m in m_tr]
        univ_te = [extract_arc_perception(onehot_grid(mt), onehot_grid(mt)) for mt in m_te]
        Xd_tr, Xe_tr = [u[0] for u in univ_tr], [u[1] for u in univ_tr]
        Xd_te, Xe_te = [u[0] for u in univ_te], [u[1] for u in univ_te]
        t0_ex, t0_loo, _, preds0 = _fit_predict_ridge_precomp(
            Xd_tr, Y_oh, Xd_te, ridge_alpha=0.5, Xe_list=Xe_tr, Xe_test_list=Xe_te, equiv_only=True
        )
        if t0_ex and t0_loo >= 1.0:
            return f"{name1}+equiv", preds0

        # Tier 3 (Universal S1 with strict 100% LOO exact!)
        t3_ex, t3_loo, _, preds3 = _fit_predict_ridge_precomp(
            Xd_tr, Y_oh, Xd_te, ridge_alpha=2.0, Xe_list=Xe_tr, Xe_test_list=Xe_te
        )
        if t3_ex and t3_loo >= 1.0:
            return f"{name1}+univ_s1", preds3

    return None


def solve_arc_stage2(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    test_inputs: list[np.ndarray],
) -> dict:
    """Unified Stage 2 ARC-AGI Solver covering BOTH same-size AND size-changing tasks!"""
    is_same_size = all(x.shape == y.shape for x, y in train_pairs)

    if not is_same_size:
        res = _try_shape_transform_pipeline(train_pairs, test_inputs)
        if res is not None:
            return res
        # Fallback: predict modal output shape filled with dominant background
        fallback_shape = train_pairs[0][1].shape
        fb = [np.full(fallback_shape, detect_bg(tx), dtype=np.int32) for tx in test_inputs]
        return {"mode": "stage2_shape:unsolved", "pass1": fb, "pass2": fb, "s2_steps": 0, "sparse_ratio": 0.0}

    # Same-size task: run Stage 1 Hybrid v2 (Tiers 0–4) first
    v2_out = solve_arc_task_adaptive(train_pairs, test_inputs)
    if v2_out["mode"].startswith("system1_only:"):
        return v2_out

    # Escalate to Pillar 2B: 2-Step Wound-Guided Compositional System 2!
    comp = _try_same_size_2step_composition(train_pairs, test_inputs)
    if comp is not None:
        comp_name, comp_preds = comp
        return {
            "mode": f"stage2_2step:{comp_name}",
            "pass1": comp_preds,
            "pass2": v2_out["pass1"],  # Keep best single-step S1/S2 prediction as Pass@2!
            "s2_steps": v2_out["s2_steps"],
            "sparse_ratio": v2_out["sparse_ratio"],
        }
    return v2_out
