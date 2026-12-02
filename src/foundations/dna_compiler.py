"""Training-Free Morphogenesis DNA Compiler & Strictly Local Cellular Engine.

Distills the 4 mechanistic laws extracted from the 31 Distill Growing NCA models
into a zero-training compiler that turns ANY 2D RGBA image/pattern into a compact
local cellular DNA recipe capable of:
  1. Growing from a single seed pixel with NO global coordinates & NO global clock.
  2. Running under asynchronous stochastic updates (fire_rate=0.5).
  3. Infinite zero-drift persistence (contractive color damping + harmonic coordinate consensus).
  4. Exact regeneration from arbitrary damage (half cuts, holes, or 1 surviving cell carrying its body-frame coordinate).
  5. Growing disconnected multi-component patterns via an invisible morphogen scaffold.
  6. Continuous rotation (angle) and scaling (scale) via rotated local Sobel perception.

Cell State Layout (8 channels, strictly 3x3 local perception):
  ch 0..3 : Visible premultiplied RGBA (damped readout toward DNA color)
  ch 4    : Presence / living body mask m in {0, 1} (1 inside body + optional scaffold)
  ch 5    : Local horizontal morphogen coordinate u (body-frame)
  ch 6    : Local vertical morphogen coordinate v (body-frame)
  ch 7    : Wound / growth-frontier activity indicator (high at active growth/repair margins)

Local 3x3 Coordinate Consensus (exact Sobel harmonic law):
  Using the 8-neighbor Sobel-magnitude weights W = [[1,2,1],[2,0,2],[1,2,1]]:
      denom  = sum_q W_pq * m_q
      grad_x = sum_q W_pq * m_q * dx_pq   (= 8 * Sobel_X(m))
      grad_y = sum_q W_pq * m_q * dy_pq   (= 8 * Sobel_Y(m))
      u_hat  = (sum_q W_pq * m_q * u_q - step * grad_x') / denom
      v_hat  = (sum_q W_pq * m_q * v_q - step * grad_y') / denom
  where (grad_x', grad_y') is rotated by perception angle `theta`.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, convolve, distance_transform_edt, label


# 8-neighbor weights whose x/y moments are EXACTLY 8 * Sobel_X and 8 * Sobel_Y!
NEIGHBOR_W = np.array([[1.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float32)
SOBEL_X_8 = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
SOBEL_Y_8 = SOBEL_X_8.T.copy()

# Flipped kernels so scipy.ndimage.convolve performs exact correlation: sum W_pq * f(p + (dx, dy))
_K_W = NEIGHBOR_W[::-1, ::-1].copy()
_K_DX = SOBEL_X_8[::-1, ::-1].copy()
_K_DY = SOBEL_Y_8[::-1, ::-1].copy()


def _connect_components_with_scaffold(mask: np.ndarray) -> np.ndarray:
    """Connect disconnected foreground islands with minimal 1-2px invisible scaffold bridges.

    Ensures a single seed cell can reach every disconnected component (e.g., separate letters)
    using only local 3x3 cell-to-cell signaling, while keeping visual Alpha=0 on bridge cells.
    """
    labeled, n_comp = label(mask, structure=np.ones((3, 3)))
    if n_comp <= 1:
        return mask.copy()

    scaffold = mask.copy()
    # Iteratively connect the closest pair of components via a straight 2px-wide bridge
    while True:
        labeled, n_comp = label(scaffold, structure=np.ones((3, 3)))
        if n_comp <= 1:
            break
        # Find nearest pair of pixels between component 1 and all other components
        c1_pts = np.argwhere(labeled == 1)
        other_pts = np.argwhere(labeled > 1)
        # Subsample if huge
        if len(c1_pts) > 400:
            c1_pts = c1_pts[np.linspace(0, len(c1_pts) - 1, 400, dtype=int)]
        if len(other_pts) > 400:
            other_pts = other_pts[np.linspace(0, len(other_pts) - 1, 400, dtype=int)]
        d2 = np.sum((c1_pts[:, None, :] - other_pts[None, :, :]) ** 2, axis=-1)
        i, j = np.unravel_index(np.argmin(d2), d2.shape)
        y0, x0 = c1_pts[i]
        y1, x1 = other_pts[j]
        steps = max(abs(int(y1 - y0)), abs(int(x1 - x0))) * 2 + 1
        ys = np.round(np.linspace(y0, y1, steps)).astype(int)
        xs = np.round(np.linspace(x0, x1, steps)).astype(int)
        scaffold[ys, xs] = True
        # Dilate bridge by 1px locally so diagonal gaps don't break under async updates
        for y, x in zip(ys, xs):
            y_lo, y_hi = max(0, y - 1), min(scaffold.shape[0], y + 2)
            x_lo, x_hi = max(0, x - 1), min(scaffold.shape[1], x + 2)
            scaffold[y_lo:y_hi, x_lo:x_hi] = True
    return scaffold


def _choose_seed_coord(scaffold_mask: np.ndarray, visible_mask: np.ndarray) -> tuple[int, int]:
    """Pick an alive interior pixel closest to the bounding-box center as the canonical seed (0,0)."""
    mask = visible_mask if visible_mask.any() else scaffold_mask
    H, W = mask.shape
    dt = distance_transform_edt(mask)
    pts = np.argwhere(mask)
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    dist_center = np.sqrt((pts[:, 0] - cy) ** 2 + (pts[:, 1] - cx) ** 2)
    # Prefer pixels closest to center; lightly prefer deeper interior pixels when nearly equidistant
    score = dist_center - 0.35 * dt[pts[:, 0], pts[:, 1]]
    best = pts[int(np.argmin(score))]
    return int(best[0]), int(best[1])


@dataclass
class MorphogenesisDNA:
    """Compiled zero-training DNA recipe for any 2D RGBA pattern.

    Supports two zero-training DNA encodings:
      - 'neural_fourier': Continuous 2-layer sinusoidal/RBF neural network weights
        (W_freq, b_phase, W_out) solved in ONE closed-form Ridge linear system (no SGD!).
      - 'exact_spline': Compact bilinear-interpolated tissue field compiled directly
        from the target image with near-zero reconstruction error.
    """

    name: str
    dna_type: Literal["neural_fourier", "exact_spline"]
    height: int
    width: int
    seed_yx: tuple[int, int]
    coord_scale: float  # normalization factor: u = (x - seed_x) / coord_scale
    # Neural Fourier DNA parameters (when dna_type == 'neural_fourier')
    w_freq: Optional[np.ndarray] = None  # (2, n_genes)
    b_phase: Optional[np.ndarray] = None  # (n_genes,)
    w_out: Optional[np.ndarray] = None  # (n_genes + 1, 5) -> [R, G, B, A, scaffold_m]
    # Exact Spline DNA parameters (when dna_type == 'exact_spline')
    field_rgba_m: Optional[np.ndarray] = None  # (H, W, 5) float32 in [0, 1]

    @property
    def n_params(self) -> int:
        if self.dna_type == "neural_fourier":
            assert self.w_freq is not None and self.b_phase is not None and self.w_out is not None
            return int(self.w_freq.size + self.b_phase.size + self.w_out.size)
        assert self.field_rgba_m is not None
        return int(self.field_rgba_m.size)

    def decode(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate DNA gene expression at local coordinates (u, v).

        Returns:
            target_rgba: (..., 4) premultiplied RGBA in [0, 1]
            target_m:    (...,)   presence probability/logit in [0, 1] (>0.5 means alive)
        """
        if self.dna_type == "neural_fourier":
            assert self.w_freq is not None and self.b_phase is not None and self.w_out is not None
            # Reject far out-of-bounds coordinates (natural outer brake outside compiled box)
            u_min = (-self.seed_yx[1] - 1.5) / self.coord_scale
            u_max = (self.width - 1 - self.seed_yx[1] + 1.5) / self.coord_scale
            v_min = (-self.seed_yx[0] - 1.5) / self.coord_scale
            v_max = (self.height - 1 - self.seed_yx[0] + 1.5) / self.coord_scale
            in_box = (u >= u_min) & (u <= u_max) & (v >= v_min) & (v <= v_max)

            orig_shape = u.shape
            uv = np.stack([u.ravel(), v.ravel()], axis=1)  # (N, 2)
            # 1-hidden-layer sinusoidal neural network: cos(uv @ W_freq + b_phase)
            h = np.cos(uv @ self.w_freq + self.b_phase)  # (N, n_genes)
            h_bias = np.concatenate([h, np.ones((len(uv), 1), dtype=np.float32)], axis=1)
            out = (h_bias @ self.w_out).reshape(*orig_shape, 5)
            rgba = np.clip(out[..., :4], 0.0, 1.0)
            m = np.clip(out[..., 4], 0.0, 1.0) * in_box.astype(np.float32)
            # Enforce premultiplied alpha consistency and zero visual color on invisible scaffold
            rgba[..., :3] = np.minimum(rgba[..., :3], rgba[..., 3:4])
            return rgba, m

        # Exact bilinear spline decoding from local (u, v)
        assert self.field_rgba_m is not None
        x = u * self.coord_scale + self.seed_yx[1]
        y = v * self.coord_scale + self.seed_yx[0]
        H, W = self.height, self.width
        in_bounds = (x >= -0.5) & (x <= W - 0.5) & (y >= -0.5) & (y <= H - 0.5)

        xc = np.clip(x, 0.0, W - 1.0001)
        yc = np.clip(y, 0.0, H - 1.0001)
        x0 = np.floor(xc).astype(np.int32)
        y0 = np.floor(yc).astype(np.int32)
        x1 = np.minimum(x0 + 1, W - 1)
        y1 = np.minimum(y0 + 1, H - 1)
        wx = (xc - x0)[..., None].astype(np.float32)
        wy = (yc - y0)[..., None].astype(np.float32)

        f = self.field_rgba_m
        val = (
            (1.0 - wx) * (1.0 - wy) * f[y0, x0]
            + wx * (1.0 - wy) * f[y0, x1]
            + (1.0 - wx) * wy * f[y1, x0]
            + wx * wy * f[y1, x1]
        )
        val = val * in_bounds[..., None].astype(np.float32)
        rgba = np.clip(val[..., :4], 0.0, 1.0)
        m = np.clip(val[..., 4], 0.0, 1.0)
        return rgba, m

    def save_json(self, path: str | Path) -> None:
        """Serialize compiled DNA recipe to a portable JSON file."""
        payload: dict = {
            "name": self.name,
            "dna_type": self.dna_type,
            "height": self.height,
            "width": self.width,
            "seed_yx": list(self.seed_yx),
            "coord_scale": float(self.coord_scale),
        }
        if self.dna_type == "neural_fourier":
            assert self.w_freq is not None and self.b_phase is not None and self.w_out is not None
            payload["w_freq_shape"] = list(self.w_freq.shape)
            payload["w_freq_f16_b64"] = base64.b64encode(self.w_freq.astype(np.float16).tobytes()).decode("ascii")
            payload["b_phase_f16_b64"] = base64.b64encode(self.b_phase.astype(np.float16).tobytes()).decode("ascii")
            payload["w_out_shape"] = list(self.w_out.shape)
            payload["w_out_f16_b64"] = base64.b64encode(self.w_out.astype(np.float16).tobytes()).decode("ascii")
        else:
            assert self.field_rgba_m is not None
            q = np.clip(np.round(self.field_rgba_m * 255.0), 0, 255).astype(np.uint8)
            payload["field_u8_b64"] = base64.b64encode(q.tobytes()).decode("ascii")
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "MorphogenesisDNA":
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        if p["dna_type"] == "neural_fourier":
            w_freq = np.frombuffer(base64.b64decode(p["w_freq_f16_b64"]), dtype=np.float16).reshape(p["w_freq_shape"]).astype(np.float32)
            b_phase = np.frombuffer(base64.b64decode(p["b_phase_f16_b64"]), dtype=np.float16).astype(np.float32)
            w_out = np.frombuffer(base64.b64decode(p["w_out_f16_b64"]), dtype=np.float16).reshape(p["w_out_shape"]).astype(np.float32)
            return cls(
                name=p["name"],
                dna_type="neural_fourier",
                height=p["height"],
                width=p["width"],
                seed_yx=tuple(p["seed_yx"]),
                coord_scale=p["coord_scale"],
                w_freq=w_freq,
                b_phase=b_phase,
                w_out=w_out,
            )
        raw = np.frombuffer(base64.b64decode(p["field_u8_b64"]), dtype=np.uint8).reshape(p["height"], p["width"], 5)
        return cls(
            name=p["name"],
            dna_type="exact_spline",
            height=p["height"],
            width=p["width"],
            seed_yx=tuple(p["seed_yx"]),
            coord_scale=p["coord_scale"],
            field_rgba_m=raw.astype(np.float32) / 255.0,
        )


def compile_image_to_dna(
    rgba_target: np.ndarray,
    name: str = "pattern",
    dna_type: Literal["neural_fourier", "exact_spline"] = "neural_fourier",
    n_genes: int = 512,
    ridge_alpha: float = 1e-2,
    alpha_threshold: float = 0.08,
    premultiplied: bool = True,
    connect_islands: bool = True,
    pad: int = 2,
) -> MorphogenesisDNA:
    """Compile ANY 2D RGBA image into a Growth & Repair DNA recipe with ZERO training.

    Args:
        rgba_target: (H, W, 4) float array in [0, 1].
        name: Human-readable pattern name.
        dna_type: 'neural_fourier' (closed-form 2-layer neural weights) or 'exact_spline'.
        n_genes: Number of hidden sinusoidal basis neurons for 'neural_fourier'.
        ridge_alpha: L2 regularization for the 1-shot closed-form linear solve.
        alpha_threshold: Pixels with alpha > threshold belong to the visible silhouette.
        premultiplied: If False, converts straight RGBA to premultiplied RGBA.
        connect_islands: If True, adds minimal invisible scaffold bridges between disconnected parts.
        pad: Zero-padding border around cropped foreground so outer brake is cleanly learned.
    """
    img = np.asarray(rgba_target, dtype=np.float32).copy()
    if img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA image, got {img.shape}")
    if img.max() > 1.5:
        img = img / 255.0
    img = np.clip(img, 0.0, 1.0)
    if not premultiplied:
        img[..., :3] *= img[..., 3:4]

    visible_mask = img[..., 3] > alpha_threshold
    if not visible_mask.any():
        raise ValueError("Target image has no visible pixels above alpha_threshold.")

    # Tight-crop around foreground + small margin
    ys, xs = np.where(visible_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = np.pad(img[y0:y1, x0:x1], ((pad, pad), (pad, pad), (0, 0)), mode="constant")
    H, W = cropped.shape[:2]

    vis_crop = cropped[..., 3] > alpha_threshold
    scaffold = _connect_components_with_scaffold(vis_crop) if connect_islands else vis_crop.copy()
    seed_yx = _choose_seed_coord(scaffold, vis_crop)
    coord_scale = float(max(H, W) / 2.0)

    # Target 5-channel field: [R, G, B, A, scaffold_m]
    field = np.zeros((H, W, 5), dtype=np.float32)
    field[..., :4] = cropped
    field[..., 4] = scaffold.astype(np.float32)

    if dna_type == "exact_spline":
        return MorphogenesisDNA(
            name=name,
            dna_type="exact_spline",
            height=H,
            width=W,
            seed_yx=seed_yx,
            coord_scale=coord_scale,
            field_rgba_m=field,
        )

    # --- Closed-Form Neural Fourier DNA Compilation (1 linear solve, ZERO SGD!) ---
    # Sample coordinates on the cropped grid + an outer ring of empty brake samples
    yy, xx = np.mgrid[0:H, 0:W]
    u = ((xx - seed_yx[1]) / coord_scale).astype(np.float32)
    v = ((yy - seed_yx[0]) / coord_scale).astype(np.float32)
    uv = np.stack([u.ravel(), v.ravel()], axis=1)  # (H*W, 2)
    Y = field.reshape(-1, 5)  # (H*W, 5)

    # Weight pixels inside/near the silhouette higher so boundaries are razor-sharp
    near_body = binary_dilation(scaffold, iterations=2).ravel()
    sample_w = np.where(near_body, 1.0, 0.35).astype(np.float32)

    # Deterministic multi-scale 2D Fourier frequency bank (coarse shape + fine edges)
    rng = np.random.default_rng(1337)
    n_low = n_genes // 4
    n_mid = n_genes // 2
    n_high = n_genes - n_low - n_mid
    f_low = rng.normal(0.0, 4.0, size=(2, n_low))
    f_mid = rng.normal(0.0, 12.0, size=(2, n_mid))
    f_high = rng.normal(0.0, 26.0, size=(2, n_high))
    w_freq = np.concatenate([f_low, f_mid, f_high], axis=1).astype(np.float32)
    b_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_genes,)).astype(np.float32)

    # Feature matrix Phi = [cos(uv @ W_freq + b_phase), 1]
    Phi = np.cos(uv @ w_freq + b_phase)
    Phi = np.concatenate([Phi, np.ones((len(uv), 1), dtype=np.float32)], axis=1)

    # Weighted closed-form Ridge regression: (Phi^T W Phi + alpha I) W_out = Phi^T W Y
    Phi_w = Phi * sample_w[:, None]
    A_mat = Phi_w.T @ Phi
    A_mat.flat[:: A_mat.shape[0] + 1] += ridge_alpha
    B_mat = Phi_w.T @ Y
    w_out = np.linalg.solve(A_mat, B_mat).astype(np.float32)

    return MorphogenesisDNA(
        name=name,
        dna_type="neural_fourier",
        height=H,
        width=W,
        seed_yx=seed_yx,
        coord_scale=coord_scale,
        w_freq=w_freq,
        b_phase=b_phase,
        w_out=w_out,
    )


def load_image_rgba(path: str | Path, max_size: int = 56) -> np.ndarray:
    """Load any PNG/JPG image into premultiplied float32 RGBA, resized to fit max_size."""
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        im = im.resize((max(4, int(round(w * scale))), max(4, int(round(h * scale)))), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    # Convert to premultiplied RGBA
    arr[..., :3] *= arr[..., 3:4]
    return arr


class DNACellularEngine:
    """Universal strictly-local 3x3 cellular engine that interprets ANY MorphogenesisDNA.

    Every cell runs the exact same local update rule using ONLY 3x3 neighborhood perception.
    No global coordinates, no global clock, asynchronous stochastic firing (fire_rate=0.5).
    """

    def __init__(self, dna: MorphogenesisDNA, color_damping: float = 0.45):
        self.dna = dna
        self.color_damping = float(color_damping)

    def make_seed(
        self,
        grid_size: int = 72,
        center: Optional[tuple[int, int]] = None,
        seed_uv: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """Create a single-pixel living seed at `center` with local body-frame coordinate `seed_uv`."""
        grid = np.zeros((grid_size, grid_size, 8), dtype=np.float32)
        cy, cx = center if center is not None else (grid_size // 2, grid_size // 2)
        rgba0, _ = self.dna.decode(np.array([seed_uv[0]], dtype=np.float32), np.array([seed_uv[1]], dtype=np.float32))
        grid[cy, cx, :4] = rgba0[0]
        grid[cy, cx, 4] = 1.0  # m = 1 (alive)
        grid[cy, cx, 5] = seed_uv[0]  # u
        grid[cy, cx, 6] = seed_uv[1]  # v
        grid[cy, cx, 7] = 1.0  # initial growth frontier
        return grid

    def step(
        self,
        state: np.ndarray,
        fire_rate: float = 0.5,
        rng: Optional[np.random.Generator] = None,
        angle: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Advance grid by 1 strictly-local asynchronous cellular step."""
        m = (state[..., 4] > 0.5).astype(np.float32)
        u = state[..., 5] * m
        v = state[..., 6] * m

        # --- 1. Strictly Local 3x3 Perception (Sobel-weighted neighbor moments) ---
        denom = convolve(m, _K_W, mode="wrap")
        sum_mu = convolve(u, _K_W, mode="wrap")
        sum_mv = convolve(v, _K_W, mode="wrap")
        grad_x = convolve(m, _K_DX, mode="wrap")
        grad_y = convolve(m, _K_DY, mode="wrap")

        # Rotate local perception axes if angle != 0 (exact rotational equivariance)
        if angle != 0.0:
            ca, sa = float(np.cos(angle)), float(np.sin(angle))
            gx_rot = grad_x * ca - grad_y * sa
            gy_rot = grad_x * sa + grad_y * ca
            grad_x, grad_y = gx_rot, gy_rot

        # --- 2. Exact Local Coordinate Consensus ---
        coord_step = 1.0 / (self.dna.coord_scale * float(scale))
        has_nbr = denom > 0.5
        safe_denom = np.where(has_nbr, denom, 1.0)
        u_hat = np.where(has_nbr, (sum_mu - coord_step * grad_x) / safe_denom, state[..., 5])
        v_hat = np.where(has_nbr, (sum_mv - coord_step * grad_y) / safe_denom, state[..., 6])

        # --- 3. Local DNA Evaluation (Growth / Brake + Target Color Readout) ---
        # Only cells that are currently alive OR adjacent to an alive cell can express DNA
        active_region = (m > 0.5) | has_nbr
        target_rgba, target_m = self.dna.decode(u_hat, v_hat)
        should_live = active_region & (target_m > 0.5)

        # --- 4. Damped Homeostatic Update (matches negative-diagonal J_id law) ---
        next_rgba = np.where(
            should_live[..., None],
            state[..., :4] + self.color_damping * (target_rgba - state[..., :4]),
            0.0,
        )
        next_m = should_live.astype(np.float32)
        next_u = np.where(should_live, u_hat, 0.0)
        next_v = np.where(should_live, v_hat, 0.0)

        # Wound / growth activity sensor: lights up at growing/healing frontier & uncalibrated cells
        wound_signal = (
            np.abs(next_m - m)
            + np.where(should_live, np.linalg.norm(target_rgba - state[..., :4], axis=-1), 0.0)
        )
        next_w = np.clip(wound_signal, 0.0, 2.0)

        candidate = np.concatenate(
            [next_rgba, next_m[..., None], next_u[..., None], next_v[..., None], next_w[..., None]],
            axis=-1,
        ).astype(np.float32)

        # --- 5. Asynchronous Stochastic Mask (no global clock!) ---
        if fire_rate < 1.0:
            if rng is None:
                rng = np.random.default_rng()
            fire = (rng.random(state.shape[:2]) <= fire_rate)[..., None]
            return np.where(fire, candidate, state)
        return candidate

    def rollout(
        self,
        init_state: np.ndarray,
        steps: int,
        fire_rate: float = 0.5,
        seed: int = 0,
        angle: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        s = init_state.copy()
        for _ in range(steps):
            s = self.step(s, fire_rate=fire_rate, rng=rng, angle=angle, scale=scale)
        return s
