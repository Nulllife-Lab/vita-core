"""Exact NumPy implementation of the Distill Growing Neural Cellular Automata model."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.ndimage import convolve, maximum_filter


CHANNEL_N = 16
ALIVE_THRESHOLD = 0.1
SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32) / 8.0
SOBEL_Y = SOBEL_X.T.copy()


@dataclass
class NCAModel:
    """Two-layer 1x1-conv Growing NCA model (48 -> 128 -> 16)."""

    name: str
    w1: np.ndarray  # (48, 128)
    b1: np.ndarray  # (128,)
    w2: np.ndarray  # (128, 16)
    b2: np.ndarray  # (16,)

    @classmethod
    def from_distill_json(cls, path: str | Path, name: Optional[str] = None) -> "NCAModel":
        path = Path(path)
        layers = json.loads(path.read_text(encoding="utf-8"))
        w1, b1 = cls._decode_layer(layers[0])
        w2, b2 = cls._decode_layer(layers[1])
        return cls(name=name or path.stem, w1=w1, b1=b1, w2=w2, b2=b2)

    @staticmethod
    def _decode_layer(layer: dict) -> tuple[np.ndarray, np.ndarray]:
        in_ch = int(layer["in_ch"])
        out_ch = int(layer["out_ch"])
        raw = np.frombuffer(base64.b64decode(layer["data_b64"]), dtype=np.uint8)
        raw = raw.reshape(in_ch + 1, out_ch).astype(np.float32) / 255.0
        w = (raw[:in_ch] - 0.5) * float(layer["weight_scale"])
        b = (raw[in_ch] - 0.5) * float(layer["bias_scale"])
        return w, b

    def perceive(self, state: np.ndarray, angle: float = 0.0) -> np.ndarray:
        """Compute 48-channel perception: [identity(16), dx(16), dy(16)].

        Note: scipy.ndimage.convolve flips the kernel by 180 deg, whereas
        ca.js does correlation: sum_{x,y} sobel[y][x] * state[pos + (x-1, y-1)].
        Using -SOBEL_X / -SOBEL_Y with convolve matches correlation exactly.
        """
        dx = np.empty_like(state)
        dy = np.empty_like(state)
        kx = -SOBEL_X
        ky = -SOBEL_Y
        for c in range(state.shape[-1]):
            dx[..., c] = convolve(state[..., c], kx, mode="wrap")
            dy[..., c] = convolve(state[..., c], ky, mode="wrap")
        if angle != 0.0:
            c_ang, s_ang = np.cos(angle), np.sin(angle)
            dx, dy = dx * c_ang - dy * s_ang, dx * s_ang + dy * c_ang
        return np.concatenate([state, dx, dy], axis=-1)

    def forward_details(
        self,
        state: np.ndarray,
        angle: float = 0.0,
        neuron_mask: Optional[np.ndarray] = None,
        perception_mask: Optional[np.ndarray] = None,
    ) -> dict[str, np.ndarray]:
        """Return perception, pre-relu, hidden (ReLU), and raw ds update."""
        perc = self.perceive(state, angle=angle)
        if perception_mask is not None:
            perc = perc * perception_mask
        pre_h = perc @ self.w1 + self.b1
        hidden = np.maximum(pre_h, 0.0)
        if neuron_mask is not None:
            hidden = hidden * neuron_mask
        ds = hidden @ self.w2 + self.b2
        return {"perception": perc, "pre_hidden": pre_h, "hidden": hidden, "ds": ds}

    def step(
        self,
        state: np.ndarray,
        fire_rate: float = 0.5,
        rng: Optional[np.random.Generator] = None,
        angle: float = 0.0,
        neuron_mask: Optional[np.ndarray] = None,
        perception_mask: Optional[np.ndarray] = None,
        channel_clamp: Optional[dict[int, float | np.ndarray]] = None,
        soft_clip: bool = True,
    ) -> np.ndarray:
        """Advance grid state by one NCA step."""
        pre_life = self.alive_mask(state)
        ds = self.forward_details(
            state,
            angle=angle,
            neuron_mask=neuron_mask,
            perception_mask=perception_mask,
        )["ds"]
        if fire_rate < 1.0:
            if rng is None:
                rng = np.random.default_rng()
            update_mask = (rng.random(state.shape[:2]) <= fire_rate).astype(np.float32)[..., None]
            ds = ds * update_mask
        next_state = state + ds
        post_life = self.alive_mask(next_state)
        life = (pre_life & post_life)[..., None]
        next_state = next_state * life
        if channel_clamp:
            for ch, val in channel_clamp.items():
                next_state[..., ch] = np.where(life[..., 0], val, 0.0)
        if soft_clip:
            next_state = np.clip(next_state, -10.0, 10.0)
        return next_state

    @staticmethod
    def alive_mask(state: np.ndarray, threshold: float = ALIVE_THRESHOLD) -> np.ndarray:
        return maximum_filter(state[..., 3], size=3, mode="wrap") > threshold


def make_seed(size: int = 72, channels: int = CHANNEL_N, center: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Create standard Distill single-pixel seed: RGB=0, A=1, hidden=1."""
    grid = np.zeros((size, size, channels), dtype=np.float32)
    cy, cx = center if center is not None else (size // 2, size // 2)
    grid[cy, cx, 3:] = 1.0
    return grid


def to_rgb(state: np.ndarray) -> np.ndarray:
    """Convert premultiplied RGBA state to displayable RGB on white background in [0, 1]."""
    rgba = state[..., :4]
    alpha = np.clip(rgba[..., 3:4], 0.0, 1.0)
    rgb = np.clip(rgba[..., :3] + (1.0 - alpha), 0.0, 1.0)
    return rgb


def apply_damage_circle(state: np.ndarray, cy: int, cx: int, radius: float) -> np.ndarray:
    """Zero out a circular patch of cells."""
    out = state.copy()
    h, w = out.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2
    out[mask] = 0.0
    return out


def apply_damage_half(state: np.ndarray, side: str = "top") -> np.ndarray:
    """Zero out half of the living bounding box ('top', 'bottom', 'left', 'right')."""
    out = state.copy()
    alive = np.argwhere(out[..., 3] > ALIVE_THRESHOLD)
    if len(alive) == 0:
        return out
    y_mid = int(np.round(alive[:, 0].mean()))
    x_mid = int(np.round(alive[:, 1].mean()))
    if side == "top":
        out[:y_mid, :] = 0.0
    elif side == "bottom":
        out[y_mid:, :] = 0.0
    elif side == "left":
        out[:, :x_mid] = 0.0
    elif side == "right":
        out[:, x_mid:] = 0.0
    else:
        raise ValueError(f"Unknown side: {side}")
    return out
