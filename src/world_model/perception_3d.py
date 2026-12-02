"""Phase 1 (VITA v2): Zero-Seed 3D Perspective Slot Perception, 3D Modular Residual DNA,
Passive-Video Observational DNA Distillation, and 3D Depth-Occlusion Healing.

Strict zero-leakage rules:
  - Perspective3DSlotPerceptor sees ONLY raw noisy 128x128x3 RGB frames (never ground-truth state).
  - Passive-video DNA distillation extracts 3D trajectories strictly from the perceptor's RGB output.
  - All 3D physics & residual field DNA cores are learned PyTorch neural networks (no hardcoded force laws).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import label as cc_label
from scipy.optimize import nnls

from src.world_model.world_3d import (
    BodyState3D,
    CAM_CX,
    CAM_CY,
    DEFAULT_FOCAL,
    DEFAULT_IMG_SIZE,
    DEFAULT_RADIUS,
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    Z_MAX,
    Z_MIN,
    project_point_3d,
    unproject_point_3d,
)


# ---------------------------------------------------------------------------
# 1. Zero-Seed 3D Perspective Slot Perceptor
# ---------------------------------------------------------------------------

class Perspective3DSlotPerceptor:
    """Discovers 3D objects from frame-0 perspective RGB with zero seeds and tracks (x, y, z)."""

    def __init__(
        self,
        img_size: int = DEFAULT_IMG_SIZE,
        focal: float = DEFAULT_FOCAL,
        ref_radius: float = DEFAULT_RADIUS,
        sat_thresh: float = 0.16,
        val_thresh: float = 0.22,
        min_area: int = 16,
    ):
        self.img_size = img_size
        self.focal = float(focal)
        self.ref_radius = float(ref_radius)
        self.sat_thresh = float(sat_thresh)
        self.val_thresh = float(val_thresh)
        self.min_area = int(min_area)

        self.n_slots: int = 0
        self.slot_chroma: Optional[np.ndarray] = None  # (K, 3) unit-normalized RGB prototypes
        self.slot_rgb: Optional[np.ndarray] = None     # (K, 3) raw mean RGB
        self.last_uv: Optional[np.ndarray] = None      # (K, 2)
        self.last_pos3d: Optional[np.ndarray] = None   # (K, 3)

    def _foreground_mask(self, frame: np.ndarray) -> np.ndarray:
        cmax = np.max(frame, axis=-1)
        cmin = np.min(frame, axis=-1)
        sat = cmax - cmin
        return (sat > self.sat_thresh) & (cmax > self.val_thresh)

    def _lift_component_to_3d(
        self,
        ys: np.ndarray,
        xs: np.ndarray,
        weights: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, float, float]:
        """Compute weighted sub-pixel (u, v), apparent radius r_px, circularity, and 3D (x, y, z)."""
        area = float(len(xs))
        w_sum = max(float(np.sum(weights)), 1e-6)
        u = float(np.sum(xs * weights) / w_sum)
        v = float(np.sum(ys * weights) / w_sum)

        # Effective pixel radius from area (with slight discrete pixel edge correction)
        r_px = float(np.sqrt(max(area, 1.0) / np.pi))
        z = float(np.clip(self.focal * self.ref_radius / max(r_px, 1.5), Z_MIN + 2.0, Z_MAX - 2.0))
        pos3d = unproject_point_3d(u, v, z, img_size=self.img_size, focal=self.focal)
        pos3d[0] = float(np.clip(pos3d[0], X_MIN + 2.0, X_MAX - 2.0))
        pos3d[1] = float(np.clip(pos3d[1], Y_MIN + 2.0, Y_MAX - 2.0))

        # Bounding-box shape metrics for occlusion detection
        bw = float(xs.max() - xs.min() + 1.0)
        bh = float(ys.max() - ys.min() + 1.0)
        aspect = max(bw / max(bh, 1.0), bh / max(bw, 1.0))
        fill = area / max(bw * bh, 1.0)
        return pos3d, u, v, r_px, float(aspect), float(fill)

    def discover_slots(self, frame0: np.ndarray) -> Dict[str, np.ndarray]:
        """Zero-seed discovery of all foreground 3D spheres from frame 0."""
        fg = self._foreground_mask(frame0)
        labeled, n_comp = cc_label(fg)

        slots_pos = []
        slots_uv = []
        slots_chroma = []
        slots_rgb = []

        for cid in range(1, n_comp + 1):
            ys, xs = np.where(labeled == cid)
            if len(xs) < self.min_area:
                continue
            pix = frame0[ys, xs]
            # Weight centroid slightly toward brighter core pixels for sub-pixel stability
            w = np.max(pix, axis=-1)
            pos3d, u, v, _, _, _ = self._lift_component_to_3d(ys.astype(np.float32), xs.astype(np.float32), w)
            mean_rgb = pix.mean(axis=0).astype(np.float32)
            chroma = mean_rgb / max(float(np.linalg.norm(mean_rgb)), 1e-6)

            slots_pos.append(pos3d)
            slots_uv.append(np.array([u, v], dtype=np.float32))
            slots_chroma.append(chroma)
            slots_rgb.append(mean_rgb)

        if len(slots_pos) == 0:
            self.n_slots = 0
            return {
                "pos3d": np.zeros((0, 3), dtype=np.float32),
                "uv": np.zeros((0, 2), dtype=np.float32),
                "visible": np.zeros((0,), dtype=bool),
            }

        # Deterministic ordering by screen x then y
        order = sorted(range(len(slots_uv)), key=lambda i: (float(slots_uv[i][0]), float(slots_uv[i][1])))
        self.n_slots = len(order)
        self.last_pos3d = np.stack([slots_pos[i] for i in order], axis=0)
        self.last_uv = np.stack([slots_uv[i] for i in order], axis=0)
        self.slot_chroma = np.stack([slots_chroma[i] for i in order], axis=0)
        self.slot_rgb = np.stack([slots_rgb[i] for i in order], axis=0)

        return {
            "pos3d": self.last_pos3d.copy(),
            "uv": self.last_uv.copy(),
            "visible": np.ones(self.n_slots, dtype=bool),
        }

    def observe_frame(
        self,
        frame: np.ndarray,
        pred_pos3d: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Observe a subsequent perspective frame and return 3D positions + self-detected occlusion mask."""
        if self.n_slots == 0 or self.slot_chroma is None:
            return self.discover_slots(frame)

        fg = self._foreground_mask(frame)
        H, W = fg.shape
        pos_out = np.zeros((self.n_slots, 3), dtype=np.float32)
        uv_out = np.zeros((self.n_slots, 2), dtype=np.float32)
        vis_out = np.zeros(self.n_slots, dtype=bool)
        area_out = np.zeros(self.n_slots, dtype=np.float32)

        ys_fg, xs_fg = np.where(fg)
        if len(xs_fg) == 0:
            return {
                "pos3d": self.last_pos3d.copy(),
                "uv": self.last_uv.copy(),
                "visible": vis_out,
                "area": area_out,
            }

        pix_fg = frame[ys_fg, xs_fg]
        norms = np.linalg.norm(pix_fg, axis=-1, keepdims=True)
        chroma_fg = pix_fg / np.maximum(norms, 1e-6)
        # Assign every foreground pixel to its highest-similarity discovered slot
        sims = chroma_fg @ self.slot_chroma.T  # (M, K)
        best_slot = np.argmax(sims, axis=-1)
        best_sim = sims[np.arange(len(xs_fg)), best_slot]

        for k in range(self.n_slots):
            sel = (best_slot == k) & (best_sim > 0.90)
            if not np.any(sel):
                pos_out[k] = pred_pos3d[k] if pred_pos3d is not None else self.last_pos3d[k]
                uv_out[k] = self.last_uv[k]
                vis_out[k] = False
                continue

            mask_k = np.zeros((H, W), dtype=bool)
            mask_k[ys_fg[sel], xs_fg[sel]] = True
            lbl_k, nc = cc_label(mask_k)

            # Pick the connected component closest to expected screen projection (or largest)
            if pred_pos3d is not None:
                pu, pv = project_point_3d(pred_pos3d[k], img_size=self.img_size, focal=self.focal)
                ref_z = float(pred_pos3d[k, 2])
            else:
                pu, pv = float(self.last_uv[k, 0]), float(self.last_uv[k, 1])
                ref_z = float(self.last_pos3d[k, 2])

            best_cid = -1
            best_score = -1e9
            for cid in range(1, nc + 1):
                cy, cx = np.where(lbl_k == cid)
                if len(cx) < 8:
                    continue
                dist_uv = float(np.hypot(cx.mean() - pu, cy.mean() - pv))
                score = float(len(cx)) - 2.5 * dist_uv
                if score > best_score:
                    best_score = score
                    best_cid = cid

            if best_cid < 0:
                pos_out[k] = pred_pos3d[k] if pred_pos3d is not None else self.last_pos3d[k]
                uv_out[k] = self.last_uv[k]
                vis_out[k] = False
                continue

            cy, cx = np.where(lbl_k == best_cid)
            area = float(len(cx))
            area_out[k] = area
            w = np.max(frame[cy, cx], axis=-1)
            pos3d, u, v, r_px, aspect, fill = self._lift_component_to_3d(
                cy.astype(np.float32), cx.astype(np.float32), w
            )

            # Purely visual / belief-consistent occlusion check (NO ground truth!)
            exp_r = self.focal * self.ref_radius / max(ref_z, 20.0)
            exp_area = float(np.pi * exp_r * exp_r)
            area_ratio = area / max(exp_area, 1.0)

            # Occluded if strongly shrunk vs expected depth, clipped into crescent, or tiny
            is_occluded = (
                area < self.min_area
                or area_ratio < 0.72
                or aspect > 1.36
                or fill < 0.60
            )

            if is_occluded:
                pos_out[k] = pred_pos3d[k] if pred_pos3d is not None else self.last_pos3d[k]
                uv_out[k] = np.array([u, v], dtype=np.float32)
                vis_out[k] = False
            else:
                pos_out[k] = pos3d
                uv_out[k] = np.array([u, v], dtype=np.float32)
                vis_out[k] = True
                self.last_pos3d[k] = pos3d
                self.last_uv[k] = uv_out[k]

        return {
            "pos3d": pos_out,
            "uv": uv_out,
            "visible": vis_out,
            "area": area_out,
        }


# ---------------------------------------------------------------------------
# 2. Learned 3D Modular Residual DNA Cores (Pure PyTorch, Zero Hardcoded Forces)
# ---------------------------------------------------------------------------

def _build_self_features_3d(pos: torch.Tensor, vel: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Build 18-D self features for Base 3D DNA (position, velocity, 6-wall clearances & lookahead)."""
    px = (pos[:, 0:1] - 32.0) / 32.0
    py = (pos[:, 1:2] - 32.0) / 32.0
    pz = (pos[:, 2:3] - 80.0) / 30.0
    vn = vel / 4.0

    r = radius[:, None]
    d_x0 = (pos[:, 0:1] - (X_MIN + r)) / 16.0
    d_x1 = ((X_MAX - r) - pos[:, 0:1]) / 16.0
    d_y0 = (pos[:, 1:2] - (Y_MIN + r)) / 16.0
    d_y1 = ((Y_MAX - r) - pos[:, 1:2]) / 16.0
    d_z0 = (pos[:, 2:3] - (Z_MIN + r)) / 16.0
    d_z1 = ((Z_MAX - r) - pos[:, 2:3]) / 16.0

    nxt = pos + vel
    pen_x0 = torch.relu((X_MIN + r) - nxt[:, 0:1]) / 4.0
    pen_x1 = torch.relu(nxt[:, 0:1] - (X_MAX - r)) / 4.0
    pen_y0 = torch.relu((Y_MIN + r) - nxt[:, 1:2]) / 4.0
    pen_y1 = torch.relu(nxt[:, 1:2] - (Y_MAX - r)) / 4.0
    pen_z0 = torch.relu((Z_MIN + r) - nxt[:, 2:3]) / 4.0
    pen_z1 = torch.relu(nxt[:, 2:3] - (Z_MAX - r)) / 4.0

    return torch.cat([
        px, py, pz, vn,
        d_x0, d_x1, d_y0, d_y1, d_z0, d_z1,
        pen_x0, pen_x1, pen_y0, pen_y1, pen_z0, pen_z1,
    ], dim=-1)


def _build_field_features_3d(pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
    """Build 8-D smooth spatial + velocity features for Residual 3D Field DNA (no wall terms)."""
    px = (pos[:, 0:1] - 32.0) / 32.0
    py = (pos[:, 1:2] - 32.0) / 32.0
    pz = (pos[:, 2:3] - 80.0) / 30.0
    vn = vel / 4.0
    r_xy = torch.sqrt(px * px + py * py + 1e-4)
    r_xz = torch.sqrt(px * px + pz * pz + 1e-4)
    return torch.cat([px, py, pz, vn, r_xy, r_xz], dim=-1)


class BasePhysicsDNA3D(nn.Module):
    """Compact learned 3D Base DNA: 3D inertia + 6-wall bounce + 3D sphere-sphere collision."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.f_self = nn.Sequential(
            nn.Linear(18, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )
        self.f_edge = nn.Sequential(
            nn.Linear(13, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 3),
        )

    def forward(self, pos: torch.Tensor, vel: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """Predict 3D velocity delta dv (N, 3) for N interacting bodies."""
        N = pos.shape[0]
        dv = self.f_self(_build_self_features_3d(pos, vel, radius))
        if N <= 1:
            return dv

        # Pairwise 3D edge impulses (only active within near-contact shell)
        diff_p = pos[None, :, :] - pos[:, None, :]      # (N, N, 3) p_j - p_i
        diff_v = vel[None, :, :] - vel[:, None, :]      # (N, N, 3) v_j - v_i
        dist = torch.sqrt(torch.sum(diff_p * diff_p, dim=-1, keepdim=True) + 1e-6)
        min_d = (radius[:, None] + radius[None, :]).unsqueeze(-1)
        eye_mask = 1.0 - torch.eye(N, device=pos.device, dtype=pos.dtype).unsqueeze(-1)
        near_mask = ((dist < (min_d + 6.0)).to(pos.dtype)) * eye_mask

        if float(near_mask.sum().item()) > 0.0:
            direction = diff_p / dist
            closing = -torch.sum(diff_v * direction, dim=-1, keepdim=True) / 4.0
            nxt_p = pos + vel
            nxt_diff = nxt_p[None, :, :] - nxt_p[:, None, :]
            nxt_dist = torch.sqrt(torch.sum(nxt_diff * nxt_diff, dim=-1, keepdim=True) + 1e-6)
            nxt_overlap = torch.relu(min_d - nxt_dist) / 4.0
            gap = (dist - min_d) / 8.0

            ef = torch.cat([
                diff_p / 16.0,
                diff_v / 4.0,
                dist / 16.0,
                gap,
                closing,
                nxt_overlap,
                direction,
            ], dim=-1)  # (N, N, 13)
            edge_dv = self.f_edge(ef) * near_mask
            dv = dv + edge_dv.sum(dim=1)
        return dv

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ResidualFieldDNA3D(nn.Module):
    """Tiny (~1.4k-param) modular 3D Residual Force Field DNA core."""

    def __init__(self, name: str = "res_3d", hidden: int = 32):
        super().__init__()
        self.name = name
        self.net = nn.Sequential(
            nn.Linear(8, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )
        # Initialize output small so new cores start near zero residual
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.02)

    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        return self.net(_build_field_features_3d(pos, vel))

    def predict_np(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            pt = torch.from_numpy(pos.astype(np.float32))
            vt = torch.from_numpy(vel.astype(np.float32))
            return self.forward(pt, vt).numpy().astype(np.float32)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ComposedPhysicsDNA3D:
    """Modular 3D World-Model Physics Core: Base DNA + weighted sum of frozen Residual DNA cores."""

    def __init__(
        self,
        base_dna: BasePhysicsDNA3D,
        residual_cores: Optional[Dict[str, ResidualFieldDNA3D]] = None,
    ):
        self.base_dna = base_dna
        self.residual_cores: Dict[str, ResidualFieldDNA3D] = dict(residual_cores or {})

    def add_core(self, name: str, core: ResidualFieldDNA3D):
        core.eval()
        for p in core.parameters():
            p.requires_grad_(False)
        self.residual_cores[name] = core

    def predict_dv(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        radius: np.ndarray,
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        with torch.no_grad():
            pt = torch.from_numpy(pos.astype(np.float32))
            vt = torch.from_numpy(vel.astype(np.float32))
            rt = torch.from_numpy(radius.astype(np.float32))
            dv = self.base_dna(pt, vt, rt).numpy().astype(np.float32)
            if weights:
                for name, w in weights.items():
                    if abs(w) > 1e-6 and name in self.residual_cores:
                        dv += float(w) * self.residual_cores[name](pt, vt).numpy().astype(np.float32)
        return dv

    def step_state(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        radius: np.ndarray,
        weights: Optional[Dict[str, float]] = None,
        is_static: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        dv = self.predict_dv(pos, vel, radius, weights=weights)
        new_vel = vel + dv
        if is_static is not None:
            new_vel[is_static] = 0.0
        new_pos = pos + new_vel
        # Safety arena bounds clamp matching physical walls
        r = radius[:, None]
        new_pos[:, 0] = np.clip(new_pos[:, 0], X_MIN + r[:, 0], X_MAX - r[:, 0])
        new_pos[:, 1] = np.clip(new_pos[:, 1], Y_MIN + r[:, 0], Y_MAX - r[:, 0])
        new_pos[:, 2] = np.clip(new_pos[:, 2], Z_MIN + r[:, 0], Z_MAX - r[:, 0])
        return new_pos.astype(np.float32), new_vel.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Training: Base 3D DNA + Passive-Video Observational Residual DNA Distillation
# ---------------------------------------------------------------------------

def train_base_3d_dna(
    n_episodes: int = 80,
    steps_per_ep: int = 35,
    epochs: int = 45,
    seed: int = 42,
) -> Tuple[BasePhysicsDNA3D, Dict[str, float]]:
    """Train BasePhysicsDNA3D on clean zero-field 3D motion (inertia + 6-wall + 3D collisions)."""
    from src.world_model.world_3d import sample_random_state_3d, step_multi_physics_3d

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos_list, vel_list, rad_list, dv_list = [], [], [], []

    for _ in range(n_episodes):
        st = sample_random_state_3d(rng, n_bodies=3, speed_range=(1.0, 2.8))
        for _ in range(steps_per_ep):
            nxt, _ = step_multi_physics_3d(st, weights={})
            pos_list.append(st.pos.copy())
            vel_list.append(st.vel.copy())
            rad_list.append(st.radius.copy())
            dv_list.append((nxt.vel - st.vel).copy())
            st = nxt

    model = BasePhysicsDNA3D(hidden=48)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_samples = len(pos_list)
    # Stack into (S, N, 3) for fast batching over bodies per scene
    P = torch.from_numpy(np.stack(pos_list, axis=0))
    V = torch.from_numpy(np.stack(vel_list, axis=0))
    R = torch.from_numpy(np.stack(rad_list, axis=0))
    Y = torch.from_numpy(np.stack(dv_list, axis=0))

    # Split 85/15
    split = int(0.85 * n_samples)
    train_idx = np.arange(split)
    val_idx = np.arange(split, n_samples)

    # Fast vectorized scene batch forward helper
    def batch_forward(p_b: torch.Tensor, v_b: torch.Tensor, r_b: torch.Tensor) -> torch.Tensor:
        B, N, _ = p_b.shape
        pf = p_b.reshape(B * N, 3)
        vf = v_b.reshape(B * N, 3)
        rf = r_b.reshape(B * N)
        dv = model.f_self(_build_self_features_3d(pf, vf, rf)).reshape(B, N, 3)

        diff_p = p_b[:, None, :, :] - p_b[:, :, None, :]  # (B, N, N, 3)
        diff_v = v_b[:, None, :, :] - v_b[:, :, None, :]
        dist = torch.sqrt(torch.sum(diff_p * diff_p, dim=-1, keepdim=True) + 1e-6)
        min_d = (r_b[:, :, None] + r_b[:, None, :]).unsqueeze(-1)
        eye = 1.0 - torch.eye(N, dtype=p_b.dtype).unsqueeze(0).unsqueeze(-1)
        near = ((dist < (min_d + 6.0)).to(p_b.dtype)) * eye

        direction = diff_p / dist
        closing = -torch.sum(diff_v * direction, dim=-1, keepdim=True) / 4.0
        nxt_p = p_b + v_b
        nxt_diff = nxt_p[:, None, :, :] - nxt_p[:, :, None, :]
        nxt_dist = torch.sqrt(torch.sum(nxt_diff * nxt_diff, dim=-1, keepdim=True) + 1e-6)
        nxt_overlap = torch.relu(min_d - nxt_dist) / 4.0
        gap = (dist - min_d) / 8.0

        ef = torch.cat([
            diff_p / 16.0, diff_v / 4.0, dist / 16.0, gap, closing, nxt_overlap, direction
        ], dim=-1)
        edge_dv = model.f_edge(ef) * near
        return dv + edge_dv.sum(dim=2)

    batch_size = 64
    for _ in range(epochs):
        perm = rng.permutation(train_idx)
        model.train()
        for start in range(0, len(perm), batch_size):
            ib = perm[start:start + batch_size]
            pred = batch_forward(P[ib], V[ib], R[ib])
            loss = torch.mean((pred - Y[ib]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        val_pred = batch_forward(P[val_idx], V[val_idx], R[val_idx])
        val_rmse = float(torch.sqrt(torch.mean((val_pred - Y[val_idx]) ** 2)).item())
    return model, {"val_dv_rmse": val_rmse, "n_params": model.count_params()}


def extract_passive_video_residuals_3d(
    videos: List[np.ndarray],
    base_dna: BasePhysicsDNA3D,
    accel_stride: int = 3,
    wall_margin: float = 7.5,
    pair_margin: float = 13.5,
    ref_radius: float = DEFAULT_RADIUS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harvest clean 3D observational acceleration residuals STRICTLY from raw RGB videos.

    Uses multi-step central finite differences across clean visible non-contact windows
    to suppress monocular pixel-quantization jitter by ~9x-81x.
    """
    pos_buf, vel_buf, res_buf = [], [], []
    s = int(accel_stride)

    for vid in videos:
        T = vid.shape[0]
        if T < 2 * s + 1:
            continue
        perc = Perspective3DSlotPerceptor(ref_radius=ref_radius)
        obs0 = perc.discover_slots(vid[0])
        K = perc.n_slots
        if K == 0:
            continue

        obs_pos = np.zeros((T, K, 3), dtype=np.float32)
        obs_vis = np.zeros((T, K), dtype=bool)
        obs_pos[0] = obs0["pos3d"]
        obs_vis[0] = obs0["visible"]

        for t in range(1, T):
            # Simple constant-velocity screen prediction for slot association only
            pred = obs_pos[t - 1] if t < 2 else (2.0 * obs_pos[t - 1] - obs_pos[t - 2])
            ob = perc.observe_frame(vid[t], pred_pos3d=pred)
            obs_pos[t] = ob["pos3d"]
            obs_vis[t] = ob["visible"]

        # Extract interior clean windows [t - s, t + s]
        rad_arr = np.full(K, ref_radius, dtype=np.float32)
        for t in range(s, T - s):
            win_vis = obs_vis[t - s:t + s + 1]  # (2s+1, K)
            win_pos = obs_pos[t - s:t + s + 1]  # (2s+1, K, 3)

            for k in range(K):
                if not np.all(win_vis[:, k]):
                    continue
                # Full-window wall clearance check (no wall bounce anywhere in [t-s, t+s])
                wk = win_pos[:, k, :]
                if (
                    np.any(wk[:, 0] < X_MIN + wall_margin) or np.any(wk[:, 0] > X_MAX - wall_margin)
                    or np.any(wk[:, 1] < Y_MIN + wall_margin) or np.any(wk[:, 1] > Y_MAX - wall_margin)
                    or np.any(wk[:, 2] < Z_MIN + wall_margin) or np.any(wk[:, 2] > Z_MAX - wall_margin)
                ):
                    continue
                # Full-window inter-body separation check (no sphere collision inside window)
                near_other = False
                for j in range(K):
                    if j == k:
                        continue
                    dists = np.linalg.norm(win_pos[:, j, :] - wk, axis=-1)
                    if np.any(dists < pair_margin):
                        near_other = True
                        break
                if near_other:
                    continue

                # Smooth central velocity and central acceleration (high SNR against pixel noise)
                p_t = obs_pos[t, k]
                v_t = (obs_pos[t + s, k] - obs_pos[t - s, k]) / float(2 * s)
                a_obs = (obs_pos[t + s, k] - 2.0 * obs_pos[t, k] + obs_pos[t - s, k]) / float(s * s)

                # Reject extreme visual outliers
                if float(np.linalg.norm(a_obs)) > 2.0:
                    continue

                with torch.no_grad():
                    pt = torch.from_numpy(p_t[None, :].astype(np.float32))
                    vt = torch.from_numpy(v_t[None, :].astype(np.float32))
                    rt = torch.from_numpy(rad_arr[0:1])
                    a_base = base_dna(pt, vt, rt).numpy()[0]

                pos_buf.append(p_t.astype(np.float32))
                vel_buf.append(v_t.astype(np.float32))
                res_buf.append((a_obs - a_base).astype(np.float32))

    if len(pos_buf) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
    return (
        np.stack(pos_buf, axis=0),
        np.stack(vel_buf, axis=0),
        np.stack(res_buf, axis=0),
    )


def train_residual_3d_from_passive_video(
    name: str,
    videos: List[np.ndarray],
    base_dna: BasePhysicsDNA3D,
    accel_stride: int = 3,
    epochs: int = 120,
    lr: float = 5e-3,
    seed: int = 42,
) -> Tuple[ResidualFieldDNA3D, Dict[str, float]]:
    """Distill a 3D Residual Field DNA core purely from unlabeled passive perspective RGB videos."""
    pos_np, vel_np, res_np = extract_passive_video_residuals_3d(
        videos, base_dna, accel_stride=accel_stride
    )
    return train_residual_3d_from_arrays(
        name=name, pos_np=pos_np, vel_np=vel_np, res_np=res_np,
        epochs=epochs, lr=lr, seed=seed,
    )


def train_residual_3d_from_arrays(
    name: str,
    pos_np: np.ndarray,
    vel_np: np.ndarray,
    res_np: np.ndarray,
    epochs: int = 120,
    lr: float = 5e-3,
    seed: int = 42,
) -> Tuple[ResidualFieldDNA3D, Dict[str, float]]:
    """Train a compact ResidualFieldDNA3D from harvested (pos, vel -> a_res) arrays with held-out validation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = len(pos_np)
    core = ResidualFieldDNA3D(name=name, hidden=32)
    if N < 20:
        return core, {"n_samples": int(N), "val_before": 0.0, "val_after": 0.0, "accepted": False}

    perm = rng.permutation(N)
    split = max(int(0.8 * N), 1)
    tr_i, va_i = perm[:split], perm[split:]

    P_tr = torch.from_numpy(pos_np[tr_i])
    V_tr = torch.from_numpy(vel_np[tr_i])
    Y_tr = torch.from_numpy(res_np[tr_i])

    P_va = torch.from_numpy(pos_np[va_i])
    V_va = torch.from_numpy(vel_np[va_i])
    Y_va = torch.from_numpy(res_np[va_i])

    val_before = float(torch.sqrt(torch.mean(Y_va ** 2)).item())

    opt = torch.optim.Adam(core.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = min(128, len(tr_i))
    for _ in range(epochs):
        core.train()
        p_idx = torch.randperm(len(tr_i))
        for start in range(0, len(tr_i), bs):
            ib = p_idx[start:start + bs]
            pred = core(P_tr[ib], V_tr[ib])
            loss = torch.mean((pred - Y_tr[ib]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    core.eval()
    with torch.no_grad():
        val_pred = core(P_va, V_va)
        val_after = float(torch.sqrt(torch.mean((val_pred - Y_va) ** 2)).item())

    gain = (val_before - val_after) / max(val_before, 1e-6)
    return core, {
        "n_samples": int(N),
        "n_params": int(core.count_params()),
        "val_before": val_before,
        "val_after": val_after,
        "val_gain_pct": float(100.0 * gain),
        "accepted": bool(gain > 0.15 and val_after < val_before),
    }


# ---------------------------------------------------------------------------
# 4. Online Living 3D Multi-DNA World Model (Online Weight Inference + 3D Occlusion Healing)
# ---------------------------------------------------------------------------

class OnlineMultiDNA3DWorldModel:
    """Living 3D World Model that tracks 3D slots, infers active DNA weights online via NNLS,
    and heals through 3D depth occlusions (object-behind-object or 3D pillar).
    """

    def __init__(
        self,
        composed_dna: ComposedPhysicsDNA3D,
        perceptor: Optional[Perspective3DSlotPerceptor] = None,
        accel_stride: int = 3,
        alpha_xy: float = 0.65,
        alpha_z: float = 0.42,
        vel_blend: float = 0.50,
    ):
        self.dna = composed_dna
        self.perceptor = perceptor or Perspective3DSlotPerceptor()
        self.accel_stride = int(accel_stride)
        self.alpha_xy = float(alpha_xy)
        self.alpha_z = float(alpha_z)
        self.vel_blend = float(vel_blend)

        self.core_names: List[str] = list(self.dna.residual_cores.keys())
        self.weights: Dict[str, float] = {k: 0.0 for k in self.core_names}

        self.belief_pos: Optional[np.ndarray] = None
        self.belief_vel: Optional[np.ndarray] = None
        self.radius: Optional[np.ndarray] = None

        self.obs_pos_hist: List[np.ndarray] = []
        self.obs_vis_hist: List[np.ndarray] = []
        self.G_acc: Optional[np.ndarray] = None
        self.b_acc: Optional[np.ndarray] = None
        self.n_nnls_obs: int = 0
        self.wounds: List[float] = []

    def reset_on_frame0(self, frame0: np.ndarray) -> Dict[str, np.ndarray]:
        self.core_names = list(self.dna.residual_cores.keys())
        self.weights = {k: 0.0 for k in self.core_names}
        M = len(self.core_names)
        self.G_acc = np.zeros((M, M), dtype=np.float64)
        self.b_acc = np.zeros(M, dtype=np.float64)
        self.n_nnls_obs = 0
        self.obs_pos_hist = []
        self.obs_vis_hist = []
        self.wounds = []

        ob0 = self.perceptor.discover_slots(frame0)
        K = self.perceptor.n_slots
        self.belief_pos = ob0["pos3d"].copy()
        self.belief_vel = np.zeros((K, 3), dtype=np.float32)
        self.radius = np.full(K, self.perceptor.ref_radius, dtype=np.float32)
        self.obs_pos_hist.append(ob0["pos3d"].copy())
        self.obs_vis_hist.append(ob0["visible"].copy())
        return {
            "belief_pos": self.belief_pos.copy(),
            "obs_pos": ob0["pos3d"].copy(),
            "visible": ob0["visible"].copy(),
            "weights": dict(self.weights),
            "wound": 0.0,
        }

    def _update_online_weights(self):
        """Infer non-negative DNA weights from clean multi-step central acceleration windows."""
        s = self.accel_stride
        T = len(self.obs_pos_hist)
        M = len(self.core_names)
        if M == 0 or T < 2 * s + 1:
            return

        t = T - 1 - s
        K = self.belief_pos.shape[0]
        win_pos = np.stack(self.obs_pos_hist[t - s:t + s + 1], axis=0)  # (2s+1, K, 3)
        win_vis = np.stack(self.obs_vis_hist[t - s:t + s + 1], axis=0)  # (2s+1, K)

        for k in range(K):
            if not np.all(win_vis[:, k]):
                continue
            wk = win_pos[:, k, :]
            margin = 6.5
            if (
                np.any(wk[:, 0] < X_MIN + margin) or np.any(wk[:, 0] > X_MAX - margin)
                or np.any(wk[:, 1] < Y_MIN + margin) or np.any(wk[:, 1] > Y_MAX - margin)
                or np.any(wk[:, 2] < Z_MIN + margin) or np.any(wk[:, 2] > Z_MAX - margin)
            ):
                continue
            near = False
            for j in range(K):
                if j != k and np.any(np.linalg.norm(win_pos[:, j, :] - wk, axis=-1) < 13.5):
                    near = True
                    break
            if near:
                continue

            p_t = self.obs_pos_hist[t][k]
            v_t = (self.obs_pos_hist[t + s][k] - self.obs_pos_hist[t - s][k]) / float(2 * s)
            a_obs = (self.obs_pos_hist[t + s][k] - 2.0 * self.obs_pos_hist[t][k] + self.obs_pos_hist[t - s][k]) / float(s * s)
            if float(np.linalg.norm(a_obs)) > 2.0:
                continue

            a_base = self.dna.predict_dv(p_t[None, :], v_t[None, :], self.radius[k:k + 1], weights={})[0]
            y_res = (a_obs - a_base).astype(np.float64)

            Phi = np.zeros((3, M), dtype=np.float64)
            for m_idx, name in enumerate(self.core_names):
                Phi[:, m_idx] = self.dna.residual_cores[name].predict_np(p_t[None, :], v_t[None, :])[0]

            # Decay gently to stay responsive while averaging out monocular z quantization
            self.G_acc = 0.985 * self.G_acc + Phi.T @ Phi
            self.b_acc = 0.985 * self.b_acc + Phi.T @ y_res
            self.n_nnls_obs += 1

        if self.n_nnls_obs >= 2:
            # Basis-energy guard + ridge regularization to suppress monocular z noise spikes
            active = np.diag(self.G_acc) > 1e-4
            w_vec = np.zeros(M, dtype=np.float64)
            if np.any(active):
                idx = np.where(active)[0]
                G_sub = self.G_acc[np.ix_(idx, idx)] + 2.5e-2 * np.eye(len(idx))
                b_sub = self.b_acc[idx]
                eigvals, eigvecs = np.linalg.eigh(G_sub)
                eigvals = np.maximum(eigvals, 1e-8)
                A_mat = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
                rhs = (eigvecs * (1.0 / np.sqrt(eigvals))) @ (eigvecs.T @ b_sub)
                w_sub, _ = nnls(A_mat, rhs)
                w_sub = np.clip(w_sub, 0.0, 2.0)
                w_vec[idx] = w_sub
            for m_idx, name in enumerate(self.core_names):
                self.weights[name] = float(w_vec[m_idx])

    def step(self, frame: np.ndarray) -> Dict[str, np.ndarray]:
        """Predict 3D next state via living DNA, observe RGB, heal occlusions, update weights."""
        t = len(self.obs_pos_hist)
        pred_pos, pred_vel = self.dna.step_state(
            self.belief_pos, self.belief_vel, self.radius, weights=self.weights
        )
        ob = self.perceptor.observe_frame(frame, pred_pos3d=pred_pos)
        obs_pos = ob["pos3d"]
        vis = ob["visible"]

        K = self.belief_pos.shape[0]
        new_pos = pred_pos.copy()
        new_vel = pred_vel.copy()
        wound_vals = []

        for k in range(K):
            if vis[k]:
                err = obs_pos[k] - pred_pos[k]
                wound_vals.append(float(np.linalg.norm(err)))
                if t == 1 and self.obs_vis_hist[-1][k]:
                    # Initialize velocity cleanly on frame 1 from consecutive observed positions
                    new_pos[k] = obs_pos[k]
                    new_vel[k] = obs_pos[k] - self.obs_pos_hist[-1][k]
                else:
                    # Contractive homeostatic pull (softer on monocular depth z to suppress pixel jitter)
                    new_pos[k, 0] = pred_pos[k, 0] + self.alpha_xy * err[0]
                    new_pos[k, 1] = pred_pos[k, 1] + self.alpha_xy * err[1]
                    new_pos[k, 2] = pred_pos[k, 2] + self.alpha_z * err[2]
                    # Update velocity ONLY from consecutive clean observations (avoid post-occlusion snap!)
                    if self.obs_vis_hist[-1][k]:
                        if t >= 2 and self.obs_vis_hist[-2][k]:
                            v_obs = 0.5 * (obs_pos[k] - self.obs_pos_hist[-2][k])
                        else:
                            v_obs = obs_pos[k] - self.obs_pos_hist[-1][k]
                        new_vel[k, :2] = (1.0 - self.vel_blend) * pred_vel[k, :2] + self.vel_blend * v_obs[:2]
                        vb_z = 0.45 * self.vel_blend
                        new_vel[k, 2] = (1.0 - vb_z) * pred_vel[k, 2] + vb_z * v_obs[2]
            else:
                # 3D Occlusion Healing: pure living DNA rollout!
                new_pos[k] = pred_pos[k]
                new_vel[k] = pred_vel[k]

        self.belief_pos = new_pos
        self.belief_vel = new_vel
        self.obs_pos_hist.append(obs_pos.copy())
        self.obs_vis_hist.append(vis.copy())

        self._update_online_weights()
        mean_wound = float(np.mean(wound_vals)) if wound_vals else 0.0
        self.wounds.append(mean_wound)

        return {
            "belief_pos": self.belief_pos.copy(),
            "belief_vel": self.belief_vel.copy(),
            "obs_pos": obs_pos.copy(),
            "visible": vis.copy(),
            "weights": dict(self.weights),
            "wound": mean_wound,
        }
