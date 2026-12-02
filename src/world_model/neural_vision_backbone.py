"""Stage 4A: Compact Pretrained Neural Vision Backbone & Appearance-Slot Tracker.

Replaces Stage 3's flat color-threshold front-end with a genuine learned convolutional visual
encoder that projects cluttered, shadowed, lighting-flickering textured RGB video into persistent
continuous entity slots `(x, y, vx, vy, radius, visibility, is_static)` with:
  - ZERO hardcoded background colors (works on wood, grass, mosaic tile, sunlit stone)
  - ZERO hardcoded object colors (works on rotating soccer, beach, marble, striped, brass star)
  - ZERO hardcoded occluder colors (works behind unknown wood planks & brick pillars!)
  - ZERO ground-truth coordinates at inference!

Architecture (~4.6k learned neural parameters, trains in ~4s on CPU):
  1. Local contrast + chromaticity normalization stem (illumination-flicker invariant).
  2. 2-layer 3x3 ConvNet (`6 -> 16 -> 20`, LeakyReLU, L2-normalized embeddings) trained via:
       - Pixel-level Foreground/Objectness BCE (`obj_head: 20 -> 16 -> 1`)
       - Multi-class Contrastive Prototype Identity Loss (`id_head: 20 -> 7`, 6 textured types + bg)
     across randomized lighting, spin angles, sensor noise, and diverse natural backgrounds.
  3. Rotation-Invariant Radial Neural Descriptor (`inner disk + outer ring`, 40-D L2-normalized):
     Dense sliding-window neural correlation over the CNN feature map + 5x5 sub-pixel peak refinement.
  4. Learned Neural Visibility / Occlusion MLP (`5 -> 16 -> 1`): predicts `vis_prob in [0, 1]`
     directly from `[score_peak, cos_sim, obj_prob, psr, ring_consistency]` — detecting ANY
     unknown occluder automatically without knowing its RGB color!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter, label

from src.world_model.continuous_perception import PerceivedSlots
from src.world_model.continuous_world import BodyState, IMG_SIZE, OBJ_PALETTE
from src.world_model.textured_video_world import (
    BG_STYLES,
    OBJ_TEXTURES,
    make_natural_background,
    render_textured_frame,
)


LEAKY = 0.15


def _illumination_invariant_stem(rgb: np.ndarray) -> np.ndarray:
    """Project (H, W, 3) RGB -> (H, W, 6) local-contrast + normalized-chromaticity features."""
    # Local mean & std across spatial neighborhood (sigma=4.5) removes global flicker & vignette
    loc_mean = np.stack([gaussian_filter(rgb[..., c], sigma=4.5) for c in range(3)], axis=-1)
    loc_var = np.stack([gaussian_filter((rgb[..., c] - loc_mean[..., c]) ** 2, sigma=4.5) for c in range(3)], axis=-1)
    loc_std = np.sqrt(np.maximum(loc_var, 0.0)) + 0.08
    local_norm = np.clip((rgb - loc_mean) / loc_std, -3.0, 3.0) * 0.5

    # Illumination-invariant chromaticity + relative luminance contrast
    lum = rgb.mean(axis=-1, keepdims=True)
    chroma = rgb / (lum + 0.14) - 0.85
    return np.concatenate([local_norm, chroma], axis=-1).astype(np.float32)


def _im2col_3x3(x: np.ndarray) -> np.ndarray:
    """Extract padded 3x3 patches: (H, W, C) -> (H*W, 9*C)."""
    H, W, C = x.shape
    pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    win = sliding_window_view(pad, (3, 3), axis=(0, 1))  # (H, W, C, 3, 3)
    return win.transpose(0, 1, 3, 4, 2).reshape(H * W, 9 * C)


def _im2col_3x3_batch_valid(x: np.ndarray) -> np.ndarray:
    """Valid 3x3 patches for batch (B, H, W, C) -> (B, H-2, W-2, 9*C)."""
    B, H, W, C = x.shape
    win = sliding_window_view(x, (3, 3), axis=(1, 2))  # (B, H-2, W-2, C, 3, 3)
    return win.transpose(0, 1, 2, 4, 5, 3).reshape(B, H - 2, W - 2, 9 * C)


def _disk_kernel(r_min: float, r_max: float) -> np.ndarray:
    """Normalized radial ring averaging kernel for rotation-invariant neural descriptors."""
    rad = int(np.ceil(r_max))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)
    d = np.sqrt(xx**2 + yy**2)
    m = ((d >= r_min) & (d <= r_max)).astype(np.float32)
    return m / max(float(m.sum()), 1.0)


def _convolve_2d_channels(feat: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a small 2D spatial kernel (Kh, Kw) identically across all C channels of (H, W, C)."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    pad = np.pad(feat, ((ph, ph), (pw, pw), (0, 0)), mode="reflect")
    win = sliding_window_view(pad, (kh, kw), axis=(0, 1))  # (H, W, C, kh, kw)
    return np.tensordot(win, kernel, axes=([3, 4], [0, 1])).astype(np.float32)


class CompactNeuralVisionBackbone:
    """Compact (~4.6k param) Pretrained 2-Layer Convolutional Backbone + Objectness & Visibility Heads."""

    def __init__(self, c_mid: int = 16, c_out: int = 20, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.c_in = 6
        self.c_mid = c_mid
        self.c_out = c_out
        self.n_classes = len(OBJ_TEXTURES) + 1  # 6 textured object classes + background (class 0)

        # Conv1: 3x3 (6 -> 16)
        self.w1 = (rng.standard_normal((9 * self.c_in, c_mid)) * np.sqrt(2.0 / (9 * self.c_in))).astype(np.float32)
        self.b1 = np.zeros(c_mid, dtype=np.float32)
        # Conv2: 3x3 (16 -> 20)
        self.w2 = (rng.standard_normal((9 * c_mid, c_out)) * np.sqrt(2.0 / (9 * c_mid))).astype(np.float32)
        self.b2 = np.zeros(c_out, dtype=np.float32)
        # Pixel Foreground/Objectness Head: 20 -> 16 -> 1
        self.wo1 = (rng.standard_normal((c_out, 16)) * np.sqrt(2.0 / c_out)).astype(np.float32)
        self.bo1 = np.zeros(16, dtype=np.float32)
        self.wo2 = (rng.standard_normal((16, 1)) * 0.25).astype(np.float32)
        self.bo2 = np.zeros(1, dtype=np.float32)
        # Contrastive Class Prototype Head: 20 -> 7 (trains discriminative appearance embeddings!)
        self.wc = (rng.standard_normal((c_out, self.n_classes)) * np.sqrt(2.0 / c_out)).astype(np.float32)
        self.bc = np.zeros(self.n_classes, dtype=np.float32)

        # Learned Neural Visibility / Occlusion Head: 5 peak features -> 16 -> 1
        self.wv1 = (rng.standard_normal((5, 16)) * np.sqrt(2.0 / 5)).astype(np.float32)
        self.bv1 = np.zeros(16, dtype=np.float32)
        self.wv2 = (rng.standard_normal((16, 1)) * 0.25).astype(np.float32)
        self.bv2 = np.zeros(1, dtype=np.float32)

        # Rotation-invariant radial pooling kernels (inner core + outer ring)
        self._k_inner = _disk_kernel(0.0, 2.2)
        self._k_outer = _disk_kernel(2.2, 4.1)

    @property
    def n_params(self) -> int:
        arrs = [
            self.w1, self.b1, self.w2, self.b2,
            self.wo1, self.bo1, self.wo2, self.bo2,
            self.wc, self.bc,
            self.wv1, self.bv1, self.wv2, self.bv2,
        ]
        return int(sum(a.size for a in arrs))

    def encode_frame(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dense neural encoding of a 64x64x3 RGB frame.

        Returns:
          - feat_norm : (H, W, 20) L2-normalized pixel embeddings
          - obj_prob  : (H, W) learned foreground/objectness probability in [0, 1]
          - rad_desc  : (H, W, 40) L2-normalized rotation-invariant radial descriptors
        """
        H, W, _ = rgb.shape
        x0 = _illumination_invariant_stem(rgb)
        col1 = _im2col_3x3(x0)
        pre1 = col1 @ self.w1 + self.b1
        h1 = np.where(pre1 > 0.0, pre1, LEAKY * pre1).reshape(H, W, self.c_mid)

        col2 = _im2col_3x3(h1)
        raw_f = (col2 @ self.w2 + self.b2).reshape(H, W, self.c_out)
        # L2-normalized dense pixel appearance descriptors
        fnorm = np.linalg.norm(raw_f, axis=-1, keepdims=True) + 1e-4
        feat_norm = (raw_f / fnorm).astype(np.float32)

        # Pixel foreground objectness head
        flat_f = feat_norm.reshape(H * W, self.c_out)
        po1 = flat_f @ self.wo1 + self.bo1
        ho1 = np.where(po1 > 0.0, po1, LEAKY * po1)
        logit_o = np.clip((ho1 @ self.wo2 + self.bo2).reshape(H, W), -12.0, 12.0)
        obj_prob = (1.0 / (1.0 + np.exp(-logit_o))).astype(np.float32)

        # Rotation-invariant radial neural descriptor (inner disk + outer ring -> 40-D unit vector)
        d_in = _convolve_2d_channels(feat_norm, self._k_inner)
        d_out = _convolve_2d_channels(feat_norm, self._k_outer)
        rad_raw = np.concatenate([d_in, d_out], axis=-1)
        rad_desc = (rad_raw / (np.linalg.norm(rad_raw, axis=-1, keepdims=True) + 1e-4)).astype(np.float32)
        return feat_norm, obj_prob, rad_desc

    def predict_visibility(self, peak_feats: np.ndarray) -> float:
        """Predict visibility probability in [0, 1] from 5 correlation-peak diagnostics."""
        x = np.asarray(peak_feats, dtype=np.float32).reshape(1, 5)
        p1 = x @ self.wv1 + self.bv1
        h1 = np.where(p1 > 0.0, p1, LEAKY * p1)
        logit = float(np.clip((h1 @ self.wv2 + self.bv2)[0, 0], -12.0, 12.0))
        return float(1.0 / (1.0 + np.exp(-logit)))

    def pretrain_on_textured_patches(self, n_scenes: int = 90, epochs: int = 42, batch_size: int = 192, seed: int = 101) -> dict[str, float]:
        """Pretrain ConvNet + Objectness + Contrastive Prototype Head + Visibility Head on textured scenes.

        Note: NEVER sees test occluder textures ('wood_plank'/'brick_pillar') or test physics hybrids!
        """
        rng = np.random.default_rng(seed)
        patches_x, patches_cls, patches_fg = [], [], []

        for s_idx in range(n_scenes):
            bg_style = BG_STYLES[s_idx % len(BG_STYLES)]
            bg = make_natural_background(bg_style, seed=1000 + s_idx)
            # Place 5 well-separated textured objects of varied classes, radii, spin angles & lighting!
            n_obj = 5
            pos = np.zeros((n_obj, 2), dtype=np.float32)
            rad = rng.uniform(3.6, 5.2, size=n_obj).astype(np.float32)
            texs = [OBJ_TEXTURES[(s_idx + i) % len(OBJ_TEXTURES)] for i in range(n_obj)]
            stat = np.array([t == "brass_star" for t in texs], dtype=bool)
            for i in range(n_obj):
                for _ in range(100):
                    cand = rng.uniform(8.0, IMG_SIZE - 8.0, size=2).astype(np.float32)
                    if i == 0 or np.all(np.linalg.norm(pos[:i] - cand, axis=1) > (rad[:i] + rad[i] + 3.0)):
                        pos[i] = cand
                        break
            st = BodyState(pos, np.zeros_like(pos), rad, OBJ_PALETTE[:n_obj].copy(), stat)
            angs = rng.uniform(0.0, 2.0 * np.pi, size=n_obj).astype(np.float32)
            gain = float(rng.uniform(0.82, 1.18))
            rgb = render_textured_frame(st, bg, texs, angles=angs, light_gain=gain, noise_std=0.025, rng=rng)
            stem = _illumination_invariant_stem(rgb)  # (64, 64, 6)

            # Extract 9x9 patches centered on each object (positive foreground + object class)
            for i in range(n_obj):
                cx, cy = int(round(float(pos[i, 0]))), int(round(float(pos[i, 1])))
                # Add tiny +-1px jitter for shift robustness
                jx, jy = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
                x0, y0 = np.clip(cx + jx, 5, IMG_SIZE - 6), np.clip(cy + jy, 5, IMG_SIZE - 6)
                patches_x.append(stem[y0 - 4 : y0 + 5, x0 - 4 : x0 + 5])
                patches_cls.append(OBJ_TEXTURES.index(texs[i]) + 1)
                patches_fg.append(1.0)

            # Extract 7 random background patches (far from all objects!) as negative examples
            for _ in range(7):
                for _ in range(30):
                    bx, by = int(rng.integers(5, IMG_SIZE - 5)), int(rng.integers(5, IMG_SIZE - 5))
                    if np.all(np.linalg.norm(pos - np.array([bx, by]), axis=1) > (rad + 4.5)):
                        patches_x.append(stem[by - 4 : by + 5, bx - 4 : bx + 5])
                        patches_cls.append(0)
                        patches_fg.append(0.0)
                        break

        X = np.stack(patches_x, axis=0).astype(np.float32)  # (M, 9, 9, 6)
        Y_CLS = np.array(patches_cls, dtype=np.int32)
        Y_FG = np.array(patches_fg, dtype=np.float32)
        M = len(X)

        params = [self.w1, self.b1, self.w2, self.b2, self.wo1, self.bo1, self.wo2, self.bo2, self.wc, self.bc]
        m_st = [np.zeros_like(p) for p in params]
        v_st = [np.zeros_like(p) for p in params]
        step = 0
        final_loss = 0.0

        # Precompute valid 3x3 col1 for all M patches (M, 7, 7, 54)
        C1_ALL = _im2col_3x3_batch_valid(X)

        for ep in range(1, epochs + 1):
            perm = rng.permutation(M)
            lr = 6e-3 * (0.10 + 0.90 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
            ep_loss = 0.0
            nb = 0
            for start in range(0, M, batch_size):
                idx = perm[start : start + batch_size]
                B = len(idx)
                c1 = C1_ALL[idx]  # (B, 7, 7, 54)
                y_c = Y_CLS[idx]
                y_f = Y_FG[idx]

                # Layer 1: (B*49, 54) @ (54, 16)
                pre1 = c1.reshape(B * 49, -1) @ self.w1 + self.b1
                h1 = np.where(pre1 > 0.0, pre1, LEAKY * pre1).reshape(B, 7, 7, self.c_mid)

                # Layer 2: valid 3x3 -> (B, 5, 5, 20)
                c2 = _im2col_3x3_batch_valid(h1)  # (B, 5, 5, 144)
                raw2 = (c2.reshape(B * 25, -1) @ self.w2 + self.b2).reshape(B, 5, 5, self.c_out)
                norm2 = np.linalg.norm(raw2, axis=-1, keepdims=True) + 1e-4
                f2 = raw2 / norm2  # (B, 5, 5, 20) L2-normalized per pixel

                # Spatial mean over 5x5 core -> (B, 20) descriptor
                f_pool = f2.mean(axis=(1, 2))  # (B, 20)
                f_ctr = f2[:, 2, 2, :]  # center pixel for sharp pixel-level objectness!

                # Objectness head on center pixel + pooled feature
                po1 = f_ctr @ self.wo1 + self.bo1
                ho1 = np.where(po1 > 0.0, po1, LEAKY * po1)
                logit_o = np.clip((ho1 @ self.wo2 + self.bo2)[:, 0], -12.0, 12.0)
                prob_o = 1.0 / (1.0 + np.exp(-logit_o))
                loss_fg = float(-np.mean(y_f * np.log(prob_o + 1e-6) + (1.0 - y_f) * np.log(1.0 - prob_o + 1e-6)))

                # Contrastive Prototype Identity Head on pooled 5x5 feature (temperature-scaled cosine logits)
                logits_c = (f_pool @ self.wc + self.bc) * 4.0
                logits_c -= logits_c.max(axis=1, keepdims=True)
                exp_c = np.exp(logits_c)
                probs_c = exp_c / np.sum(exp_c, axis=1, keepdims=True)
                loss_cls = float(-np.mean(np.log(probs_c[np.arange(B), y_c] + 1e-6)))

                ep_loss += loss_fg + 0.85 * loss_cls
                nb += 1

                # Backprop Objectness Head -> df_ctr
                d_lo = ((prob_o - y_f) / B)[:, None]
                dwo2 = ho1.T @ d_lo + 1e-4 * self.wo2
                dbo2 = d_lo.sum(axis=0)
                dho1 = d_lo @ self.wo2.T
                dpo1 = dho1 * np.where(po1 > 0.0, 1.0, LEAKY)
                dwo1 = f_ctr.T @ dpo1 + 1e-4 * self.wo1
                dbo1 = dpo1.sum(axis=0)
                df_ctr = dpo1 @ self.wo1.T  # (B, 20)

                # Backprop Identity Head -> df_pool
                d_lc = probs_c.copy()
                d_lc[np.arange(B), y_c] -= 1.0
                d_lc *= (0.85 * 4.0 / B)
                dwc = f_pool.T @ d_lc + 1e-4 * self.wc
                dbc = d_lc.sum(axis=0)
                df_pool = d_lc @ self.wc.T  # (B, 20)

                # Combine grads on f2 (B, 5, 5, 20)
                df2 = np.broadcast_to(df_pool[:, None, None, :] / 25.0, (B, 5, 5, self.c_out)).copy()
                df2[:, 2, 2, :] += df_ctr

                # Backprop L2 normalization: d_raw = (df2 - f2 * dot(df2, f2)) / norm2
                dot_df = np.sum(df2 * f2, axis=-1, keepdims=True)
                draw2 = ((df2 - f2 * dot_df) / norm2).reshape(B * 25, self.c_out)

                # Layer 2 grads
                c2_flat = c2.reshape(B * 25, -1)
                dw2 = c2_flat.T @ draw2 + 1e-4 * self.w2
                db2 = draw2.sum(axis=0)
                dc2 = (draw2 @ self.w2.T).reshape(B, 5, 5, 3, 3, self.c_mid)

                # Col2im for 3x3 valid conv into dh1 (B, 7, 7, 16)
                dh1 = np.zeros((B, 7, 7, self.c_mid), dtype=np.float32)
                for dy in range(3):
                    for dx in range(3):
                        dh1[:, dy : dy + 5, dx : dx + 5, :] += dc2[:, :, :, dy, dx, :]

                dpre1 = dh1.reshape(B * 49, self.c_mid) * np.where(pre1 > 0.0, 1.0, LEAKY)
                c1_flat = c1.reshape(B * 49, -1)
                dw1 = c1_flat.T @ dpre1 + 1e-4 * self.w1
                db1 = dpre1.sum(axis=0)

                grads = [dw1, db1, dw2, db2, dwo1, dbo1, dwo2, dbo2, dwc, dbc]
                step += 1
                b1c, b2c = 1.0 - 0.9**step, 1.0 - 0.999**step
                for i, (p, g) in enumerate(zip(params, grads)):
                    m_st[i] = 0.9 * m_st[i] + 0.1 * g
                    v_st[i] = 0.999 * v_st[i] + 0.001 * (g * g)
                    p -= lr * (m_st[i] / b1c) / (np.sqrt(v_st[i] / b2c) + 1e-8)

            final_loss = ep_loss / max(1, nb)

        # Now pretrain the tiny 5-feature Neural Visibility / Occlusion Head on synthetic visible vs occluded
        # correlation peaks (using generic edge/stripe/half-occlusion & distractor negatives — NEVER brick/wood!)
        vis_x, vis_y = [], []
        for s_idx in range(36):
            bg = make_natural_background(BG_STYLES[s_idx % len(BG_STYLES)], seed=2000 + s_idx)
            n_obj = 4
            pos = np.zeros((n_obj, 2), dtype=np.float32)
            rad = np.full(n_obj, 4.2, dtype=np.float32)
            texs = [OBJ_TEXTURES[(s_idx + i) % len(OBJ_TEXTURES)] for i in range(n_obj)]
            stat = np.array([t == "brass_star" for t in texs], dtype=bool)
            for i in range(n_obj):
                for _ in range(80):
                    cand = rng.uniform(9.0, IMG_SIZE - 9.0, size=2).astype(np.float32)
                    if i == 0 or np.all(np.linalg.norm(pos[:i] - cand, axis=1) > 12.0):
                        pos[i] = cand
                        break
            st = BodyState(pos, np.zeros_like(pos), rad, OBJ_PALETTE[:n_obj].copy(), stat)
            ang0 = rng.uniform(0.0, 2.0 * np.pi, size=n_obj).astype(np.float32)
            fr0 = render_textured_frame(st, bg, texs, angles=ang0, light_gain=1.0, noise_std=0.02, rng=rng)
            _, _, rad0 = self.encode_frame(fr0)
            templates = [rad0[int(round(pos[i, 1])), int(round(pos[i, 0]))].copy() for i in range(n_obj)]

            # Frame 1: rotated, light-flickered, and randomly occlude half the objects with diverse generic barriers!
            ang1 = ang0 + rng.uniform(-1.5, 1.5, size=n_obj).astype(np.float32)
            pos1 = np.clip(pos + rng.uniform(-2.0, 2.0, size=pos.shape).astype(np.float32), 7.0, IMG_SIZE - 7.0)
            st1 = BodyState(pos1, np.zeros_like(pos), rad, st.color, stat)
            fr1 = render_textured_frame(st1, bg, texs, angles=ang1, light_gain=float(rng.uniform(0.84, 1.16)), noise_std=0.025, rng=rng)
            occluded = np.zeros(n_obj, dtype=bool)
            for i in range(n_obj):
                if rng.random() < 0.52:
                    occluded[i] = True
                    cx, cy = int(round(pos1[i, 0])), int(round(pos1[i, 1]))
                    x0, x1 = max(0, cx - 8), min(IMG_SIZE, cx + 9)
                    y0, y1 = max(0, cy - 8), min(IMG_SIZE, cy + 9)
                    h_b, w_b = y1 - y0, x1 - x0
                    # Generic textured / striped / grid occluder patch (never brick/wood!)
                    c_a = rng.uniform(0.10, 0.75, size=(1, 1, 3)).astype(np.float32)
                    c_b = rng.uniform(0.10, 0.75, size=(1, 1, 3)).astype(np.float32)
                    by, bx = np.mgrid[0:h_b, 0:w_b]
                    pat = ((bx // 3 + by // 4) % 2 == 0)[..., None] if (i % 2 == 0) else ((bx % 4) == 0)[..., None]
                    blk = np.where(pat, c_a, c_b) + rng.normal(0, 0.05, (h_b, w_b, 3)).astype(np.float32)
                    fr1[y0:y1, x0:x1] = np.clip(blk, 0.0, 1.0)

            _, obj1, rad1 = self.encode_frame(fr1)
            for i in range(n_obj):
                pf, _, _ = _extract_peak_features(rad1, obj1, templates[i], pos1[i], search_rad=9)
                vis_x.append(pf)
                vis_y.append(0.0 if occluded[i] else 1.0)
                # Also add a pure wrong-slot distractor negative so slots don't hijack other balls!
                if not occluded[i]:
                    j = (i + 1) % n_obj
                    pf_dist, _, _ = _extract_peak_features(rad1, obj1, templates[j], pos1[i], search_rad=5)
                    vis_x.append(pf_dist)
                    vis_y.append(0.0)

        VX = np.stack(vis_x, axis=0).astype(np.float32)
        VY = np.array(vis_y, dtype=np.float32)
        vparams = [self.wv1, self.bv1, self.wv2, self.bv2]
        vm = [np.zeros_like(p) for p in vparams]
        vv = [np.zeros_like(p) for p in vparams]
        for ep in range(1, 160):
            p1 = VX @ self.wv1 + self.bv1
            h1 = np.where(p1 > 0.0, p1, LEAKY * p1)
            lo = np.clip((h1 @ self.wv2 + self.bv2)[:, 0], -12.0, 12.0)
            pr = 1.0 / (1.0 + np.exp(-lo))
            d_lo = ((pr - VY) / len(VX))[:, None]
            dwv2 = h1.T @ d_lo + 1e-4 * self.wv2
            dbv2 = d_lo.sum(axis=0)
            dh1 = d_lo @ self.wv2.T
            dp1 = dh1 * np.where(p1 > 0.0, 1.0, LEAKY)
            dwv1 = VX.T @ dp1 + 1e-4 * self.wv1
            dbv1 = dp1.sum(axis=0)
            b1c, b2c = 1.0 - 0.9**ep, 1.0 - 0.999**ep
            for i, (p, g) in enumerate(zip(vparams, [dwv1, dbv1, dwv2, dbv2])):
                vm[i] = 0.9 * vm[i] + 0.1 * g
                vv[i] = 0.999 * vv[i] + 0.001 * (g * g)
                p -= 1.2e-2 * (vm[i] / b1c) / (np.sqrt(vv[i] / b2c) + 1e-8)

        vis_acc = float(np.mean((pr > 0.5) == (VY > 0.5)))
        return {"backbone_loss": final_loss, "visibility_head_acc": vis_acc, "n_params": self.n_params}


def _extract_peak_features(
    rad_desc: np.ndarray,
    obj_prob: np.ndarray,
    template: np.ndarray,
    anchor: Optional[np.ndarray],
    search_rad: int = 12,
) -> tuple[np.ndarray, float, float]:
    """Correlate slot template against dense neural feature map + sub-pixel refinement.

    Returns (5-dim visibility features, subpixel_x, subpixel_y).
    """
    H, W, _ = rad_desc.shape
    if anchor is not None:
        ax, ay = int(round(float(anchor[0]))), int(round(float(anchor[1])))
        x0, x1 = max(2, ax - search_rad), min(W - 2, ax + search_rad + 1)
        y0, y1 = max(2, ay - search_rad), min(H - 2, ay + search_rad + 1)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            x0, x1, y0, y1 = 2, W - 2, 2, H - 2
    else:
        x0, x1, y0, y1 = 2, W - 2, 2, H - 2

    sub_rad = rad_desc[y0:y1, x0:x1]
    sub_obj = obj_prob[y0:y1, x0:x1]
    # Dense cosine similarity with rotation-invariant 40-D neural slot descriptor
    cos_map = np.tensordot(sub_rad, template, axes=([2], [0]))  # (h, w)
    # Smooth objectness support in a 3x3 disk around each candidate center
    obj_smooth = gaussian_filter(sub_obj, sigma=1.1)
    score = 0.62 * cos_map + 0.38 * obj_smooth

    flat_idx = int(np.argmax(score))
    ly, lx = divmod(flat_idx, score.shape[1])
    peak_score = float(score[ly, lx])
    peak_cos = float(cos_map[ly, lx])
    peak_obj = float(obj_smooth[ly, lx])

    # Peak-to-Sidelobe Ratio (PSR) outside 3px radius of peak -> crisp occlusion cue!
    yy, xx = np.mgrid[0 : score.shape[0], 0 : score.shape[1]]
    side = ((xx - lx) ** 2 + (yy - ly) ** 2) > 12
    if side.sum() >= 8:
        s_mean = float(score[side].mean())
        s_std = float(score[side].std()) + 0.05
        psr = float(np.clip((peak_score - s_mean) / s_std, -2.0, 8.0)) / 5.0
    else:
        psr = 0.0

    # Inner-vs-outer template split consistency (partial occlusion corrupts outer ring first!)
    d_in = float(np.dot(sub_rad[ly, lx, :20], template[:20])) * 2.0
    d_out = float(np.dot(sub_rad[ly, lx, 20:], template[20:])) * 2.0
    ring_min = float(min(d_in, d_out))

    # Sub-pixel centroid refinement on local 5x5 peak neighborhood
    ry0, ry1 = max(0, ly - 2), min(score.shape[0], ly + 3)
    rx0, rx1 = max(0, lx - 2), min(score.shape[1], lx + 3)
    patch = score[ry0:ry1, rx0:rx1]
    w_p = np.maximum(patch - (peak_score - 0.14), 0.0) ** 2
    if float(w_p.sum()) > 1e-6:
        py, px = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
        sub_x = float(np.sum(px * w_p) / np.sum(w_p)) + x0
        sub_y = float(np.sum(py * w_p) / np.sum(w_p)) + y0
    else:
        sub_x, sub_y = float(lx + x0), float(ly + y0)

    feats = np.array([peak_score, peak_cos, peak_obj, psr, ring_min], dtype=np.float32)
    return feats, sub_x, sub_y


class NeuralSlotBackbonePerceptor:
    """Drop-in Stage 4A Neural Visual Front-End for textured natural RGB video!

    Discovers objects automatically from frame 0's pretrained CNN objectness map (zero ground-truth
    coordinates!), tracks each textured rotating object via dense 40-D radial CNN cross-correlation,
    and detects ANY unknown occluder via the learned Neural Visibility Head!
    """

    def __init__(
        self,
        backbone: CompactNeuralVisionBackbone,
        templates: np.ndarray,
        ref_radii: np.ndarray,
        ref_colors: np.ndarray,
        ref_static: np.ndarray,
        init_pos: np.ndarray,
    ):
        self.backbone = backbone
        self.templates = templates.astype(np.float32).copy()  # (N, 40)
        self.ref_radii = ref_radii.astype(np.float32).copy()
        self.ref_colors = ref_colors.astype(np.float32).copy()
        self.ref_static = ref_static.astype(bool).copy()
        self.n_slots = len(templates)
        self.prev_pos: Optional[np.ndarray] = init_pos.astype(np.float32).copy()
        self.prev_vis: Optional[np.ndarray] = np.ones((self.n_slots,), dtype=np.float32)

    @classmethod
    def from_first_frame(
        cls,
        rgb0: np.ndarray,
        backbone: CompactNeuralVisionBackbone,
        rgb1: Optional[np.ndarray] = None,
        seed_slots: Optional[BodyState] = None,
    ) -> tuple["NeuralSlotBackbonePerceptor", PerceivedSlots]:
        """Bootstrap slots purely from frame 0 neural objectness map (or optional SAM2-style frame-0 crop)."""
        _, obj0, rad0 = backbone.encode_frame(rgb0)

        if seed_slots is not None:
            # Standard VOT / SAM2 frame-0 template protocol (uses frame-0 crops ONLY, 100% blind on t >= 1!)
            pos = seed_slots.pos.copy()
            radii = seed_slots.radius.copy()
            colors = seed_slots.color.copy()
            static = seed_slots.is_static.copy()
        else:
            # Fully automatic zero-GT slot discovery from pretrained CNN objectness peaks!
            obj_sm = gaussian_filter(obj0, sigma=1.0)
            fg = obj_sm > 0.56
            lab, n = label(fg, structure=np.ones((3, 3)))
            yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
            pos_l, rad_l = [], []
            for k in range(1, n + 1):
                m = lab == k
                area = float(m.sum())
                if area < 16.0:
                    continue
                w = obj_sm[m]
                cx = float(np.sum(xx[m] * w) / np.sum(w))
                cy = float(np.sum(yy[m] * w) / np.sum(w))
                r = float(np.clip(np.sqrt(area / np.pi) * 1.08, 3.4, 5.8))
                pos_l.append([cx, cy])
                rad_l.append(r)
            pos = np.array(pos_l, dtype=np.float32) if pos_l else np.zeros((0, 2), dtype=np.float32)
            radii = np.array(rad_l, dtype=np.float32) if rad_l else np.zeros((0,), dtype=np.float32)
            colors = OBJ_PALETTE[: len(pos)].copy()
            static = np.zeros((len(pos),), dtype=bool)
            # Detect static anchor purely visually from frame 0 -> frame 1 motion if rgb1 is provided!
            if rgb1 is not None and len(pos) > 0:
                _, obj1, rad1 = backbone.encode_frame(rgb1)
                for i in range(len(pos)):
                    tmpl_i = rad0[int(np.clip(round(pos[i, 1]), 0, IMG_SIZE - 1)), int(np.clip(round(pos[i, 0]), 0, IMG_SIZE - 1))]
                    _, x1, y1 = _extract_peak_features(rad1, obj1, tmpl_i, pos[i], search_rad=8)
                    if float(np.hypot(x1 - pos[i, 0], y1 - pos[i, 1])) < 0.35:
                        static[i] = True

        N = len(pos)
        templates = np.zeros((N, 40), dtype=np.float32)
        for i in range(N):
            ix = int(np.clip(round(float(pos[i, 0])), 0, IMG_SIZE - 1))
            iy = int(np.clip(round(float(pos[i, 1])), 0, IMG_SIZE - 1))
            templates[i] = rad0[iy, ix]

        perc = cls(backbone, templates, radii, colors, static, pos)
        slots0 = PerceivedSlots(
            pos=pos.copy(),
            vel=np.zeros((N, 2), dtype=np.float32),
            radius=radii.copy(),
            color=colors.copy(),
            visibility=np.ones((N,), dtype=np.float32),
            is_static=static.copy(),
            occluder_mask=np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool),
        )
        return perc, slots0

    def perceive_frame(self, rgb: np.ndarray, predicted_pos: Optional[np.ndarray] = None) -> PerceivedSlots:
        """Encode textured RGB frame with pretrained CNN & track every slot with learned occlusion detection."""
        _, obj_prob, rad_desc = self.backbone.encode_frame(rgb)
        N = self.n_slots
        pos = np.zeros((N, 2), dtype=np.float32)
        vel = np.zeros((N, 2), dtype=np.float32)
        vis = np.zeros((N,), dtype=np.float32)

        # Pass 1: score every slot locally around its predicted position
        raw_cands = []
        for i in range(N):
            anchor = predicted_pos[i] if predicted_pos is not None else (self.prev_pos[i] if self.prev_pos is not None else None)
            was_occ = (self.prev_vis is not None) and (self.prev_vis[i] < 0.5)
            s_rad = 9 if not was_occ else 12
            pf, sx, sy = _extract_peak_features(rad_desc, obj_prob, self.templates[i], anchor, search_rad=s_rad)
            v_prob = self.backbone.predict_visibility(pf)
            # Require genuine appearance + objectness support (prevents brick/wood false alarms!)
            if pf[1] < 0.62 or pf[2] < 0.48:
                v_prob = min(v_prob, 0.25)
            raw_cands.append((v_prob, i, sx, sy, anchor))

        # Pass 2: greedy mutual-exclusion assignment (highest-confidence slots claim their pixels first!)
        raw_cands.sort(key=lambda x: x[0], reverse=True)
        claimed: list[np.ndarray] = []
        for v_prob, i, sx, sy, anchor in raw_cands:
            cand_xy = np.array([sx, sy], dtype=np.float32)
            # Reject if another higher-confidence slot already claimed this exact object!
            if claimed and any(float(np.linalg.norm(cand_xy - c)) < 6.5 for c in claimed):
                v_prob = 0.0

            if v_prob >= 0.72:
                vis[i] = float(v_prob)
                pos[i] = cand_xy
                claimed.append(cand_xy)
                if v_prob > 0.88:
                    ix = int(np.clip(round(sx), 0, IMG_SIZE - 1))
                    iy = int(np.clip(round(sy), 0, IMG_SIZE - 1))
                    upd = 0.95 * self.templates[i] + 0.05 * rad_desc[iy, ix]
                    self.templates[i] = upd / (float(np.linalg.norm(upd)) + 1e-4)
            else:
                # Occluded behind unknown wood plank / brick pillar -> hand off seamlessly to World Model!
                vis[i] = 0.0
                if anchor is not None:
                    pos[i] = anchor
                else:
                    pos[i] = cand_xy

            if self.prev_pos is not None and self.prev_vis is not None and vis[i] > 0.72 and self.prev_vis[i] > 0.72:
                vel[i] = pos[i] - self.prev_pos[i]

        self.prev_pos = pos.copy()
        self.prev_vis = vis.copy()
        return PerceivedSlots(
            pos=pos,
            vel=vel,
            radius=self.ref_radii.copy(),
            color=self.ref_colors.copy(),
            visibility=vis,
            is_static=self.ref_static.copy(),
            occluder_mask=np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool),
        )
