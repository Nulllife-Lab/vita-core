"""Stage 5B: Zero-Shot Open-World Foundation Vision Front-End (Meta DINOv2-Small + ImageNet ResNet18 FPN).

ZERO perception training on our objects, backgrounds, or occluders!
Loads cached off-the-shelf foundation models offline from `data/torch_cache/`:
  1. Meta `DINOv2-Small` (`dinov2_vits14`, 22.1M params): 16x16x384 open-world semantic patch tokens
     upsampled bilinearly to 56x56 — provides rock-solid zero-shot correspondence for arbitrary
     non-circular organic creatures (`lizard`, `butterfly`, `ladybug`, `fish`, `smiley`, `pretzel`)
     across rotation, lighting shifts, shadows, and cluttered distractor backgrounds!
  2. ImageNet-1K `ResNet18` FPN (`layer1` 56x56x64 + `layer2` 28x28x128 -> 56x56x192): provides
     4x sharper spatial boundaries for continuous sub-pixel localization in 64x64 world coordinates!
  3. Zero-Shot Occlusion Detection: detects ANY unknown textured occluder (`wood_plank`,
     `brick_pillar`, etc.) directly from dense DINOv2+ResNet18 cosine similarity + Peak-to-Sidelobe
     Ratio (PSR) + greedy mutual exclusion across slots — ZERO occluder training!

Plugs DROP-IN into our UNMODIFIED, FROZEN Stage 4B/5 Multi-DNA Continual World Model & MPC!
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from src.world_model.continuous_perception import PerceivedSlots
from src.world_model.continuous_world import BodyState, IMG_SIZE, WORLD_SIZE
from src.world_model.open_world_video import OPEN_IMG_SIZE


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
FEAT_GRID = 56  # 56x56 spatial feature grid (4px stride in 224x224 = 1.14 world units!)


class OpenWorldFoundationEncoder:
    """Offline off-the-shelf Meta DINOv2-Small + ImageNet ResNet18 Multi-Scale Feature Extractor."""

    def __init__(self, cache_dir: Path = Path("data/torch_cache")):
        os.environ["TORCH_HOME"] = str(cache_dir)
        torch.hub.set_dir(str(cache_dir))

        # 1. Load Meta DINOv2-Small strictly offline from local cache
        repo_dir = cache_dir / "facebookresearch_dinov2_main"
        ckpt_path = cache_dir / "checkpoints" / "dinov2_vits14_pretrain.pth"
        self.dino = torch.hub.load(str(repo_dir), "dinov2_vits14", source="local", pretrained=False).eval()
        self.dino.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

        # 2. Load ImageNet-1K ResNet18 (layer1 + layer2 FPN stem) strictly offline from local cache
        res = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
        self.res_stem = torch.nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool, res.layer1)
        self.res_l2 = res.layer2
        self.dino_params = sum(p.numel() for p in self.dino.parameters())
        self.res_params = sum(p.numel() for p in self.res_stem.parameters()) + sum(p.numel() for p in self.res_l2.parameters())

    def encode_frames_batch(self, rgb_frames: list[np.ndarray], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """Batch-encode a list of 224x224x3 float32 RGB frames on CPU.

        Returns:
          - dino_maps : (T, 56, 56, 384) float32 L2-normalized DINOv2 semantic feature maps
          - res_maps  : (T, 56, 56, 192) float32 L2-normalized ResNet18 FPN spatial feature maps
        """
        T = len(rgb_frames)
        dino_out = np.empty((T, FEAT_GRID, FEAT_GRID, 384), dtype=np.float32)
        res_out = np.empty((T, FEAT_GRID, FEAT_GRID, 192), dtype=np.float32)

        with torch.no_grad():
            for start in range(0, T, batch_size):
                chunk = rgb_frames[start : start + batch_size]
                # Ensure 224x224 float tensor in NCHW ImageNet-normalized format
                x = torch.from_numpy(np.stack(chunk, axis=0)).permute(0, 3, 1, 2).float()
                if x.shape[-1] != OPEN_IMG_SIZE or x.shape[-2] != OPEN_IMG_SIZE:
                    x = F.interpolate(x, size=(OPEN_IMG_SIZE, OPEN_IMG_SIZE), mode="bilinear", align_corners=False)
                x = (x - _IMAGENET_MEAN) / _IMAGENET_STD

                # DINOv2-Small dense 16x16x384 patch tokens -> bilinear 56x56x384 L2-normalized
                d_tok = self.dino.forward_features(x)["x_norm_patchtokens"]  # (B, 256, 384)
                B = d_tok.shape[0]
                d_grid = d_tok.transpose(1, 2).reshape(B, 384, 16, 16)
                d_up = F.interpolate(d_grid, size=(FEAT_GRID, FEAT_GRID), mode="bilinear", align_corners=False)
                d_up = F.normalize(d_up, dim=1)
                dino_out[start : start + B] = d_up.permute(0, 2, 3, 1).cpu().numpy()

                # ResNet18 multi-scale FPN (layer1 56x56x64 + upsampled layer2 28x28x128) -> L2-normalized
                f1 = self.res_stem(x)  # (B, 64, 56, 56)
                f2 = self.res_l2(f1)  # (B, 128, 28, 28)
                f2_up = F.interpolate(f2, size=(FEAT_GRID, FEAT_GRID), mode="bilinear", align_corners=False)
                r_cat = torch.cat([F.normalize(f1, dim=1) * 0.85, F.normalize(f2_up, dim=1) * 1.15], dim=1)
                r_cat = F.normalize(r_cat, dim=1)
                res_out[start : start + B] = r_cat.permute(0, 2, 3, 1).cpu().numpy()

        return dino_out, res_out


class OpenWorldFoundationPerceptor:
    """Drop-in Stage 5B Zero-Shot Open-World Perception Front-End (`DINOv2-Small + ResNet18 FPN`).

    Matches arbitrary never-seen organic creatures & open-world objects purely via dense frozen
    foundation-model feature correlation and detects ANY unknown occluder zero-shot!
    """

    def __init__(
        self,
        dino_maps: np.ndarray,
        res_maps: np.ndarray,
        dino_tmpls: np.ndarray,
        res_tmpls: np.ndarray,
        ref_radii: np.ndarray,
        ref_colors: np.ndarray,
        ref_static: np.ndarray,
        init_pos: np.ndarray,
    ):
        self.dino_maps = dino_maps  # (T, 56, 56, 384) pre-encoded video feature stream
        self.res_maps = res_maps  # (T, 56, 56, 192)
        self.dino_tmpls = dino_tmpls.astype(np.float32).copy()  # (N, 384)
        self.res_tmpls = res_tmpls.astype(np.float32).copy()  # (N, 192)
        self.ref_radii = ref_radii.astype(np.float32).copy()
        self.ref_colors = ref_colors.astype(np.float32).copy()
        self.ref_static = ref_static.astype(bool).copy()
        self.n_slots = len(dino_tmpls)
        self.frame_cursor = 0
        self.prev_pos: Optional[np.ndarray] = init_pos.astype(np.float32).copy()
        self.prev_vis: Optional[np.ndarray] = np.ones((self.n_slots,), dtype=np.float32)

    @classmethod
    def from_video(
        cls,
        rgb_frames: list[np.ndarray],
        encoder: OpenWorldFoundationEncoder,
        seed_slots: BodyState,
    ) -> tuple["OpenWorldFoundationPerceptor", PerceivedSlots]:
        """Batch-encode video with frozen DINOv2+ResNet18 and extract frame-0 zero-shot prototypes."""
        dino_maps, res_maps = encoder.encode_frames_batch(rgb_frames)
        N = len(seed_slots.pos)
        dino_tmpls = np.zeros((N, 384), dtype=np.float32)
        res_tmpls = np.zeros((N, 192), dtype=np.float32)
        w2g = (FEAT_GRID - 1) / (WORLD_SIZE - 1.0)

        for i in range(N):
            gx = int(np.clip(round(float(seed_slots.pos[i, 0]) * w2g), 1, FEAT_GRID - 2))
            gy = int(np.clip(round(float(seed_slots.pos[i, 1]) * w2g), 1, FEAT_GRID - 2))
            # 3x3 patch average prototype around object center (rotation-tolerant!)
            dt = dino_maps[0, gy - 1 : gy + 2, gx - 1 : gx + 2].mean(axis=(0, 1))
            rt = res_maps[0, gy - 1 : gy + 2, gx - 1 : gx + 2].mean(axis=(0, 1))
            dino_tmpls[i] = dt / (float(np.linalg.norm(dt)) + 1e-5)
            res_tmpls[i] = rt / (float(np.linalg.norm(rt)) + 1e-5)

        perc = cls(
            dino_maps, res_maps, dino_tmpls, res_tmpls,
            seed_slots.radius, seed_slots.color, seed_slots.is_static, seed_slots.pos,
        )
        slots0 = PerceivedSlots(
            pos=seed_slots.pos.copy(),
            vel=np.zeros((N, 2), dtype=np.float32),
            radius=seed_slots.radius.copy(),
            color=seed_slots.color.copy(),
            visibility=np.ones((N,), dtype=np.float32),
            is_static=seed_slots.is_static.copy(),
            occluder_mask=np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool),
        )
        return perc, slots0

    def perceive_frame(self, rgb: np.ndarray, predicted_pos: Optional[np.ndarray] = None) -> PerceivedSlots:
        """Zero-shot dense DINOv2+ResNet18 matching + sub-pixel peak + zero-shot occlusion detection."""
        self.frame_cursor = min(self.frame_cursor + 1, len(self.dino_maps) - 1)
        d_map = self.dino_maps[self.frame_cursor]  # (56, 56, 384)
        r_map = self.res_maps[self.frame_cursor]  # (56, 56, 192)

        N = self.n_slots
        pos = np.zeros((N, 2), dtype=np.float32)
        vel = np.zeros((N, 2), dtype=np.float32)
        vis = np.zeros((N,), dtype=np.float32)

        w2g = (FEAT_GRID - 1) / (WORLD_SIZE - 1.0)
        g2w = (WORLD_SIZE - 1.0) / (FEAT_GRID - 1)

        raw_cands = []
        for i in range(N):
            anchor = predicted_pos[i] if predicted_pos is not None else (self.prev_pos[i] if self.prev_pos is not None else None)
            was_occ = (self.prev_vis is not None) and (self.prev_vis[i] < 0.5)
            s_rad = 9 if not was_occ else 18  # wider re-acquisition window when emerging from unknown occluder!

            if anchor is not None:
                ax = int(round(float(anchor[0]) * w2g))
                ay = int(round(float(anchor[1]) * w2g))
                x0, x1 = max(1, ax - s_rad), min(FEAT_GRID - 1, ax + s_rad + 1)
                y0, y1 = max(1, ay - s_rad), min(FEAT_GRID - 1, ay + s_rad + 1)
                if x1 <= x0 + 2 or y1 <= y0 + 2:
                    x0, x1, y0, y1 = 1, FEAT_GRID - 1, 1, FEAT_GRID - 1
            else:
                x0, x1, y0, y1 = 1, FEAT_GRID - 1, 1, FEAT_GRID - 1

            sub_d = d_map[y0:y1, x0:x1]
            sub_r = r_map[y0:y1, x0:x1]
            sim_d = np.tensordot(sub_d, self.dino_tmpls[i], axes=([2], [0]))
            sim_r = np.tensordot(sub_r, self.res_tmpls[i], axes=([2], [0]))
            score = 0.56 * sim_d + 0.44 * sim_r

            flat_idx = int(np.argmax(score))
            ly, lx = divmod(flat_idx, score.shape[1])
            peak_sc = float(score[ly, lx])
            peak_d = float(sim_d[ly, lx])
            peak_r = float(sim_r[ly, lx])

            # Zero-shot Peak-to-Sidelobe Ratio (PSR) outside 3-cell radius
            yy, xx = np.mgrid[0 : score.shape[0], 0 : score.shape[1]]
            side = ((xx - lx) ** 2 + (yy - ly) ** 2) > 9
            if side.sum() >= 6:
                psr = (peak_sc - float(score[side].mean())) / (float(score[side].std()) + 0.04)
            else:
                psr = 0.0

            # Sub-pixel quadratic / weighted peak refinement over 5x5 neighborhood
            ry0, ry1 = max(0, ly - 2), min(score.shape[0], ly + 3)
            rx0, rx1 = max(0, lx - 2), min(score.shape[1], lx + 3)
            patch = score[ry0:ry1, rx0:rx1]
            w_p = np.maximum(patch - (peak_sc - 0.10), 0.0) ** 2
            if float(w_p.sum()) > 1e-6:
                py, px = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
                gx_sub = float(np.sum(px * w_p) / np.sum(w_p)) + x0
                gy_sub = float(np.sum(py * w_p) / np.sum(w_p)) + y0
            else:
                gx_sub, gy_sub = float(lx + x0), float(ly + y0)

            wx = float(np.clip(gx_sub * g2w, 0.0, WORLD_SIZE - 1.0))
            wy = float(np.clip(gy_sub * g2w, 0.0, WORLD_SIZE - 1.0))

            # Zero-shot calibrated visibility confidence directly from DINOv2+ResNet18 correlation & PSR!
            # (No hardcoded occluder color & zero training on occluders!)
            is_vis = (peak_d >= 0.44) and (peak_sc >= 0.50) and (psr >= 1.75)
            v_conf = float(np.clip((peak_sc - 0.35) / 0.45, 0.0, 1.0)) if is_vis else 0.0
            raw_cands.append((v_conf, i, wx, wy, gx_sub, gy_sub, anchor))

        # Greedy mutual exclusion: highest-confidence slots claim their spatial locations first
        raw_cands.sort(key=lambda x: x[0], reverse=True)
        claimed: list[np.ndarray] = []
        for v_conf, i, wx, wy, gx_sub, gy_sub, anchor in raw_cands:
            cand_xy = np.array([wx, wy], dtype=np.float32)
            if claimed and any(float(np.linalg.norm(cand_xy - c)) < 6.0 for c in claimed):
                v_conf = 0.0

            if v_conf >= 0.55:
                vis[i] = max(0.80, v_conf)
                pos[i] = cand_xy
                claimed.append(cand_xy)
                # Gentle EMA template update when very high confidence (adapts smoothly to organic rotation!)
                if v_conf > 0.78:
                    ix = int(np.clip(round(gx_sub), 1, FEAT_GRID - 2))
                    iy = int(np.clip(round(gy_sub), 1, FEAT_GRID - 2))
                    dt_new = d_map[iy - 1 : iy + 2, ix - 1 : ix + 2].mean(axis=(0, 1))
                    rt_new = r_map[iy - 1 : iy + 2, ix - 1 : ix + 2].mean(axis=(0, 1))
                    dt_u = 0.92 * self.dino_tmpls[i] + 0.08 * dt_new
                    rt_u = 0.92 * self.res_tmpls[i] + 0.08 * rt_new
                    self.dino_tmpls[i] = dt_u / (float(np.linalg.norm(dt_u)) + 1e-5)
                    self.res_tmpls[i] = rt_u / (float(np.linalg.norm(rt_u)) + 1e-5)
            else:
                vis[i] = 0.0
                pos[i] = anchor if anchor is not None else cand_xy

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
