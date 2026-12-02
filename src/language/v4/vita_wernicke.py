"""VITA v4 Phase 1 — Wernicke Core: Learned Post-Transformer Language Comprehension & Polarity.

100% Post-Transformer O(L) linear-time architecture (no quadratic self-attention):
  - Compact subword BPE vocabulary (16,384 tokens -> handles morphology: think/thinking/thought)
  - Multi-layer Bidirectional Contractive Gated Recurrent Backbone (BiGRU + Contractive Gate rho < 1 + SwiGLU FFN)
  - 3 Joint Learned Biological Heads:
      1. 256-D L2-normalized Semantic Meaning Vector (InfoNCE contrastive concept grounding)
      2. Cross-Token Polarity / Entailment Head -> [SUPPORTS, CONTRADICTS, NEUTRAL]
         (explicitly captures local negation like "without thinking" != "does the thinking")
      3. Neural Q·K Sentence Spotlight Scorer

Presets:
  - tier1 (~6.4M params): trains in ~2-4 min on 1x A100 (or ~30 min on 28-core CPU)
  - tier2 (~24.5M params): trains in ~20-35 min on 1x A100
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

POLARITY_LABELS = ("SUPPORTS", "CONTRADICTS", "NEUTRAL")


@dataclass
class WernickeConfig:
    vocab_size: int = 16384
    d_model: int = 256
    n_layers: int = 3
    embed_dim: int = 256
    dropout: float = 0.10
    rho_max: float = 0.95
    pad_id: int = 0
    max_seq_len: int = 256

    @classmethod
    def tier1(cls) -> "WernickeConfig":
        return cls(vocab_size=16384, d_model=256, n_layers=3, embed_dim=256, dropout=0.10)

    @classmethod
    def tier2(cls) -> "WernickeConfig":
        return cls(vocab_size=16384, d_model=512, n_layers=4, embed_dim=256, dropout=0.10)


class ContractiveBiGRUBlock(nn.Module):
    """Pre-LN Bidirectional GRU + Contractive Residual Scaling (rho < 1) + SwiGLU FFN."""

    def __init__(self, d_model: int, dropout: float = 0.10, rho_max: float = 0.95):
        super().__init__()
        self.rho_max = float(rho_max)
        self.ln1 = nn.LayerNorm(d_model)
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(d_model, d_model)
        self.gate_logit = nn.Parameter(torch.zeros(d_model))
        self.drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        ff_hidden = int(d_model * 2.5)
        self.w_gate = nn.Linear(d_model, ff_hidden, bias=False)
        self.w_up = nn.Linear(d_model, ff_hidden, bias=False)
        self.w_down = nn.Linear(ff_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.bigru(self.ln1(x))
        h = self.proj(h)
        # Strictly contractive residual gain in (0, rho_max < 1.0)
        gain = torch.sigmoid(self.gate_logit) * self.rho_max
        x = x + self.drop(h * gain)
        u = self.ln2(x)
        ff = self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))
        x = x + self.drop(ff * self.rho_max)
        return x


class VitaWernickeEncoder(nn.Module):
    """Post-Transformer Learned Comprehension, Polarity & Sentence-Spotlight Core."""

    def __init__(self, cfg: WernickeConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.emb_ln = nn.LayerNorm(cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [ContractiveBiGRUBlock(cfg.d_model, cfg.dropout, cfg.rho_max) for _ in range(cfg.n_layers)]
        )
        self.final_ln = nn.LayerNorm(cfg.d_model)

        # Learned attentive pooling -> 256-D L2-normalized semantic vector
        self.pool_score = nn.Linear(cfg.d_model, 1)
        self.vec_proj = nn.Linear(cfg.d_model, cfg.embed_dim, bias=False)

        # Cross-token polarity attention + 3-way [SUPPORTS, CONTRADICTS, NEUTRAL] classifier
        # Explicitly attends query tokens to local negated spans in passage ("without thinking")
        self.cross_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.cross_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.polarity_head = nn.Sequential(
            nn.Linear(cfg.d_model * 4, cfg.d_model),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 3),
        )

        # Learnable InfoNCE temperature (initialized at 1 / 0.07 -> log(14.3))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (token_states [B, L, D], pooled_state [B, D], unit_vec [B, E])."""
        if attention_mask is None:
            attention_mask = (input_ids != self.cfg.pad_id).long()
        x = self.emb_drop(self.emb_ln(self.tok_emb(input_ids)))
        for blk in self.blocks:
            x = blk(x)
        h = self.final_ln(x)

        # Masked attentive pooling
        scores = self.pool_score(h).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, L, 1]
        pooled = torch.sum(h * w, dim=1)  # [B, D]
        unit_vec = F.normalize(self.vec_proj(pooled), p=2, dim=-1)
        return h, pooled, unit_vec

    def encode_vec(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        _, _, vec = self.encode_tokens(input_ids, attention_mask)
        return vec

    def classify_polarity(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        p_ids: torch.Tensor,
        p_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict 3-way polarity logits [SUPPORTS, CONTRADICTS, NEUTRAL] with cross-token negation focus."""
        hq, pq, _ = self.encode_tokens(q_ids, q_mask)  # [B, Lq, D], [B, D]
        hp, pp, _ = self.encode_tokens(p_ids, p_mask)  # [B, Lp, D], [B, D]

        # Cross-token attention from pooled query into passage tokens -> zooms straight onto negated spans!
        q_proj = self.cross_q(pq).unsqueeze(1)  # [B, 1, D]
        k_proj = self.cross_k(hp)               # [B, Lp, D]
        att_logits = torch.bmm(q_proj, k_proj.transpose(1, 2)).squeeze(1) / math.sqrt(self.cfg.d_model)
        att_logits = att_logits.masked_fill(p_mask == 0, -1e4)
        att_w = torch.softmax(att_logits, dim=-1).unsqueeze(-1)  # [B, Lp, 1]
        attended_p = torch.sum(hp * att_w, dim=1)  # [B, D]

        # Fuse global passage representation with focal attended passage span
        p_fused = 0.5 * pp + 0.5 * attended_p
        feats = torch.cat([pq, p_fused, torch.abs(pq - p_fused), pq * p_fused], dim=-1)
        return self.polarity_head(feats)

    def contrastive_loss(self, q_vec: torch.Tensor, p_vec: torch.Tensor) -> torch.Tensor:
        """Symmetric in-batch InfoNCE loss for semantic alignment."""
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        logits = scale * (q_vec @ p_vec.T)
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    def save_checkpoint(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "wernicke_config.json").write_text(json.dumps(asdict(self.cfg), indent=2), encoding="utf-8")
        try:
            from safetensors.torch import save_file
            save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(out_dir / "wernicke.safetensors"))
        except ImportError:
            torch.save(self.state_dict(), str(out_dir / "wernicke.pt"))

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, map_location: str = "cpu") -> "VitaWernickeEncoder":
        ckpt_dir = Path(ckpt_dir)
        cfg = WernickeConfig(**json.loads((ckpt_dir / "wernicke_config.json").read_text(encoding="utf-8")))
        model = cls(cfg)
        st_path = ckpt_dir / "wernicke.safetensors"
        pt_path = ckpt_dir / "wernicke.pt"
        if st_path.exists():
            from safetensors.torch import load_file
            sd = load_file(str(st_path), device=map_location)
        else:
            sd = torch.load(str(pt_path), map_location=map_location, weights_only=True)
        model.load_state_dict(sd)
        model.eval()
        return model
