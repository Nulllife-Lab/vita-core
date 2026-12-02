"""VITA v4 Phase 2 — Broca Core: Biological Speech Motor Core + Fact-Atom Copy Gate.

100% Post-Transformer O(L) causal speech/text decoder conditioned on:
  - Verified Fact Atom tokens (`fact_ids`) from VITA's 1M-node contractive graph
  - Homeostatic Affect vector `(urgency, certainty, valence, reader_urgency)` (4-D)
  - Communicative Intent one-hot (6-D)
  - Continuous `StyleProsodyDNA` vector (6-D) -> injected via per-layer FiLM modulation!

Secret Weapon — Learned Fact-Atom Pointer/Copy Gate:
  P(y_t) = (1 - g_t) * P_vocab(y_t) + g_t * sum_{i : fact_ids[i] == y_t} alpha_{t, i}
  Broca never wastes parameters memorizing 1,000,000 Wikipedia names or exact numbers;
  it copies verified entities/numbers straight from Fact Atoms while composing fresh,
  fluent, affect- and prosody-calibrated English around them.

Presets:
  - tier1 (~14M params): trains in ~6-12 min on 1x A100
  - tier2 (~58M params): trains in ~2.5-3.5 hrs on 1x A100
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BROCA_INTENTS = (
    "INFORM_SYNTHESIZE",
    "CORRECT_FALSE_BELIEF",
    "COMPARE_CONCEPTS",
    "WARN_AND_PROTECT",
    "CONFIRM_COMPUTED",
    "CURIOUS_ABSTAIN",
)


@dataclass
class BrocaConfig:
    vocab_size: int = 16384
    d_model: int = 384
    n_dec_layers: int = 4
    n_enc_layers: int = 2
    cond_dim: int = 16  # 4 affect + 6 intent + 6 prosody
    dropout: float = 0.10
    rho_max: float = 0.95
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    prompt_format: str = "topic_fact"  # "topic_fact" (v1) or "dialogue_v2" (Prev + User + Facts)

    @classmethod
    def tier1(cls) -> "BrocaConfig":
        return cls(vocab_size=16384, d_model=384, n_dec_layers=4, n_enc_layers=2, dropout=0.10, prompt_format="dialogue_v2")

    @classmethod
    def tier2(cls) -> "BrocaConfig":
        return cls(vocab_size=16384, d_model=768, n_dec_layers=6, n_enc_layers=2, dropout=0.10, prompt_format="dialogue_v2")


class FiLMContractiveDecoderBlock(nn.Module):
    """Causal Contractive GRU + Affect/Prosody FiLM Modulation + SwiGLU FFN."""

    def __init__(self, d_model: int, cond_dim: int, dropout: float = 0.10, rho_max: float = 0.95):
        super().__init__()
        self.rho_max = float(rho_max)
        self.ln1 = nn.LayerNorm(d_model)
        self.film = nn.Linear(cond_dim, d_model * 2)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.gate_logit = nn.Parameter(torch.zeros(d_model))
        self.drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        ff_h = int(d_model * 2.5)
        self.w_gate = nn.Linear(d_model, ff_h, bias=False)
        self.w_up = nn.Linear(d_model, ff_h, bias=False)
        self.w_down = nn.Linear(ff_h, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # FiLM modulation driven continuously by (Affect, Intent, StyleProsody)
        gb = self.film(cond_vec).unsqueeze(1)  # [B, 1, 2*D]
        gamma, beta = gb.chunk(2, dim=-1)
        u = self.ln1(x) * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        h, h_next = self.gru(u, hx)
        gain = torch.sigmoid(self.gate_logit) * self.rho_max
        x = x + self.drop(h * gain)

        v = self.ln2(x)
        ff = self.w_down(F.silu(self.w_gate(v)) * self.w_up(v))
        x = x + self.drop(ff * self.rho_max)
        return x, h_next


class VitaBrocaMotorCore(nn.Module):
    """Biological Speech/Text Motor Core with Learned Fact-Atom Pointer/Copy Gate."""

    def __init__(self, cfg: BrocaConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.emb_drop = nn.Dropout(cfg.dropout)

        # Lightweight bidirectional Fact-Atom encoder
        self.fact_enc = nn.GRU(
            input_size=cfg.d_model,
            hidden_size=cfg.d_model // 2,
            num_layers=cfg.n_enc_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.n_enc_layers > 1 else 0.0,
        )
        self.fact_ln = nn.LayerNorm(cfg.d_model)

        # Condition projector: [Affect(4), Intent(6), Prosody(6)] -> cond_dim
        self.cond_net = nn.Sequential(
            nn.Linear(cfg.cond_dim, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, cfg.cond_dim),
        )

        # Causal FiLM-modulated contractive decoder blocks
        self.dec_blocks = nn.ModuleList(
            [FiLMContractiveDecoderBlock(cfg.d_model, cfg.cond_dim, cfg.dropout, cfg.rho_max) for _ in range(cfg.n_dec_layers)]
        )
        self.dec_ln = nn.LayerNorm(cfg.d_model)

        # Cross-attention over Fact Atoms + Pointer/Copy Gate
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.vocab_fusion = nn.Linear(cfg.d_model * 2, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying between token embedding and LM head (cuts params & sharpens generalization!)
        self.lm_head.weight = self.tok_emb.weight

        self.copy_gate = nn.Linear(cfg.d_model * 3, 1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_facts(self, fact_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fact_mask = (fact_ids != self.cfg.pad_id).long()
        emb = self.emb_drop(self.tok_emb(fact_ids))
        h_fact, _ = self.fact_enc(emb)
        return self.fact_ln(h_fact), fact_mask

    def forward(
        self,
        fact_ids: torch.Tensor,
        cond_vec: torch.Tensor,
        dec_in_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Compute log-probabilities [B, T, V] with Fact-Atom Copy Gate, plus optional NLL loss."""
        h_fact, fact_mask = self.encode_facts(fact_ids)  # [B, S, D], [B, S]
        c_mod = self.cond_net(cond_vec)                  # [B, cond_dim]

        dec_emb = self.emb_drop(self.tok_emb(dec_in_ids))  # [B, T, D]
        x = dec_emb
        for blk in self.dec_blocks:
            x, _ = blk(x, c_mod)
        h_dec = self.dec_ln(x)  # [B, T, D]

        # Cross-attention over Fact Atoms: [B, T, S]
        q = self.q_proj(h_dec)
        k = self.k_proj(h_fact)
        v = self.v_proj(h_fact)
        att_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.cfg.d_model)
        att_logits = att_logits.masked_fill(fact_mask.unsqueeze(1) == 0, -1e4)
        alpha = torch.softmax(att_logits, dim=-1)  # [B, T, S]
        ctx = torch.bmm(alpha, v)                  # [B, T, D]

        # Vocab distribution
        fused = F.silu(self.vocab_fusion(torch.cat([h_dec, ctx], dim=-1)))
        vocab_probs = torch.softmax(self.lm_head(fused).float(), dim=-1)  # [B, T, V] in FP32 for numerical stability

        # Learned Pointer/Copy Gate g_t in (0, 1)
        g = torch.sigmoid(self.copy_gate(torch.cat([h_dec, ctx, dec_emb], dim=-1)).float())  # [B, T, 1]

        # Scatter-add copy attention weights into exact vocabulary positions of fact_ids
        B, T, V = vocab_probs.shape
        final_probs = (1.0 - g) * vocab_probs
        copy_src = (g * alpha.float())  # [B, T, S]
        fact_idx = fact_ids.unsqueeze(1).expand(B, T, -1)  # [B, T, S]
        final_probs = final_probs.scatter_add(2, fact_idx, copy_src)
        log_probs = torch.log(final_probs.clamp_min(1e-9))

        loss = None
        if targets is not None:
            loss = F.nll_loss(
                log_probs.reshape(-1, V),
                targets.reshape(-1),
                ignore_index=self.cfg.pad_id,
            )
        return log_probs, loss, g.mean()

    @torch.no_grad()
    def generate(
        self,
        fact_ids: torch.Tensor,
        cond_vec: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.65,
        top_p: float = 0.90,
        repetition_penalty: float = 1.10,
    ) -> torch.Tensor:
        """Fast O(L) incremental autoregressive decoding with persistent GRU state + Fact Copy Gate."""
        self.eval()
        device = fact_ids.device
        B = fact_ids.size(0)
        h_fact, fact_mask = self.encode_facts(fact_ids)
        k = self.k_proj(h_fact)
        v = self.v_proj(h_fact)
        c_mod = self.cond_net(cond_vec)

        cur_tok = torch.full((B, 1), self.cfg.bos_id, dtype=torch.long, device=device)
        states = [None for _ in self.dec_blocks]
        generated = [cur_tok]

        for _ in range(max_new_tokens):
            emb = self.tok_emb(cur_tok)
            x = emb
            new_states = []
            for blk, st in zip(self.dec_blocks, states):
                x, st_next = blk(x, c_mod, st)
                new_states.append(st_next)
            states = new_states
            h_dec = self.dec_ln(x)  # [B, 1, D]

            q = self.q_proj(h_dec)
            att_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.cfg.d_model)
            att_logits = att_logits.masked_fill(fact_mask.unsqueeze(1) == 0, -1e4)
            alpha = torch.softmax(att_logits, dim=-1)
            ctx = torch.bmm(alpha, v)

            fused = F.silu(self.vocab_fusion(torch.cat([h_dec, ctx], dim=-1)))
            raw_logits = self.lm_head(fused).float()
            if repetition_penalty > 1.0 and len(generated) > 3:
                recent = set(int(t[0, 0].item()) for t in generated[-16:])
                for tid in recent:
                    if tid > 4:
                        val = raw_logits[:, :, tid]
                        raw_logits[:, :, tid] = torch.where(val > 0, val / repetition_penalty, val * repetition_penalty)
            logits = raw_logits / max(temperature, 1e-3)
            vocab_probs = torch.softmax(logits, dim=-1)
            g = torch.sigmoid(self.copy_gate(torch.cat([h_dec, ctx, emb], dim=-1)).float())
            probs = (1.0 - g) * vocab_probs
            probs = probs.scatter_add(2, fact_ids.unsqueeze(1), g * alpha.float()).squeeze(1)

            if temperature <= 1e-2:
                next_tok = probs.argmax(dim=-1, keepdim=True)
            else:
                sorted_p, sorted_i = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask = (cum_p - sorted_p) > top_p
                sorted_p = sorted_p.masked_fill(mask, 0.0)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                sampled = torch.multinomial(sorted_p, num_samples=1)
                next_tok = sorted_i.gather(-1, sampled)

            # Clean EOS stop on 4-gram loop across both greedy & top-p sampling
            if len(generated) >= 8:
                hist = [int(t[0, 0].item()) for t in generated]
                cand_id = int(next_tok[0, 0].item())
                quad = tuple(hist[-3:] + [cand_id])
                for pos in range(len(hist) - 4):
                    if tuple(hist[pos : pos + 4]) == quad:
                        next_tok = torch.full((B, 1), self.cfg.eos_id, dtype=torch.long, device=device)
                        break

            generated.append(next_tok)
            cur_tok = next_tok
            if (next_tok == self.cfg.eos_id).all():
                break

        return torch.cat(generated, dim=1)

    def save_checkpoint(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "broca_config.json").write_text(json.dumps(asdict(self.cfg), indent=2), encoding="utf-8")
        try:
            from safetensors.torch import save_file
            # Untie clone for safetensors compatibility
            sd = {k: v.detach().cpu().contiguous().clone() for k, v in self.state_dict().items()}
            save_file(sd, str(out_dir / "broca.safetensors"))
        except ImportError:
            torch.save(self.state_dict(), str(out_dir / "broca.pt"))

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, map_location: str = "cpu") -> "VitaBrocaMotorCore":
        ckpt_dir = Path(ckpt_dir)
        raw_cfg = json.loads((ckpt_dir / "broca_config.json").read_text(encoding="utf-8"))
        # Preserve backwards compatibility with Tier-1 checkpoints saved before `prompt_format` existed
        if "prompt_format" not in raw_cfg:
            raw_cfg["prompt_format"] = "topic_fact"
        valid_fields = set(cls.__dataclass_fields__) if hasattr(cls, "__dataclass_fields__") else set(BrocaConfig.__dataclass_fields__)
        cfg = BrocaConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        model = cls(cfg)
        st_path = ckpt_dir / "broca.safetensors"
        pt_path = ckpt_dir / "broca.pt"
        if st_path.exists():
            from safetensors.torch import load_file
            sd = load_file(str(st_path), device=map_location)
        else:
            sd = torch.load(str(pt_path), map_location=map_location, weights_only=True)
        model.load_state_dict(sd, strict=False)
        model.lm_head.weight = model.tok_emb.weight
        model.eval()
        return model
