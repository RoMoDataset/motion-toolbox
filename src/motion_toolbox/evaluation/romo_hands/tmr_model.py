"""Standalone inference-only TMR dual encoder for RoMo Hands evaluation.

Pure PyTorch implementation with zero Lightning or training-code dependencies.
Loads either:
  1. Clean exported weights (``romo_hands_tmr_eval.pt`` produced by
     ``export_tmr_weights.py``), or
  2. Raw PyTorch Lightning training checkpoints (``*.ckpt``), automatically
     stripping ``_orig_mod.`` compile prefixes and ignoring decoder/optimizer keys.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class SDPAEncoderLayer(nn.Module):
    """Post-norm SDPA encoder layer matching training state-dict keys 1:1."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self._act = F.gelu if activation == "gelu" else F.relu

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv_proj(x).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0].contiguous(), qkv[1].contiguous(), qkv[2].contiguous()
        sdpa_mask = attn_mask.view(B, 1, 1, T) if attn_mask is not None else None
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        attn_out = self.out_proj(attn_out)

        x = self.norm1(x + self.dropout1(attn_out))
        ffn = self.linear2(self.dropout2(self._act(self.linear1(x))))
        return self.norm2(x + self.dropout3(ffn))


class SDPATransformerEncoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SDPAEncoderLayer(d_model, n_heads, dim_feedforward, dropout, activation)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_mask = ~src_key_padding_mask if src_key_padding_mask is not None else None
        x = src
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return x


class TMRBranchEncoder(nn.Module):
    """ACTOR-style transformer encoder outputting distribution parameters (mu, logvar)."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 8,
        ff_size: int = 3072,
        dropout: float = 0.1,
        max_seq_len: int = 300,
        attention_impl: str = "sdpa",
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, latent_dim)
        self.pos_enc = SinusoidalPositionalEncoding(latent_dim, max_seq_len, dropout)
        self.mu_token = nn.Parameter(torch.randn(1, 1, latent_dim))
        self.logvar_token = nn.Parameter(torch.randn(1, 1, latent_dim))

        if attention_impl == "sdpa":
            self.transformer = SDPATransformerEncoder(
                num_layers=num_layers,
                d_model=latent_dim,
                n_heads=num_heads,
                dim_feedforward=ff_size,
                dropout=dropout,
                activation="gelu",
            )
        elif attention_impl == "native":
            layer = nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=num_heads,
                dim_feedforward=ff_size,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        else:
            raise ValueError(f"Unsupported attention_impl={attention_impl!r}")

        self.ln = nn.LayerNorm(latent_dim)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        x = self.pos_enc(self.input_proj(x))
        x = torch.cat(
            [x, self.mu_token.expand(B, -1, -1), self.logvar_token.expand(B, -1, -1)],
            dim=1,
        )
        if mask is not None:
            extra = torch.ones(B, 2, device=mask.device, dtype=torch.bool)
            padding_mask = ~torch.cat([mask.bool(), extra], dim=1)
        else:
            padding_mask = None

        x = self.ln(self.transformer(x, src_key_padding_mask=padding_mask))
        return x[:, -2], x[:, -1]


class FrozenT5Encoder:
    """Lazy-loaded frozen T5 encoder (google/t5-v1_1-base) matching training numerics."""

    def __init__(self, model_name: str = "google/t5-v1_1-base", max_length: int = 256):
        self.model_name = model_name
        self.max_length = int(max_length)
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self, device: torch.device) -> None:
        if self._model is not None:
            if next(self._model.parameters()).device != device:
                self._model.to(device)
            return
        from transformers import T5EncoderModel, T5Tokenizer, T5TokenizerFast

        try:
            self._tokenizer = T5TokenizerFast.from_pretrained(self.model_name)
        except Exception:
            self._tokenizer = T5Tokenizer.from_pretrained(self.model_name, legacy=True)
        try:
            self._model = T5EncoderModel.from_pretrained(
                self.model_name, attn_implementation="sdpa"
            )
        except (TypeError, ValueError):
            self._model = T5EncoderModel.from_pretrained(self.model_name)
        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)
        self._model.to(device)

    @torch.no_grad()
    def encode(
        self, texts: Sequence[str], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_loaded(device)
        tok = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(device)
        attn_mask = tok["attention_mask"].to(device)
        out = self._model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        valid = attn_mask.bool()
        out = out.masked_fill(~valid.unsqueeze(-1), 0.0)
        return out.float(), valid


class HandTMREvaluator(nn.Module):
    """Inference-only RoMo Hands TMR evaluator (motion + text dual encoder)."""

    def __init__(
        self,
        motion_dim: int = 201,
        text_dim: int = 768,
        latent_dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 8,
        ff_size: int = 3072,
        dropout: float = 0.1,
        attention_impl: str = "sdpa",
        t5_model_name: str = "google/t5-v1_1-base",
        max_text_len: int = 256,
    ):
        super().__init__()
        self.config: dict[str, Any] = {
            "motion_dim": motion_dim,
            "text_dim": text_dim,
            "latent_dim": latent_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "ff_size": ff_size,
            "dropout": dropout,
            "attention_impl": attention_impl,
            "t5_model_name": t5_model_name,
            "max_text_len": max_text_len,
        }
        self.motion_encoder = TMRBranchEncoder(
            input_dim=motion_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ff_size=ff_size,
            dropout=dropout,
            attention_impl=attention_impl,
        )
        self.text_encoder = TMRBranchEncoder(
            input_dim=text_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ff_size=ff_size,
            dropout=dropout,
            attention_impl=attention_impl,
        )
        self.t5 = FrozenT5Encoder(model_name=t5_model_name, max_length=max_text_len)

    @torch.no_grad()
    def encode_motion(
        self, motion_201: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return deterministic latent embedding ``mu`` of shape ``[B, latent_dim]``."""
        mu, _ = self.motion_encoder(motion_201, mask)
        return mu

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], device: Optional[torch.device] = None) -> torch.Tensor:
        """Encode raw strings via frozen T5 -> TMR text encoder ``mu`` ``[B, latent_dim]``."""
        if device is None:
            device = next(self.parameters()).device
        t5_feats, t5_mask = self.t5.encode(texts, device=device)
        mu, _ = self.text_encoder(t5_feats, t5_mask)
        return mu

    @staticmethod
    def _clean_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Strip torch.compile ``_orig_mod.`` prefixes and keep encoder keys only."""
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            k2 = k.replace("._orig_mod.", ".").replace("_orig_mod.", "")
            if k2.startswith("motion_encoder.") or k2.startswith("text_encoder."):
                cleaned[k2] = v
        return cleaned

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str, device: str | torch.device = "cpu"
    ) -> "HandTMREvaluator":
        """Load either an exported ``romo_hands_tmr_eval.pt`` or a Lightning ``.ckpt``."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config") or ckpt.get("hyper_parameters") or {}
        raw_sd = ckpt.get("state_dict", ckpt)
        cleaned_sd = cls._clean_state_dict(raw_sd)

        # Auto-detect attention_impl from state-dict keys if not present in config
        attn_impl = cfg.get("attention_impl")
        if attn_impl is None:
            has_sdpa = any("qkv_proj" in k for k in cleaned_sd)
            attn_impl = "sdpa" if has_sdpa else "native"

        model = cls(
            motion_dim=int(cfg.get("motion_dim", 201)),
            text_dim=int(cfg.get("text_dim", 768)),
            latent_dim=int(cfg.get("latent_dim", 768)),
            num_layers=int(cfg.get("num_layers", 8)),
            num_heads=int(cfg.get("num_heads", 8)),
            ff_size=int(cfg.get("ff_size", 3072)),
            dropout=float(cfg.get("dropout", 0.1)),
            attention_impl=attn_impl,
            t5_model_name=str(cfg.get("t5_model_name", "google/t5-v1_1-base")),
            max_text_len=int(cfg.get("max_text_len", 256)),
        )
        model.load_state_dict(cleaned_sd, strict=True)
        model.to(device)
        model.eval()
        return model
