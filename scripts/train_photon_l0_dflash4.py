#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class PHOTONL0DFlashConfig:
    hidden_dim: int = 256
    chunk_factor: int = 4
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 64
    intermediate_dim: int = 512
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    qk_norm: bool = False
    use_gelu_tanh: bool = False

    def validate(self) -> "PHOTONL0DFlashConfig":
        if not (1 <= self.num_layers <= 2):
            raise ValueError(f"num_layers must be 1 or 2, got {self.num_layers}")
        if self.chunk_factor < 1:
            raise ValueError(f"chunk_factor must be >= 1, got {self.chunk_factor}")
        if self.num_heads < 1 or self.num_kv_heads < 1 or self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.head_dim < 2 or self.head_dim % 2 != 0:
            raise ValueError("head_dim must be positive and even")
        if self.intermediate_dim < 1 or self.hidden_dim < 1:
            raise ValueError("hidden_dim and intermediate_dim must be positive")
        if not (math.isfinite(self.rms_norm_eps) and self.rms_norm_eps > 0):
            raise ValueError("rms_norm_eps must be finite and positive")
        if not (math.isfinite(self.rope_theta) and self.rope_theta > 0):
            raise ValueError("rope_theta must be finite and positive")
        return self

    @classmethod
    def from_photon_config(
        cls,
        photon_cfg: dict[str, Any],
        *,
        num_layers: int = 2,
        intermediate_dim: Optional[int] = None,
    ) -> "PHOTONL0DFlashConfig":
        hidden_dim = int(photon_cfg.get("hidden_dim", photon_cfg.get("hidden_size", 3840)))
        chunk_factors = photon_cfg.get("chunk_factors") or [4]
        num_heads = int(photon_cfg.get("num_heads", photon_cfg.get("num_attention_heads", 16)))
        num_kv_heads = int(photon_cfg.get("num_kv_heads", photon_cfg.get("num_key_value_heads", num_heads)))
        head_dim = int(photon_cfg.get("head_dim", hidden_dim // max(1, num_heads)))
        default_inter = int(photon_cfg.get("intermediate_dim", photon_cfg.get("intermediate_size", hidden_dim * 2)))
        activation = str(photon_cfg.get("hidden_activation", ""))
        return cls(
            hidden_dim=hidden_dim,
            chunk_factor=int(chunk_factors[0]),
            num_layers=num_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_dim=int(intermediate_dim) if intermediate_dim is not None else default_inter,
            rms_norm_eps=float(photon_cfg.get("rms_norm_eps", 1e-5)),
            rope_theta=float(photon_cfg.get("rope_theta", 10_000.0)),
            qk_norm=bool(photon_cfg.get("qk_norm", photon_cfg.get("use_qk_norm", False))),
            use_gelu_tanh=(activation == "gelu_pytorch_tanh") or bool(photon_cfg.get("use_gelu_tanh", False)),
        ).validate()

    def to_config_json(self) -> dict[str, Any]:
        fields = asdict(self)
        return {
            "model_type": "photon_l0_dflash",
            "architectures": ["PHOTONLevel0DFlashDrafter"],
            **fields,
            "dflash_l0": dict(fields),
        }

    def expected_tensor_keys(self) -> set[str]:
        keys = {
            "mask_token_embed",
            "slot_pos_embed",
            "latent_norm.weight",
            "latent_proj.weight",
            "norm.weight",
        }
        for idx in range(self.num_layers):
            prefix = f"layers.{idx}"
            keys.update({
                f"{prefix}.input_layernorm.weight",
                f"{prefix}.post_attention_layernorm.weight",
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
                f"{prefix}.self_attn.o_proj.weight",
                f"{prefix}.mlp.gate_proj.weight",
                f"{prefix}.mlp.up_proj.weight",
                f"{prefix}.mlp.down_proj.weight",
            })
            if self.qk_norm:
                keys.add(f"{prefix}.self_attn.q_norm.weight")
                keys.add(f"{prefix}.self_attn.k_norm.weight")
        return keys


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RMSNormNoScale(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, offset: int, theta: float) -> torch.Tensor:
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(offset, offset + seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0)
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return rotated.to(x.dtype)


def softcap_logits(logits: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return logits
    return cap * torch.tanh(logits / cap)


class PHOTONL0DFlashAttention(nn.Module):
    def __init__(self, cfg: PHOTONL0DFlashConfig) -> None:
        super().__init__()
        self.heads = cfg.num_heads
        self.kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.rope_theta = cfg.rope_theta
        self.q_proj = nn.Linear(cfg.hidden_dim, cfg.num_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_dim, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else None

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch, q_len, _ = x.shape
        ctx_len = context.shape[1]
        joint = torch.cat([context, x], dim=1) if ctx_len > 0 else x
        total_len = joint.shape[1]
        q = self.q_proj(x).view(batch, q_len, self.heads, self.head_dim)
        k = self.k_proj(joint).view(batch, total_len, self.kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = apply_rope(q.transpose(1, 2), offset=ctx_len, theta=self.rope_theta)
        k = apply_rope(k.transpose(1, 2), offset=0, theta=self.rope_theta)
        v = self.v_proj(joint).view(batch, total_len, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_heads != self.heads:
            repeat = self.heads // self.kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(batch, q_len, -1))


class PHOTONL0DFlashMLP(nn.Module):
    def __init__(self, cfg: PHOTONL0DFlashConfig) -> None:
        super().__init__()
        self.use_gelu_tanh = cfg.use_gelu_tanh
        self.gate_proj = nn.Linear(cfg.hidden_dim, cfg.intermediate_dim, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_dim, cfg.intermediate_dim, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_dim, cfg.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        act = F.gelu(gate, approximate="tanh") if self.use_gelu_tanh else F.silu(gate)
        return self.down_proj(act * self.up_proj(x))


class PHOTONL0DFlashLayer(nn.Module):
    def __init__(self, cfg: PHOTONL0DFlashConfig) -> None:
        super().__init__()
        self.self_attn = PHOTONL0DFlashAttention(cfg)
        self.mlp = PHOTONL0DFlashMLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_dim, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_dim, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(self.input_layernorm(x), context=context)
        return h + self.mlp(self.post_attention_layernorm(h))


class PHOTONLevel0DFlashDrafter(nn.Module):
    def __init__(self, cfg: PHOTONL0DFlashConfig) -> None:
        super().__init__()
        self.config = cfg.validate()
        self.mask_token_embed = nn.Parameter(torch.randn(1, 1, cfg.hidden_dim) * 0.02)
        self.slot_pos_embed = nn.Parameter(torch.randn(1, cfg.chunk_factor, cfg.hidden_dim) * 0.02)
        self.latent_norm = RMSNorm(cfg.hidden_dim, cfg.rms_norm_eps)
        self.latent_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.layers = nn.ModuleList([PHOTONL0DFlashLayer(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_dim, cfg.rms_norm_eps)

    def forward(
        self,
        active_latent: torch.Tensor,
        prefix_embeddings: Optional[torch.Tensor] = None,
        draft_count: Optional[int] = None,
    ) -> torch.Tensor:
        if active_latent.ndim == 2:
            active_latent = active_latent.unsqueeze(1)
        batch = active_latent.shape[0]
        dtype = active_latent.dtype
        count = max(1, min(self.config.chunk_factor, draft_count or self.config.chunk_factor))
        context = self.latent_proj(self.latent_norm(active_latent))
        masks = (
            self.mask_token_embed.to(dtype).expand(batch, count, -1)
            + self.slot_pos_embed[:, :count, :].to(dtype)
        )
        prefix_len = prefix_embeddings.shape[1] if prefix_embeddings is not None else 0
        hidden = torch.cat([prefix_embeddings.to(dtype), masks], dim=1) if prefix_len > 0 else masks
        for layer in self.layers:
            hidden = layer(hidden, context=context)
        return self.norm(hidden[:, prefix_len:, :])


class _TeacherRotaryCache:
    def __init__(
        self,
        head_dim: int,
        rope_theta: float,
        proportional: bool = False,
        partial_rotary_factor: float = 1.0,
    ) -> None:
        self.head_dim = head_dim
        if proportional and partial_rotary_factor < 1.0:
            rope_angles = int(partial_rotary_factor * head_dim / 2.0)
            self.rotated_half = rope_angles
            self._inv_freq = 1.0 / (
                rope_theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / float(head_dim))
            )
        else:
            self.rotated_half = head_dim // 2
            self._inv_freq = 1.0 / (
                rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
            )

    def cos_sin(self, seq_len: int, offset: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        inv = self._inv_freq.to(device=device, dtype=torch.float32)
        pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv)
        half = self.head_dim // 2
        if self.rotated_half < half:
            pad_n = half - self.rotated_half
            cos_h = torch.cat([freqs.cos(), torch.ones(seq_len, pad_n, device=device, dtype=torch.float32)], dim=-1)
            sin_h = torch.cat([freqs.sin(), torch.zeros(seq_len, pad_n, device=device, dtype=torch.float32)], dim=-1)
        else:
            cos_h = freqs.cos()
            sin_h = freqs.sin()
        cos = torch.cat([cos_h, cos_h], dim=-1).unsqueeze(0).unsqueeze(0).to(dtype)
        sin = torch.cat([sin_h, sin_h], dim=-1).unsqueeze(0).unsqueeze(0).to(dtype)
        return cos, sin


class _TeacherAttention(nn.Module):
    def __init__(self, cfg: dict[str, Any], layer_type: str, rope: _TeacherRotaryCache) -> None:
        super().__init__()
        is_gemma4 = cfg.get("donor_architecture") == "gemma4_unified_text" or bool(cfg.get("four_norm_block", False))
        is_sliding = layer_type == "sliding_attention"
        hidden_dim = int(cfg.get("hidden_dim", cfg.get("hidden_size")))
        self.heads = int(cfg["num_heads"])
        base_kv = int(cfg["num_kv_heads"])
        base_hd = int(cfg["head_dim"])
        self.is_sliding = is_sliding
        self.use_k_eq_v = is_gemma4 and bool(cfg.get("attention_k_eq_v", False)) and not is_sliding
        self.head_dim = base_hd if (is_sliding or not is_gemma4) else int(cfg.get("global_head_dim", base_hd))
        self.kv_heads = (
            base_kv
            if (is_sliding or not self.use_k_eq_v)
            else int(cfg.get("num_global_key_value_heads", base_kv))
        )
        self.num_groups = self.heads // self.kv_heads
        self.sliding_window = int(cfg.get("sliding_window", 1024)) if is_sliding else 0
        self.scale = 1.0 if is_gemma4 else (1.0 / math.sqrt(float(self.head_dim)))
        self.rope = rope
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.q_proj = nn.Linear(hidden_dim, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = None if self.use_k_eq_v else nn.Linear(hidden_dim, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, hidden_dim, bias=False)
        use_qk = bool(cfg.get("qk_norm", False))
        self.q_norm = RMSNorm(self.head_dim, eps) if use_qk else None
        self.k_norm = RMSNorm(self.head_dim, eps) if use_qk else None
        self.v_norm = RMSNormNoScale(eps) if (is_gemma4 and bool(cfg.get("v_norm", True))) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        q = self.q_proj(x).view(b, l, self.heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = q.transpose(1, 2)
        k_raw = self.k_proj(x).view(b, l, self.kv_heads, self.head_dim)
        k = (self.k_norm(k_raw) if self.k_norm is not None else k_raw).transpose(1, 2)
        v_raw = self.v_proj(x).view(b, l, self.kv_heads, self.head_dim) if self.v_proj is not None else k_raw
        v = (self.v_norm(v_raw) if self.v_norm is not None else v_raw).transpose(1, 2)
        cos, sin = self.rope.cos_sin(l, 0, x.device, q.dtype)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)
        if self.is_sliding and self.sliding_window > 0 and l > self.sliding_window:
            q_pos = torch.arange(l, device=x.device).unsqueeze(1)
            k_pos = torch.arange(l, device=x.device).unsqueeze(0)
            mask = (k_pos <= q_pos) & ((q_pos - k_pos) < self.sliding_window)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=(l > 1), scale=self.scale)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, l, -1))


class _TeacherBlock(nn.Module):
    def __init__(self, cfg: dict[str, Any], layer_type: str, rope: _TeacherRotaryCache) -> None:
        super().__init__()
        hidden_dim = int(cfg.get("hidden_dim", cfg.get("hidden_size")))
        inter_dim = int(cfg.get("intermediate_dim", cfg.get("intermediate_size")))
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        use_gelu = str(cfg.get("hidden_activation", "")) == "gelu_pytorch_tanh"
        self.self_attn = _TeacherAttention(cfg, layer_type, rope)
        self.mlp = PHOTONL0DFlashMLP(
            PHOTONL0DFlashConfig(
                hidden_dim=hidden_dim,
                intermediate_dim=inter_dim,
                use_gelu_tanh=use_gelu,
                rms_norm_eps=eps,
            )
        )
        self.input_layernorm = RMSNorm(hidden_dim, eps)
        self.post_attention_layernorm = RMSNorm(hidden_dim, eps)
        four_norm = bool(cfg.get("four_norm_block", False))
        self.pre_feedforward_layernorm = RMSNorm(hidden_dim, eps) if four_norm else None
        self.post_feedforward_layernorm = RMSNorm(hidden_dim, eps) if four_norm else None
        self.layer_scalar = nn.Parameter(torch.ones(1)) if bool(cfg.get("layer_scalar", False)) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(self.input_layernorm(x))
        if self.pre_feedforward_layernorm is not None and self.post_feedforward_layernorm is not None:
            h = x + self.post_attention_layernorm(attn_out)
            h = h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))
        else:
            h = x + attn_out
            h = h + self.mlp(self.post_attention_layernorm(h))
        if self.layer_scalar is not None:
            h = h * self.layer_scalar.to(h.dtype)
        return h


class _TeacherStack(nn.Module):
    def __init__(
        self,
        cfg: dict[str, Any],
        layer_types: list[str],
        sliding_rope: _TeacherRotaryCache,
        full_rope: _TeacherRotaryCache,
    ) -> None:
        super().__init__()
        hidden_dim = int(cfg.get("hidden_dim", cfg.get("hidden_size")))
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.layers = nn.ModuleList([
            _TeacherBlock(cfg, lt, sliding_rope if lt == "sliding_attention" else full_rope)
            for lt in layer_types
        ])
        self.norm = RMSNorm(hidden_dim, eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _TeacherChunker(nn.Module):
    def __init__(self, chunk_factor: int, input_dim: int, output_dim: int, chunker_type: str) -> None:
        super().__init__()
        self.chunk_factor = chunk_factor
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.chunker_type = chunker_type
        self.proj: Optional[nn.Linear] = None
        self.conv: Optional[nn.Conv1d] = None
        if chunker_type == "linear" or (chunker_type == "concatenate" and chunk_factor * input_dim != output_dim):
            self.proj = nn.Linear(chunk_factor * input_dim, output_dim, bias=True)
        elif chunker_type == "mean_pool" and input_dim != output_dim:
            self.proj = nn.Linear(input_dim, output_dim, bias=False)
        elif chunker_type == "conv1d":
            self.conv = nn.Conv1d(input_dim, output_dim, kernel_size=chunk_factor, stride=chunk_factor, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, _ = x.shape
        chunks = seq_len // self.chunk_factor
        if chunks == 0:
            return x.new_zeros((b, 0, self.output_dim))
        if self.chunker_type == "conv1d":
            assert self.conv is not None
            return self.conv(x.transpose(1, 2)).transpose(1, 2)
        if self.chunker_type == "mean_pool":
            pooled = x.reshape(b, chunks, self.chunk_factor, self.input_dim).mean(dim=2)
            return self.proj(pooled) if self.proj is not None else pooled
        packed = x.reshape(b, chunks, self.chunk_factor * self.input_dim)
        return self.proj(packed) if self.proj is not None else packed


class _TeacherConverter(nn.Module):
    def __init__(self, cond_len: int, hidden_dim: int, converter_type: str) -> None:
        super().__init__()
        self.cond_len = cond_len
        self.hidden_dim = hidden_dim
        self.converter_type = converter_type
        self.conv: Optional[nn.Conv1d] = None
        self.proj: Optional[nn.Linear] = None
        self.up_proj: Optional[nn.Linear] = None
        if converter_type == "conv1d":
            self.conv = nn.Conv1d(hidden_dim, cond_len * hidden_dim, kernel_size=1, stride=1, bias=True)
        elif converter_type == "linear":
            self.proj = nn.Linear(hidden_dim, cond_len * hidden_dim, bias=False)
        else:
            self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.up_proj = nn.Linear(hidden_dim, cond_len * hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, m, _ = x.shape
        if self.converter_type == "conv1d":
            assert self.conv is not None
            out = self.conv(x.transpose(1, 2)).transpose(1, 2)
        elif self.converter_type == "linear":
            assert self.proj is not None
            out = self.proj(x)
        else:
            assert self.proj is not None and self.up_proj is not None
            out = self.up_proj(F.silu(self.proj(x)))
        return out.reshape(b, m, self.cond_len, self.hidden_dim)


class _TeacherSparseCopyBypass(nn.Module):
    def __init__(self, hidden_dim: int, scb_cfg: dict[str, Any], rms_norm_eps: float, rope_theta: float) -> None:
        super().__init__()
        self.num_q_heads = int(scb_cfg.get("num_q_heads", 4))
        self.num_kv_heads = int(scb_cfg.get("num_kv_heads", 2))
        self.head_dim = int(scb_cfg.get("head_dim", 64))
        self.conv_kernel = int(scb_cfg.get("conv_kernel", 4))
        self.block_size = int(scb_cfg.get("block_size", 8))
        self.top_k_blocks = int(scb_cfg.get("top_k_blocks", 16))
        self.local_window = int(scb_cfg.get("local_window", 32))
        self.use_rope = bool(scb_cfg.get("use_rope", False))
        self.min_copy_distance = int(scb_cfg.get("min_copy_distance", 4))
        self.has_sink = bool(scb_cfg.get("has_sink", True))
        self.per_head_gate = bool(scb_cfg.get("per_head_gate", self.has_sink))
        self.num_groups = self.num_q_heads // self.num_kv_heads
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.q_in_norm = RMSNorm(hidden_dim, rms_norm_eps)
        self.q_proj = nn.Linear(hidden_dim, self.q_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.kv_dim, bias=False)
        self.k_conv = nn.Conv1d(self.kv_dim, self.kv_dim, kernel_size=self.conv_kernel, groups=self.kv_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, rms_norm_eps)
        self.o_proj = nn.Linear(self.q_dim, hidden_dim, bias=False)
        self.gate_alpha = nn.Parameter(torch.zeros((self.num_q_heads,) if self.per_head_gate else (), dtype=torch.float32))
        self.sink_logit = nn.Parameter(torch.full((self.num_q_heads,), 2.0, dtype=torch.float32)) if self.has_sink else None
        self.rope = _TeacherRotaryCache(self.head_dim, rope_theta, proportional=False)

    def _apply(self, fn: Any, recurse: bool = True) -> "_TeacherSparseCopyBypass":
        res = super()._apply(fn, recurse=recurse)
        if self.gate_alpha.is_floating_point() and self.gate_alpha.dtype != torch.float32:
            self.gate_alpha.data = self.gate_alpha.data.to(torch.float32)
        if self.sink_logit is not None and self.sink_logit.is_floating_point() and self.sink_logit.dtype != torch.float32:
            self.sink_logit.data = self.sink_logit.data.to(torch.float32)
        return res

    def forward_parallel(self, token_hidden: torch.Tensor, dec_embeds: torch.Tensor) -> torch.Tensor:
        b, seq_len, hdim = token_hidden.shape
        if seq_len <= self.min_copy_distance:
            return token_hidden
        dev, dtype = token_hidden.device, token_hidden.dtype
        lq = seq_len - 1
        q = self.q_norm(self.q_proj(self.q_in_norm(token_hidden[:, 1:, :])).view(b, lq, self.num_q_heads, self.head_dim)).transpose(1, 2)
        if self.use_rope:
            cos_q, sin_q = self.rope.cos_sin(lq, 1, dev, q.dtype)
            q = (q * cos_q) + (rotate_half(q) * sin_q)
        dec_k_src = dec_embeds[:, :-1, :].to(self.k_proj.weight.dtype)
        rk_t = self.k_proj(dec_k_src).transpose(1, 2)
        rk_pad = F.pad(rk_t, (self.conv_kernel, 0))[:, :, :-1]
        k_conv = F.conv1d(rk_pad, self.k_conv.weight.to(rk_pad.dtype), bias=None, groups=self.kv_dim).transpose(1, 2)
        k = self.k_norm(k_conv.view(b, lq, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        if self.use_rope:
            cos_k, sin_k = self.rope.cos_sin(lq, 0, dev, k.dtype)
            k = (k * cos_k) + (rotate_half(k) * sin_k)
        v = self.v_proj(dec_k_src).view(b, lq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k_rep = k.repeat_interleave(self.num_groups, dim=1) if self.num_groups > 1 else k
        v_rep = v.repeat_interleave(self.num_groups, dim=1) if self.num_groups > 1 else v

        qi = torch.arange(lq, device=dev).unsqueeze(1)
        ji = torch.arange(lq, device=dev).unsqueeze(0)
        loc_end = (qi + 1) - (self.min_copy_distance - 1)
        causal = ji < loc_end
        allow_local = causal & (ji >= (loc_end - self.local_window))
        n_full = lq // self.block_size
        if n_full > 0:
            k_blk = k_rep[:, :, : n_full * self.block_size, :].reshape(
                b, self.num_q_heads, n_full, self.block_size, self.head_dim
            ).mean(dim=3)
            b_scores = torch.einsum("bhtd,bhnd->bhtn", q.float(), k_blk.float()).amax(dim=1) / math.sqrt(float(self.head_dim))
            valid_b = ((torch.arange(n_full, device=dev).unsqueeze(0) + 1) * self.block_size) <= loc_end
            top_b = torch.topk(b_scores.masked_fill(~valid_b.unsqueeze(0), float("-inf")), k=min(self.top_k_blocks, n_full), dim=-1).indices
            sel_b = torch.zeros((b, lq, n_full), dtype=torch.bool, device=dev)
            sel_b.scatter_(2, top_b, True)
            sel_b = sel_b & valid_b.unsqueeze(0)
            allow = allow_local.unsqueeze(0).expand(b, -1, -1).clone()
            allow[:, :, : n_full * self.block_size] |= sel_b.repeat_interleave(self.block_size, dim=2)
            allow = allow & causal.unsqueeze(0)
        else:
            allow = allow_local.unsqueeze(0).expand(b, -1, -1)

        scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        allow_m = allow.unsqueeze(1)
        scores_m = torch.where(allow_m, scores, torch.full_like(scores, -1e9))
        if self.sink_logit is not None:
            sink = self.sink_logit.float().view(1, self.num_q_heads, 1, 1)
            max_s = torch.maximum(scores_m.amax(dim=-1, keepdim=True), sink)
            exp_k = torch.exp(scores_m - max_s) * allow_m.to(scores.dtype)
            attn_w = (exp_k / (exp_k.sum(dim=-1, keepdim=True) + torch.exp(sink - max_s))).to(v_rep.dtype)
        else:
            has_any = allow_m.any(dim=-1, keepdim=True)
            attn_w = (torch.softmax(torch.where(has_any, scores_m, torch.zeros_like(scores_m)), dim=-1) * has_any.to(scores.dtype)).to(v_rep.dtype)
        attn_out = torch.matmul(attn_w, v_rep)
        if self.gate_alpha.ndim == 1:
            gate = torch.tanh(self.gate_alpha.float()).view(1, self.num_q_heads, 1, 1).to(attn_out.dtype)
            flat = (attn_out * gate).transpose(1, 2).reshape(b, lq, self.q_dim)
            res_tail = self.o_proj(flat.to(self.o_proj.weight.dtype)).to(dtype)
        else:
            flat = attn_out.transpose(1, 2).reshape(b, lq, self.q_dim)
            res_tail = (self.o_proj(flat.to(self.o_proj.weight.dtype)) * torch.tanh(self.gate_alpha.float()).to(dtype)).to(dtype)
        return token_hidden + torch.cat([token_hidden.new_zeros((b, 1, hdim)), res_tail], dim=1)


class _TeacherLevel(nn.Module):
    def __init__(
        self,
        cfg: dict[str, Any],
        level_idx: int,
        sliding_rope: _TeacherRotaryCache,
        full_rope: _TeacherRotaryCache,
    ) -> None:
        super().__init__()
        hidden_dim = int(cfg.get("hidden_dim", cfg.get("hidden_size")))
        chunk_factor = int(cfg["chunk_factors"][level_idx])
        cond_len = int(cfg["conditioning_lengths"][level_idx])
        enc_in_dim = int(cfg.get("encoder_embed_dim", hidden_dim)) if level_idx == 0 else hidden_dim
        specs = cfg.get("level_specs")
        default_layers = int(cfg.get("num_layers", 2))
        if specs and level_idx < len(specs):
            enc_types = list(specs[level_idx]["encoder_layer_types"])
            dec_types = list(specs[level_idx]["decoder_layer_types"])
        else:
            enc_types = ["full_attention"] * default_layers
            dec_types = ["full_attention"] * default_layers
        self.chunker = _TeacherChunker(chunk_factor, enc_in_dim, hidden_dim, str(cfg.get("chunker_type", "linear")))
        self.encoder = _TeacherStack(cfg, enc_types, sliding_rope, full_rope)
        self.converter = _TeacherConverter(cond_len, hidden_dim, str(cfg.get("converter_type", "conv1d")))
        self.decoder = _TeacherStack(cfg, dec_types, sliding_rope, full_rope)
        self.start_latent = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.bos_latent = nn.Parameter(torch.zeros(1, 1, hidden_dim)) if bool(cfg.get("use_encoder_bos_latent", False)) else None


class FrozenPHOTONCheckpointTeacher(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = int(cfg["vocab_size"])
        self.hidden_dim = int(cfg.get("hidden_dim", cfg.get("hidden_size")))
        self.num_levels = int(cfg["levels"])
        self.chunk_factors = [int(x) for x in cfg["chunk_factors"]]
        self.conditioning_lengths = [int(x) for x in cfg["conditioning_lengths"]]
        self.compression_ratio = math.prod(self.chunk_factors)
        is_gemma4 = cfg.get("donor_architecture") == "gemma4_unified_text" or bool(cfg.get("four_norm_block", False))
        self.embed_scale = math.sqrt(float(self.hidden_dim)) if is_gemma4 else 1.0
        self.final_logit_softcapping = float(cfg.get("final_logit_softcapping", 0.0) or 0.0)
        sliding_rope = _TeacherRotaryCache(int(cfg["head_dim"]), float(cfg.get("rope_theta", 10_000.0)), proportional=False)
        full_rope = _TeacherRotaryCache(
            int(cfg.get("global_head_dim", cfg["head_dim"])),
            float(cfg.get("full_rope_theta", cfg.get("rope_theta", 10_000.0))),
            proportional=is_gemma4,
            partial_rotary_factor=float(cfg.get("full_partial_rotary_factor", 1.0)),
        )
        enc_embed_dim = int(cfg.get("encoder_embed_dim", self.hidden_dim))
        self.encoder_embed_tokens = nn.Embedding(self.vocab_size, enc_embed_dim)
        self.decoder_embed_tokens = nn.Embedding(self.vocab_size, self.hidden_dim)
        self.levels = nn.ModuleList([_TeacherLevel(cfg, idx, sliding_rope, full_rope) for idx in range(self.num_levels)])
        scb_cfg = cfg.get("sparse_copy_bypass")
        self.sparse_copy_bypass: Optional[_TeacherSparseCopyBypass] = (
            _TeacherSparseCopyBypass(
                self.hidden_dim,
                scb_cfg,
                rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
                rope_theta=float(cfg.get("rope_theta", 10_000.0)),
            )
            if (isinstance(scb_cfg, dict) and bool(scb_cfg.get("enabled", False)))
            else None
        )
        self.lm_head = None if bool(cfg.get("tie_word_embeddings", True)) else nn.Linear(self.hidden_dim, self.vocab_size, bias=False)

    @classmethod
    def from_pretrained(cls, model_path: str, device: torch.device, dtype: torch.dtype) -> "FrozenPHOTONCheckpointTeacher":
        from safetensors.torch import load_file

        root = Path(model_path)
        if not root.exists():
            from huggingface_hub import snapshot_download

            root = Path(snapshot_download(repo_id=model_path, token=os.environ.get("HF_TOKEN")))
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        model = cls(cfg).to(dtype=dtype)
        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards = [root / name for name in sorted(set(weight_map.values()))]
        else:
            shards = [p for p in sorted(root.glob("*.safetensors")) if p.name != "model-mtp.safetensors"]
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {root}")
        state: dict[str, torch.Tensor] = {}
        for shard in shards:
            for k, v in load_file(str(shard), device="cpu").items():
                if (k.endswith(".converter.conv.weight") or k.endswith(".k_conv.weight")) and v.ndim == 3:
                    v = v.permute(0, 2, 1).contiguous()
                state[k] = v
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint weight mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
        model = model.to(device=device, dtype=dtype)
        freeze_teacher(model)
        return model

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        w = self.lm_head.weight if self.lm_head is not None else self.decoder_embed_tokens.weight
        raw = F.linear(hidden.to(w.dtype), w)
        return softcap_logits(raw.float(), self.final_logit_softcapping)

    @staticmethod
    def _cond_stream(
        complete: int,
        is_top: bool,
        self_states: torch.Tensor,
        parent_cond: Optional[torch.Tensor],
        start_latent: torch.Tensor,
    ) -> torch.Tensor:
        if complete <= 1:
            return start_latent
        if is_top:
            return torch.cat([start_latent, self_states[:, : complete - 1, :]], dim=1)
        assert parent_cond is not None
        return torch.cat([start_latent, parent_cond[:, 1:complete, :]], dim=1)

    @torch.no_grad()
    def extract_chunk_targets(
        self,
        tokens: torch.Tensor,
        *,
        anchored: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        b, seq_len = tokens.shape
        c0 = self.chunk_factors[0]
        aligned_len = (seq_len // self.compression_ratio) * self.compression_ratio
        if aligned_len <= 0:
            raise ValueError(f"Sequence length {seq_len} must be >= compression_ratio {self.compression_ratio}")
        tokens = tokens[:, :aligned_len]
        states = [self.encoder_embed_tokens(tokens) * self.embed_scale]
        for lvl_idx in range(self.num_levels):
            lvl = self.levels[lvl_idx]
            chunked = lvl.chunker(states[lvl_idx])
            if lvl.bos_latent is not None:
                bos = lvl.bos_latent.to(chunked.dtype).expand(b, 1, self.hidden_dim)
                enc_out = lvl.encoder(torch.cat([bos, chunked], dim=1))[:, 1:, :]
            else:
                enc_out = lvl.encoder(chunked)
            states.append(enc_out)

        dtype = states[0].dtype
        parent_cond: Optional[torch.Tensor] = None
        for lvl_idx in range(self.num_levels - 1, 0, -1):
            lvl = self.levels[lvl_idx]
            chunk = self.chunk_factors[lvl_idx]
            cond_len = self.conditioning_lengths[lvl_idx]
            complete = states[lvl_idx + 1].shape[1]
            start = lvl.start_latent.to(dtype).expand(b, 1, self.hidden_dim)
            cond = self._cond_stream(complete, lvl_idx == self.num_levels - 1, states[lvl_idx + 1], parent_cond, start)
            u = lvl.converter(cond)
            child = states[lvl_idx].reshape(b, complete, chunk, self.hidden_dim)
            seq = torch.cat([u, child[:, :, : chunk - 1, :]], dim=2) if chunk > 1 else u
            dec = lvl.decoder(seq.reshape(b * complete, seq.shape[2], self.hidden_dim)).reshape(
                b, complete, seq.shape[2], self.hidden_dim
            )
            parent_cond = dec[:, :, cond_len - 1 :, :].reshape(b, complete * chunk, self.hidden_dim)

        lvl0 = self.levels[0]
        cond_len0 = self.conditioning_lengths[0]
        complete0 = aligned_len // c0
        dec_embeds = self.decoder_embed_tokens(tokens) * self.embed_scale
        start0 = lvl0.start_latent.to(dtype).expand(b, 1, self.hidden_dim)
        cond_stream0 = self._cond_stream(
            complete0,
            parent_cond is None,
            states[1] if len(states) > 1 else start0,
            parent_cond,
            start0,
        )
        u0 = lvl0.converter(cond_stream0)
        dec_chunks = dec_embeds.reshape(b, complete0, c0, self.hidden_dim)
        seq0 = torch.cat([u0, dec_chunks[:, :, : c0 - 1, :]], dim=2) if c0 > 1 else u0
        dec0 = lvl0.decoder(seq0.reshape(b * complete0, seq0.shape[2], self.hidden_dim)).reshape(
            b, complete0, seq0.shape[2], self.hidden_dim
        )
        token_hidden = dec0[:, :, cond_len0 - 1 :, :].reshape(b, aligned_len, self.hidden_dim)
        if self.sparse_copy_bypass is not None:
            token_hidden = self.sparse_copy_bypass.forward_parallel(token_hidden, dec_embeds)

        z_1 = cond_stream0.reshape(b * complete0, 1, self.hidden_dim)
        hidden_chunks = token_hidden.reshape(b * complete0, c0, self.hidden_dim)
        tok_chunks = tokens.reshape(b * complete0, c0)
        if anchored and c0 > 1:
            prefix_emb = dec_chunks[:, :, 0:1, :].reshape(b * complete0, 1, self.hidden_dim)
            return z_1, prefix_emb, hidden_chunks[:, 1:, :], tok_chunks[:, 1:]
        return z_1, None, hidden_chunks, tok_chunks


class FrozenPHOTONTeacherStub(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, chunk_factor: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.chunk_factor = chunk_factor
        self.decoder_embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.l1_summary = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.l0_decoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    @torch.no_grad()
    def extract_chunk_targets(
        self, chunk_tokens: torch.Tensor, *, anchored: bool = True
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        emb = self.decoder_embed_tokens(chunk_tokens)
        z_1 = self.l1_summary(emb.mean(dim=1, keepdim=True))
        dec_in = torch.cat([z_1, emb[:, :-1, :]], dim=1)
        hidden, _ = self.l0_decoder(dec_in)
        if anchored and chunk_tokens.shape[1] > 1:
            return z_1, emb[:, :1, :], hidden[:, 1:, :], chunk_tokens[:, 1:]
        return z_1, None, hidden, chunk_tokens

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)


def freeze_teacher(teacher: nn.Module) -> None:
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)


def chunked_distill_backward(
    teacher: Any,
    draft_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    target_tokens: torch.Tensor,
    *,
    temperature: float,
    kl_weight: float,
    ce_weight: float,
    loss_chunk_tokens: int,
    loss_scale: float = 1.0,
) -> dict[str, float]:
    n_chunks, draft_count, hidden_dim = draft_hidden.shape
    flat_draft = draft_hidden.reshape(-1, hidden_dim)
    flat_teacher = teacher_hidden.reshape(-1, hidden_dim)
    flat_targets = target_tokens.reshape(-1)
    total_tokens = flat_draft.shape[0]

    grad_draft = torch.zeros_like(flat_draft)
    kl_sum = 0.0
    ce_sum = 0.0
    agree_flags: list[torch.Tensor] = []

    for start in range(0, total_tokens, loss_chunk_tokens):
        end = min(total_tokens, start + loss_chunk_tokens)
        sub_n = end - start
        weight_frac = (sub_n / float(total_tokens)) * loss_scale
        sub_draft = flat_draft[start:end].detach().requires_grad_(True)
        with torch.no_grad():
            t_logits = teacher.project_logits(flat_teacher[start:end]).float()
            t_probs = F.softmax(t_logits / temperature, dim=-1)
            t_top1 = t_logits.argmax(dim=-1)
        d_logits = teacher.project_logits(sub_draft).float()
        d_log_probs = F.log_softmax(d_logits / temperature, dim=-1)
        kl = F.kl_div(d_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)
        ce = F.cross_entropy(d_logits, flat_targets[start:end])
        sub_loss = (kl_weight * kl + ce_weight * ce) * weight_frac
        sub_loss.backward()
        assert sub_draft.grad is not None
        grad_draft[start:end] = sub_draft.grad
        kl_sum += float(kl.detach().item()) * sub_n
        ce_sum += float(ce.detach().item()) * sub_n
        with torch.no_grad():
            agree_flags.append(d_logits.argmax(dim=-1) == t_top1)

    flat_draft.backward(grad_draft)
    agree = torch.cat(agree_flags, dim=0).reshape(n_chunks, draft_count)
    kl_mean = kl_sum / float(total_tokens)
    ce_mean = ce_sum / float(total_tokens)
    return {
        "loss": kl_weight * kl_mean + ce_weight * ce_mean,
        "kl_loss": kl_mean,
        "ce_loss": ce_mean,
        "top1_agree": float(agree.float().mean().item()),
        "chunk_all_agree": float(agree.all(dim=-1).float().mean().item()),
    }


def export_drafter_checkpoint(
    drafter: PHOTONLevel0DFlashDrafter,
    output_dir: Path,
    save_dtype: torch.dtype,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = drafter.config
    expected_keys = cfg.expected_tensor_keys()
    tensors = {
        k: v.detach().to(device="cpu", dtype=save_dtype).contiguous()
        for k, v in drafter.state_dict().items()
    }
    if set(tensors.keys()) != expected_keys:
        missing = sorted(expected_keys - set(tensors.keys()))
        extra = sorted(set(tensors.keys()) - expected_keys)
        raise RuntimeError(f"Drafter key mismatch vs Swift schema: missing={missing} extra={extra}")
    cfg_path = output_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg.to_config_json(), indent=2) + "\n", encoding="utf-8")
    try:
        from safetensors.torch import save_file

        weights_path = output_dir / "model.safetensors"
        save_file(tensors, str(weights_path), metadata={"format": "mlx"})
    except ImportError:
        weights_path = output_dir / "photon_l0_dflash4.pt"
        torch.save(tensors, weights_path)
    return weights_path


def load_drafter_checkpoint(drafter: PHOTONLevel0DFlashDrafter, directory: Path, device: torch.device) -> None:
    st_path = directory / "model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file

        state = load_file(str(st_path), device=str(device))
        drafter.load_state_dict(state, strict=True)
        return
    pt_path = directory / "photon_l0_dflash4.pt"
    drafter.load_state_dict(torch.load(pt_path, map_location=device, weights_only=True), strict=True)


def push_sidecar_to_hub(output_dir: Path, repo_id: str, subdir: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(output_dir),
        path_in_repo=subdir.strip("/"),
        commit_message=f"feat(photon): upload L0 DFlash-4 drafter sidecar ({subdir})",
    )


def resolve_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def token_stream(
    tokenizer: Any,
    dataset_name: str,
    dataset_config: Optional[str],
    seq_len: int,
    skip_tokens: int,
) -> Iterator[list[int]]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, dataset_config or None, split="train", streaming=True)
    buf: list[int] = []
    skipped = 0
    for row in ds:
        text = row.get("text") or row.get("content") or ""
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        if skipped < skip_tokens:
            rem = skip_tokens - skipped
            if len(ids) <= rem:
                skipped += len(ids)
                continue
            ids = ids[rem:]
            skipped = skip_tokens
        buf.extend(ids)
        while len(buf) >= seq_len:
            yield buf[:seq_len]
            buf = buf[seq_len:]


def run_dry_run(args: argparse.Namespace) -> dict[str, object]:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    vocab_size = 256
    head_dim = args.head_dim if args.head_dim > 0 else max(2, args.hidden_dim // args.num_heads)
    inter_dim = args.intermediate_dim if args.intermediate_dim > 0 else args.hidden_dim * 2
    cfg = PHOTONL0DFlashConfig(
        hidden_dim=args.hidden_dim,
        chunk_factor=args.chunk_factor,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=head_dim,
        intermediate_dim=inter_dim,
        rms_norm_eps=args.rms_norm_eps,
        rope_theta=args.rope_theta,
        qk_norm=args.qk_norm,
        use_gelu_tanh=args.use_gelu_tanh,
    ).validate()
    teacher = FrozenPHOTONTeacherStub(vocab_size=vocab_size, hidden_dim=cfg.hidden_dim, chunk_factor=cfg.chunk_factor).to(device)
    freeze_teacher(teacher)
    drafter = PHOTONLevel0DFlashDrafter(cfg).to(device)
    assert sum(p.numel() for p in teacher.parameters() if p.requires_grad) == 0
    assert all(vocab_size not in p.shape for p in drafter.parameters())
    optimizer = torch.optim.AdamW(drafter.parameters(), lr=args.lr)
    batch_tokens = torch.randint(0, vocab_size, (args.batch_size, cfg.chunk_factor), device=device)
    losses: list[float] = []
    last_metrics: dict[str, float] = {}
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            z_1, prefix_emb, teacher_hidden, target_tokens = teacher.extract_chunk_targets(batch_tokens, anchored=True)
        draft_hidden = drafter(active_latent=z_1, prefix_embeddings=prefix_emb, draft_count=target_tokens.shape[1])
        last_metrics = chunked_distill_backward(
            teacher=teacher,
            draft_hidden=draft_hidden,
            teacher_hidden=teacher_hidden,
            target_tokens=target_tokens,
            temperature=args.temperature,
            kl_weight=args.kl_weight,
            ce_weight=args.ce_weight,
            loss_chunk_tokens=args.loss_chunk_tokens,
        )
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        optimizer.step()
        assert math.isfinite(last_metrics["loss"])
        losses.append(last_metrics["loss"])
    assert all(p.grad is None for p in teacher.parameters())
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(args.output_dir) if args.output_dir else Path(tmpdir)
        weights_path = export_drafter_checkpoint(drafter, out_dir, save_dtype=torch.float32)
        reloaded = PHOTONLevel0DFlashDrafter(cfg).to(device)
        load_drafter_checkpoint(reloaded, out_dir, device)
    return {
        "ok": True,
        "device": str(device),
        "weights_file": weights_path.name,
        "teacher_trainable_params": 0,
        "drafter_params": sum(p.numel() for p in drafter.parameters()),
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
        "top1_agree": round(last_metrics.get("top1_agree", 0.0), 4),
        "chunk_factor": cfg.chunk_factor,
        "num_layers": cfg.num_layers,
    }


def make_optimizer(params: Any, name: str, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    if name == "adamw_8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except ImportError:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def run_distillation(args: argparse.Namespace) -> dict[str, object]:
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    save_dtype = resolve_dtype(args.save_dtype)

    teacher = FrozenPHOTONCheckpointTeacher.from_pretrained(args.teacher_model, device=device, dtype=compute_dtype)
    inter_override = args.intermediate_dim if args.intermediate_dim > 0 else None
    cfg = PHOTONL0DFlashConfig.from_photon_config(
        teacher.cfg,
        num_layers=args.num_layers,
        intermediate_dim=inter_override,
    )
    drafter = PHOTONLevel0DFlashDrafter(cfg).to(device=device, dtype=compute_dtype)
    if args.resume:
        load_drafter_checkpoint(drafter, Path(args.resume), device)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, token=os.environ.get("HF_TOKEN"))
    optimizer = make_optimizer(drafter.parameters(), args.optimizer, args.lr, args.weight_decay)
    out_dir = Path(args.output_dir or "photon_l0_draft")
    seq_len = max(teacher.compression_ratio, (args.seq_len // teacher.compression_ratio) * teacher.compression_ratio)
    stream = token_stream(tokenizer, args.dataset, args.dataset_config, seq_len, args.dataset_skip_tokens)

    drafter_params = sum(p.numel() for p in drafter.parameters())
    print(json.dumps({
        "event": "start",
        "teacher": args.teacher_model,
        "device": str(device),
        "drafter_params": drafter_params,
        "sparse_copy_bypass": teacher.sparse_copy_bypass is not None,
        "config": asdict(cfg),
    }), flush=True)

    started = time.perf_counter()
    tokens_seen = 0
    last_metrics: dict[str, float] = {}
    for step in range(1, args.steps + 1):
        lr_scale = (
            step / float(max(1, args.warmup_steps))
            if step <= args.warmup_steps
            else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))))
        )
        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_scale

        optimizer.zero_grad(set_to_none=True)
        accum_metrics = {"loss": 0.0, "kl_loss": 0.0, "ce_loss": 0.0, "top1_agree": 0.0, "chunk_all_agree": 0.0}
        for micro in range(args.grad_accum):
            batch_list = [next(stream) for _ in range(args.batch_size)]
            batch_tokens = torch.tensor(batch_list, dtype=torch.long, device=device)
            tokens_seen += int(batch_tokens.numel())
            anchored = (args.unanchored_prob <= 0.0) or (((step * args.grad_accum + micro) % 100) / 100.0 >= args.unanchored_prob)
            with torch.no_grad():
                z_1, prefix_emb, teacher_hidden, target_tokens = teacher.extract_chunk_targets(batch_tokens, anchored=anchored)
            draft_hidden = drafter(active_latent=z_1, prefix_embeddings=prefix_emb, draft_count=target_tokens.shape[1])
            m = chunked_distill_backward(
                teacher=teacher,
                draft_hidden=draft_hidden,
                teacher_hidden=teacher_hidden,
                target_tokens=target_tokens,
                temperature=args.temperature,
                kl_weight=args.kl_weight,
                ce_weight=args.ce_weight,
                loss_chunk_tokens=args.loss_chunk_tokens,
                loss_scale=1.0 / float(args.grad_accum),
            )
            for k in accum_metrics:
                accum_metrics[k] += m[k] / float(args.grad_accum)
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        optimizer.step()
        last_metrics = accum_metrics

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = max(1e-6, time.perf_counter() - started)
            peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            print(json.dumps({
                "step": step,
                "loss": round(last_metrics["loss"], 4),
                "kl": round(last_metrics["kl_loss"], 4),
                "ce": round(last_metrics["ce_loss"], 4),
                "top1_agree": round(last_metrics["top1_agree"], 4),
                "chunk_all_agree": round(last_metrics["chunk_all_agree"], 4),
                "lr": round(args.lr * lr_scale, 7),
                "tok_per_s": round(tokens_seen / elapsed, 1),
                "peak_vram_gb": round(peak_gb, 2),
                "tokens_seen": tokens_seen,
            }), flush=True)
        if args.save_every > 0 and step % args.save_every == 0:
            export_drafter_checkpoint(drafter, out_dir, save_dtype=save_dtype)
            if args.push_to_hub and args.push_every > 0 and step % args.push_every == 0:
                push_sidecar_to_hub(out_dir, args.push_to_hub, args.hub_subdir)

    weights_path = export_drafter_checkpoint(drafter, out_dir, save_dtype=save_dtype)
    if args.push_to_hub:
        push_sidecar_to_hub(out_dir, args.push_to_hub, args.hub_subdir)
    return {
        "ok": True,
        "output_dir": str(out_dir),
        "weights_file": weights_path.name,
        "drafter_params": drafter_params,
        "tokens_seen": tokens_seen,
        "final_loss": round(last_metrics.get("loss", 0.0), 4),
        "final_top1_agree": round(last_metrics.get("top1_agree", 0.0), 4),
        "final_chunk_all_agree": round(last_metrics.get("chunk_all_agree", 0.0), 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Distill a frozen PHOTONForCausalLM into a 1-2 layer L0 DFlash-4 drafter")
    parser.add_argument("--dry-run", action="store_true", help="Run fast synthetic self-test")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--teacher-model", type=str, default="", help="HF repo ID or local PHOTON checkpoint directory")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--chunk-factor", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=0)
    parser.add_argument("--intermediate-dim", type=int, default=0)
    parser.add_argument("--rms-norm-eps", type=float, default=1e-5)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--use-gelu-tanh", action="store_true")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=["adamw_8bit", "adamw"], default="adamw_8bit")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--unanchored-prob", type=float, default=0.15)
    parser.add_argument("--loss-chunk-tokens", type=int, default=256)
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset-config", type=str, default="sample-10BT")
    parser.add_argument("--dataset-skip-tokens", type=int, default=0)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--save-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--push-to-hub", type=str, default="")
    parser.add_argument("--hub-subdir", type=str, default="photon_l0_draft")
    parser.add_argument("--push-every", type=int, default=250)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.dry_run:
        summary = run_dry_run(args)
        print(json.dumps(summary))
        return 0
    if not args.teacher_model:
        raise SystemExit("Pass --teacher-model <hf_repo_or_local_dir> for real distillation, or --dry-run for local self-test.")
    summary = run_distillation(args)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
