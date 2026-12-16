#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Optional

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
        return self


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
        count = max(1, min(self.config.chunk_factor, draft_count or self.config.chunk_factor))
        context = self.latent_proj(self.latent_norm(active_latent))
        masks = self.mask_token_embed.expand(batch, count, -1) + self.slot_pos_embed[:, :count, :]
        prefix_len = prefix_embeddings.shape[1] if prefix_embeddings is not None else 0
        hidden = torch.cat([prefix_embeddings, masks], dim=1) if prefix_len > 0 else masks
        for layer in self.layers:
            hidden = layer(hidden, context=context)
        return self.norm(hidden[:, prefix_len:, :])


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
    def extract_chunk_targets(self, chunk_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        emb = self.decoder_embed_tokens(chunk_tokens)
        z_1 = self.l1_summary(emb.mean(dim=1, keepdim=True))
        dec_in = torch.cat([z_1, emb[:, :-1, :]], dim=1)
        hidden, _ = self.l0_decoder(dec_in)
        logits = self.lm_head(hidden)
        if chunk_tokens.shape[1] > 1:
            return z_1, emb[:, :1, :], logits[:, 1:, :], chunk_tokens[:, 1:]
        return z_1, None, logits, chunk_tokens

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)


def freeze_teacher(teacher: nn.Module) -> None:
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)


def distill_step(
    teacher: FrozenPHOTONTeacherStub,
    drafter: PHOTONLevel0DFlashDrafter,
    chunk_tokens: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    temperature: float,
    kl_weight: float,
    ce_weight: float,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        z_1, prefix_emb, teacher_logits, target_tokens = teacher.extract_chunk_targets(chunk_tokens)
    draft_count = target_tokens.shape[1]
    draft_hidden = drafter(active_latent=z_1, prefix_embeddings=prefix_emb, draft_count=draft_count)
    draft_logits = teacher.project_logits(draft_hidden)
    vocab = draft_logits.shape[-1]
    t_probs = F.softmax(teacher_logits.float().reshape(-1, vocab) / temperature, dim=-1)
    d_log_probs = F.log_softmax(draft_logits.float().reshape(-1, vocab) / temperature, dim=-1)
    kl_loss = F.kl_div(d_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)
    ce_loss = F.cross_entropy(draft_logits.float().reshape(-1, vocab), target_tokens.reshape(-1))
    loss = kl_weight * kl_loss + ce_weight * ce_loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
    optimizer.step()
    return {
        "loss": float(loss.item()),
        "kl_loss": float(kl_loss.item()),
        "ce_loss": float(ce_loss.item()),
    }


def run_dry_run(args: argparse.Namespace) -> dict[str, object]:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    vocab_size = 256
    cfg = PHOTONL0DFlashConfig(
        hidden_dim=args.hidden_dim,
        chunk_factor=args.chunk_factor,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.hidden_dim // args.num_heads,
        intermediate_dim=args.hidden_dim * 2,
    ).validate()
    teacher = FrozenPHOTONTeacherStub(vocab_size=vocab_size, hidden_dim=cfg.hidden_dim, chunk_factor=cfg.chunk_factor).to(device)
    freeze_teacher(teacher)
    drafter = PHOTONLevel0DFlashDrafter(cfg).to(device)
    assert sum(p.numel() for p in teacher.parameters() if p.requires_grad) == 0
    assert all(vocab_size not in p.shape for p in drafter.parameters())
    optimizer = torch.optim.AdamW(drafter.parameters(), lr=args.lr)
    batch_tokens = torch.randint(0, vocab_size, (args.batch_size, cfg.chunk_factor), device=device)
    losses: list[float] = []
    for _ in range(args.steps):
        metrics = distill_step(
            teacher=teacher,
            drafter=drafter,
            chunk_tokens=batch_tokens,
            optimizer=optimizer,
            temperature=args.temperature,
            kl_weight=args.kl_weight,
            ce_weight=args.ce_weight,
        )
        assert math.isfinite(metrics["loss"])
        losses.append(metrics["loss"])
    assert all(p.grad is None for p in teacher.parameters())
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(args.output_dir) if args.output_dir else Path(tmpdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "photon_l0_dflash4.pt"
        cfg_path = out_dir / "photon_l0_dflash4_config.json"
        torch.save(drafter.state_dict(), ckpt_path)
        cfg_path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        reloaded = PHOTONLevel0DFlashDrafter(cfg).to(device)
        reloaded.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return {
        "ok": True,
        "device": str(device),
        "teacher_trainable_params": 0,
        "drafter_params": sum(p.numel() for p in drafter.parameters()),
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
        "chunk_factor": cfg.chunk_factor,
        "num_layers": cfg.num_layers,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Distill a frozen PHOTONForCausalLM into a 1-2 layer L0 DFlash-4 drafter")
    parser.add_argument("--dry-run", action="store_true", help="Run fast synthetic self-test")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--chunk-factor", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--output-dir", type=str, default="")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.dry_run:
        summary = run_dry_run(args)
        print(json.dumps(summary))
        return 0
    raise SystemExit("Real teacher checkpoint distillation is orchestrated via the Colab trainer; pass --dry-run for local self-test.")


if __name__ == "__main__":
    raise SystemExit(main())
