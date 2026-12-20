#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

SUPPORTED_MODEL_TYPES = ("matformer", "elastic", "matryoshka", "hourglass_matryoshka")
SUPPORTED_ARCHITECTURES = ("MatFormerForCausalLM", "ElasticForCausalLM")


@dataclass(frozen=True)
class MatFormerSlice:
    width: int
    heads: int
    kv_heads: int
    intermediate_width: int
    depth: int


@dataclass(frozen=True)
class GranularitySpec:
    label: str
    width_ratio: float
    ffn_ratio: float
    depth_ratio: float
    is_custom: bool = False


def parse_granularity(raw: str) -> GranularitySpec:
    trimmed = raw.strip()
    if not trimmed:
        raise ValueError("Granularity cannot be empty.")
    lower = trimmed.lower()
    presets = {
        "s": GranularitySpec("S", 0.25, 0.25, 0.25),
        "small": GranularitySpec("S", 0.25, 0.25, 0.25),
        "m": GranularitySpec("M", 0.5, 0.5, 0.5),
        "medium": GranularitySpec("M", 0.5, 0.5, 0.5),
        "med": GranularitySpec("M", 0.5, 0.5, 0.5),
        "l": GranularitySpec("L", 1.0, 1.0, 1.0),
        "large": GranularitySpec("L", 1.0, 1.0, 1.0),
        "xl": GranularitySpec("XL", 1.0, 1.0, 1.0),
        "extralarge": GranularitySpec("XL", 1.0, 1.0, 1.0),
        "extra_large": GranularitySpec("XL", 1.0, 1.0, 1.0),
        "extra-large": GranularitySpec("XL", 1.0, 1.0, 1.0),
    }
    if lower in presets:
        return presets[lower]
    payload = trimmed[7:] if lower.startswith("custom:") else trimmed
    parts = [p.strip() for p in payload.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Unsupported MatFormer granularity '{raw}'.")
    w, f, d = (float(p) for p in parts)
    for val in (w, f, d):
        if not math.isfinite(val) or val <= 0.0 or val > 1.0:
            raise ValueError(f"Custom MatFormer ratios must be in (0, 1], got {(w, f, d)}.")
    return GranularitySpec(f"custom:{w:.3f},{f:.3f},{d:.3f}", w, f, d, is_custom=True)


def _align_down(target: int, step: int, minimum: int, maximum: int) -> int:
    safe_step = max(1, step)
    clamped = max(minimum, min(maximum, target))
    aligned = (clamped // safe_step) * safe_step
    if aligned >= minimum:
        return aligned
    ceiling = ((minimum + safe_step - 1) // safe_step) * safe_step
    return min(maximum, ceiling)


def _ratios_for_config(config: Mapping[str, Any], spec: GranularitySpec) -> tuple[float, float, float]:
    if spec.is_custom:
        return (spec.width_ratio, spec.ffn_ratio, spec.depth_ratio)
    factors = config.get("matformer_factors")
    if not factors:
        return (spec.width_ratio, spec.ffn_ratio, spec.depth_ratio)
    normalized = sorted([(1.0 / float(v) if float(v) > 1.0 else float(v)) for v in factors], reverse=True)
    if len(normalized) >= 4:
        index_map = {"XL": 0, "L": 1, "M": 2, "S": 3}
    else:
        index_map = {"XL": 0, "L": 0, "M": min(1, len(normalized) - 1), "S": len(normalized) - 1}
    ratio = normalized[index_map[spec.label]]
    return (ratio, ratio, ratio)


def resolve_matformer_slice(
    config: Mapping[str, Any],
    granularity: str | GranularitySpec,
    group_size: int = 0,
) -> MatFormerSlice:
    spec = parse_granularity(granularity) if isinstance(granularity, str) else granularity
    if group_size < 0:
        raise ValueError(f"group_size must be >= 0, got {group_size}.")
    hidden = int(config["hidden_size"])
    heads_full = int(config["num_attention_heads"])
    kv_full = int(config.get("num_key_value_heads", heads_full))
    head_dim = int(config.get("head_dim") or (hidden // heads_full))
    inter_full = int(config["intermediate_size"])
    layers_full = int(config["num_hidden_layers"])
    if group_size > 0:
        q_full = heads_full * head_dim
        if hidden % group_size != 0 or inter_full % group_size != 0 or q_full % group_size != 0:
            raise ValueError("Model dimensions must be divisible by group_size.")

    w_ratio, f_ratio, d_ratio = _ratios_for_config(config, spec)
    w_align = math.lcm(head_dim, group_size) if group_size > 0 else head_dim
    h_align = max(1, group_size // math.gcd(head_dim, group_size)) if group_size > 0 else 1
    f_align = group_size if group_size > 0 else 1

    width = _align_down(round(hidden * w_ratio), w_align, min(w_align, hidden), hidden)
    heads = _align_down(round(heads_full * w_ratio), h_align, min(h_align, heads_full), heads_full)
    kv_heads = max(1, min(kv_full, heads, round(kv_full * w_ratio)))
    while kv_heads > 1 and heads % kv_heads != 0:
        kv_heads -= 1
    intermediate = _align_down(round(inter_full * f_ratio), f_align, min(f_align, inter_full), inter_full)
    depth = max(1, min(layers_full, round(layers_full * d_ratio)))
    return MatFormerSlice(width=width, heads=heads, kv_heads=kv_heads, intermediate_width=intermediate, depth=depth)


def extract_submodel_config(
    config: Mapping[str, Any],
    granularity: str | GranularitySpec,
    group_size: int = 0,
) -> tuple[dict[str, Any], MatFormerSlice]:
    sl = resolve_matformer_slice(config, granularity, group_size=group_size)
    head_dim = int(config.get("head_dim") or (int(config["hidden_size"]) // int(config["num_attention_heads"])))
    sub = dict(config)
    sub["hidden_size"] = sl.width
    sub["num_hidden_layers"] = sl.depth
    sub["intermediate_size"] = sl.intermediate_width
    sub["num_attention_heads"] = sl.heads
    sub["num_key_value_heads"] = sl.kv_heads
    sub["head_dim"] = head_dim
    sub.pop("matformer_factors", None)
    sub.pop("granularity", None)
    return sub, sl


def _parse_layer_index(key: str) -> int | None:
    marker = "layers."
    idx = key.find(marker)
    if idx < 0:
        return None
    rest = key[idx + len(marker) :]
    dot = rest.find(".")
    if dot <= 0:
        return None
    head = rest[:dot]
    return int(head) if head.isdigit() else None


def slice_weight_tensor_2d_or_1d(tensor: Any, out_dim: int | None, in_dim: int | None) -> Any:
    if isinstance(tensor, list):
        if out_dim is not None and in_dim is not None:
            return [row[:in_dim] for row in tensor[:out_dim]]
        if out_dim is not None:
            return tensor[:out_dim]
        if in_dim is not None:
            return tensor[:in_dim]
        return list(tensor)
    if out_dim is not None and in_dim is not None:
        return tensor[:out_dim, :in_dim].clone() if hasattr(tensor, "clone") else tensor[:out_dim, :in_dim]
    if out_dim is not None:
        return tensor[:out_dim].clone() if hasattr(tensor, "clone") else tensor[:out_dim]
    if in_dim is not None:
        return tensor[:in_dim].clone() if hasattr(tensor, "clone") else tensor[:in_dim]
    return tensor.clone() if hasattr(tensor, "clone") else tensor


def slice_state_dict(
    weights: Mapping[str, Any],
    config: Mapping[str, Any],
    granularity: str | GranularitySpec,
    group_size: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sub_config, sl = extract_submodel_config(config, granularity, group_size=group_size)
    head_dim = int(sub_config["head_dim"])
    q_out = sl.heads * head_dim
    kv_out = sl.kv_heads * head_dim
    vocab = int(config["vocab_size"])
    out: dict[str, Any] = {}

    for key, tensor in weights.items():
        layer_idx = _parse_layer_index(key)
        if layer_idx is not None and layer_idx >= sl.depth:
            continue
        if key in ("model.embed_tokens.weight", "embed_tokens.weight", "lm_head.weight"):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, vocab, sl.width)
        elif key in ("model.norm.weight", "norm.weight") or key.endswith(
            (".input_layernorm.weight", ".post_attention_layernorm.weight")
        ):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, sl.width, None)
        elif key.endswith(".self_attn.q_proj.weight"):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, q_out, sl.width)
        elif key.endswith(".self_attn.q_proj.bias"):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, q_out, None)
        elif key.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, kv_out, sl.width)
        elif key.endswith((".self_attn.k_proj.bias", ".self_attn.v_proj.bias")):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, kv_out, None)
        elif key.endswith(".self_attn.o_proj.weight"):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, sl.width, q_out)
        elif key.endswith(".self_attn.o_proj.bias"):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, sl.width, None)
        elif key.endswith((".gate_proj.weight", ".up_proj.weight")):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, sl.intermediate_width, sl.width)
        elif key.endswith((".gate_proj.bias", ".up_proj.bias")):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, sl.intermediate_width, None)
        elif key.endswith(".down_proj.weight"):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, sl.width, sl.intermediate_width)
        elif key.endswith(".down_proj.bias"):
            out[key] = slice_weight_tensor_2d_or_1d(tensor, sl.width, None)
        else:
            out[key] = slice_weight_tensor_2d_or_1d(tensor, None, None)
    return out, sub_config


def pure_python_nested_loss(
    logits_by_granularity: Mapping[str, Sequence[Sequence[float]]],
    targets: Sequence[int],
    self_distill_weight: float = 0.25,
    temperature: float = 1.0,
) -> dict[str, Any]:
    if not logits_by_granularity:
        raise ValueError("logits_by_granularity cannot be empty.")
    labels = list(logits_by_granularity.keys())
    weight = 1.0 / len(labels)

    def log_softmax_row(row: Sequence[float], temp: float) -> list[float]:
        scaled = [v / temp for v in row]
        m = max(scaled)
        lse = m + math.log(sum(math.exp(v - m) for v in scaled))
        return [v - lse for v in scaled]

    teacher_rows = [log_softmax_row(r, temperature) for r in logits_by_granularity[labels[0]]]
    total = 0.0
    ce_map: dict[str, float] = {}
    kl_map: dict[str, float] = {}

    for idx, label in enumerate(labels):
        rows = logits_by_granularity[label]
        ce_vals = []
        kl_vals = []
        for pos, row in enumerate(rows):
            lp = log_softmax_row(row, 1.0)
            ce_vals.append(-lp[targets[pos]])
            if idx > 0 and self_distill_weight > 0.0:
                sp = log_softmax_row(row, temperature)
                tp = teacher_rows[pos]
                kl = sum(math.exp(t_v) * (t_v - s_v) for t_v, s_v in zip(tp, sp)) * (temperature * temperature)
                kl_vals.append(kl)
        ce_mean = sum(ce_vals) / max(1, len(ce_vals))
        kl_mean = sum(kl_vals) / max(1, len(kl_vals)) if kl_vals else 0.0
        ce_map[label] = ce_mean
        kl_map[label] = kl_mean
        total += weight * ce_mean
        if idx > 0 and self_distill_weight > 0.0:
            total += self_distill_weight * weight * kl_mean

    return {"total_loss": total, "ce_loss": ce_map, "distill_loss": kl_map}


def build_torch_nested_trainer(config: Mapping[str, Any], device: str = "cpu") -> Any:
    if torch is None or nn is None or F is None:
        raise RuntimeError("PyTorch is required for Torch nested training.")

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor, width: int) -> torch.Tensor:
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * rms * self.weight[:width]

    class MatFormerLayer(nn.Module):
        def __init__(self, cfg: Mapping[str, Any]) -> None:
            super().__init__()
            h = int(cfg["hidden_size"])
            heads = int(cfg["num_attention_heads"])
            kv = int(cfg.get("num_key_value_heads", heads))
            h_dim = int(cfg.get("head_dim") or (h // heads))
            inter = int(cfg["intermediate_size"])
            eps = float(cfg.get("rms_norm_eps", 1e-5))
            self.head_dim = h_dim
            self.input_layernorm = RMSNorm(h, eps)
            self.post_attention_layernorm = RMSNorm(h, eps)
            self.q_proj = nn.Linear(h, heads * h_dim, bias=False)
            self.k_proj = nn.Linear(h, kv * h_dim, bias=False)
            self.v_proj = nn.Linear(h, kv * h_dim, bias=False)
            self.o_proj = nn.Linear(heads * h_dim, h, bias=False)
            self.gate_proj = nn.Linear(h, inter, bias=False)
            self.up_proj = nn.Linear(h, inter, bias=False)
            self.down_proj = nn.Linear(inter, h, bias=False)

        def forward(self, x: torch.Tensor, sl: MatFormerSlice) -> torch.Tensor:
            b, t, _ = x.shape
            n = self.input_layernorm(x, sl.width)
            q_out = sl.heads * self.head_dim
            kv_out = sl.kv_heads * self.head_dim
            q = F.linear(n, self.q_proj.weight[:q_out, : sl.width]).view(b, t, sl.heads, self.head_dim).transpose(1, 2)
            k = F.linear(n, self.k_proj.weight[:kv_out, : sl.width]).view(b, t, sl.kv_heads, self.head_dim).transpose(1, 2)
            v = F.linear(n, self.v_proj.weight[:kv_out, : sl.width]).view(b, t, sl.kv_heads, self.head_dim).transpose(1, 2)
            if sl.heads != sl.kv_heads:
                rep = sl.heads // sl.kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1)
            merged = attn.transpose(1, 2).contiguous().view(b, t, q_out)
            h = x + F.linear(merged, self.o_proj.weight[: sl.width, :q_out])
            m = self.post_attention_layernorm(h, sl.width)
            gate = F.silu(F.linear(m, self.gate_proj.weight[: sl.intermediate_width, : sl.width]))
            up = F.linear(m, self.up_proj.weight[: sl.intermediate_width, : sl.width])
            return h + F.linear(gate * up, self.down_proj.weight[: sl.width, : sl.intermediate_width])

    class MatFormerLM(nn.Module):
        def __init__(self, cfg: Mapping[str, Any]) -> None:
            super().__init__()
            self.cfg = dict(cfg)
            h = int(cfg["hidden_size"])
            v = int(cfg["vocab_size"])
            self.embed_tokens = nn.Embedding(v, h)
            self.layers = nn.ModuleList([MatFormerLayer(cfg) for _ in range(int(cfg["num_hidden_layers"]))])
            self.norm = RMSNorm(h, float(cfg.get("rms_norm_eps", 1e-5)))
            self.lm_head = nn.Linear(h, v, bias=False)

        def forward(self, tokens: torch.Tensor, sl: MatFormerSlice) -> torch.Tensor:
            h = F.embedding(tokens, self.embed_tokens.weight[:, : sl.width])
            for idx in range(sl.depth):
                h = self.layers[idx](h, sl)
            h = self.norm(h, sl.width)
            return F.linear(h, self.lm_head.weight[:, : sl.width])

    return MatFormerLM(config).to(device)


def run_torch_nested_training(
    config: Mapping[str, Any],
    granularities: Sequence[str],
    steps: int,
    self_distill_weight: float,
    distill_temperature: float,
    lr: float,
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> tuple[Any, list[dict[str, Any]]]:
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required to run nested training.")
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_torch_nested_trainer(config, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    slices = [(g, resolve_matformer_slice(config, g, group_size=0)) for g in granularities]
    weight = 1.0 / len(slices)
    vocab = int(config["vocab_size"])
    history: list[dict[str, Any]] = []

    for step_idx in range(steps):
        tokens = torch.randint(0, vocab, (batch_size, seq_len + 1), device=device)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        optimizer.zero_grad()
        total_loss = torch.zeros((), device=device)
        teacher_log_probs = None
        ce_metrics: dict[str, float] = {}
        kl_metrics: dict[str, float] = {}

        for idx, (label, sl) in enumerate(slices):
            logits = model(inputs, sl).float()
            ce = F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1))
            ce_metrics[label] = float(ce.item())
            total_loss = total_loss + weight * ce
            if idx == 0:
                teacher_log_probs = F.log_softmax(logits.detach() / distill_temperature, dim=-1)
                kl_metrics[label] = 0.0
            elif self_distill_weight > 0.0 and teacher_log_probs is not None:
                student_log_probs = F.log_softmax(logits / distill_temperature, dim=-1)
                kl = F.kl_div(student_log_probs, teacher_log_probs, log_target=True, reduction="batchmean")
                kl = kl / max(1, inputs.numel()) * (distill_temperature ** 2)
                kl_metrics[label] = float(kl.item())
                total_loss = total_loss + self_distill_weight * weight * kl
            else:
                kl_metrics[label] = 0.0

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(
            {"step": step_idx, "total_loss": float(total_loss.item()), "ce": ce_metrics, "kl": kl_metrics}
        )
    return model, history


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MatFormer nested self-distillation trainer & submodel slicer")
    parser.add_argument("--config", type=Path, default=None, help="Path to HF config.json")
    parser.add_argument("--granularities", type=str, default="L,M,S", help="Comma-separated granularities")
    parser.add_argument("--self-distill-weight", type=float, default=0.25)
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=0)
    parser.add_argument("--extract-granularity", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
    else:
        config = {
            "model_type": "matformer",
            "architectures": ["MatFormerForCausalLM"],
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "matformer_factors": [1, 2, 4],
        }

    if args.extract_granularity:
        sub_cfg, sl = extract_submodel_config(config, args.extract_granularity, group_size=args.group_size)
        payload = {"granularity": args.extract_granularity, "slice": sl.__dict__, "config": sub_cfg}
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "config.json").write_text(json.dumps(sub_cfg, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    granularities = [g.strip() for g in args.granularities.split(",") if g.strip()]
    _, history = run_torch_nested_training(
        config=config,
        granularities=granularities,
        steps=args.steps,
        self_distill_weight=args.self_distill_weight,
        distill_temperature=args.distill_temperature,
        lr=args.lr,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )
    print(json.dumps({"steps": len(history), "final": history[-1] if history else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
