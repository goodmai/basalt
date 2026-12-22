#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    from safetensors.numpy import save_file as save_safetensors_numpy

    HAS_SAFETENSORS = True
except ImportError:
    save_safetensors_numpy = None  # type: ignore[assignment]
    HAS_SAFETENSORS = False

BOS_BYTE_ID = 254
EOS_BYTE_ID = 255
PROTECTED_WEIGHT_TOKENS: tuple[str, ...] = (
    "routing_module.",
    "routing_module",
    "q_proj_layer",
    "k_proj_layer",
    "residual_proj",
    "in_proj_ba",
    "dt_proj",
)


@dataclass(frozen=True, slots=True)
class HNetTrainConfig:
    model_type: str = "hnet"
    stages: int = 1
    d_model: tuple[int, ...] = (512, 1024)
    d_intermediate: tuple[int, ...] = (1024, 2048)
    arch_layout: tuple[str, ...] = ("m4", "T12", "m4")
    num_heads: tuple[int, ...] = (8, 16)
    num_key_value_heads: tuple[int, ...] = (8, 16)
    target_ratios: tuple[float, ...] = (4.0,)
    vocab_size: int = 256
    is_byte_level: bool = True
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    modality: str = "text_1d"
    ratio_loss_weight: float = 0.03
    protected_weight_substrings: tuple[str, ...] = (
        "routing_module",
        "residual_proj",
        "in_proj_ba",
        "dt_proj",
    )
    tie_word_embeddings: bool = False
    d_conv: int = 4
    lr: float = 3e-4
    batch_size: int = 4
    seq_len: int = 512
    steps: int = 100
    teacher_cache_repo: str = "goodmai/gemma-4-photon-teacher-cache"

    def validate(self) -> "HNetTrainConfig":
        if self.stages not in (1, 2):
            raise ValueError(f"stages must be 1 or 2, got {self.stages}")
        expected = self.stages + 1
        for name, arr in (
            ("d_model", self.d_model),
            ("num_heads", self.num_heads),
            ("num_key_value_heads", self.num_key_value_heads),
        ):
            if len(arr) != expected or any(type(v) is not int or v <= 0 for v in arr):
                raise ValueError(f"{name} must have {expected} positive ints")
        for dim, heads, kv in zip(self.d_model, self.num_heads, self.num_key_value_heads):
            if heads % kv or dim % heads or (dim // heads) % 2:
                raise ValueError("invalid attention head dimensions")
        if len(self.d_intermediate) != expected or any(
            type(v) is not int or not 0 <= v <= 2_147_483_647 for v in self.d_intermediate
        ):
            raise ValueError(f"d_intermediate must have {expected} nonnegative Int32 values")
        if type(self.tie_word_embeddings) is not bool or type(self.d_conv) is not int or not 1 <= self.d_conv <= 1024:
            raise ValueError("expected boolean tie_embeddings and integer d_conv in 1...1024")
        if len(self.arch_layout) not in (expected, 2 * self.stages + 1):
            raise ValueError("invalid arch_layout length")
        for index, token in enumerate(self.arch_layout):
            depth = min(index, 2 * self.stages - index)
            if self.d_intermediate[depth] == 0 and not re.fullmatch(r"(?:m(?:0*[1-9][0-9]*)?)+", token.strip()):
                raise ValueError(f"zero d_intermediate at depth {depth} requires only lowercase m blocks")
        if len(self.target_ratios) != self.stages:
            raise ValueError(f"target_ratios must have length {self.stages}")
        for ratio in self.target_ratios:
            if type(ratio) not in (float, int) or not 1.0 < ratio <= sys.float_info.max:
                raise ValueError(f"target_ratio must be finite and > 1.0, got {ratio}")
        if type(self.is_byte_level) is not bool or type(self.vocab_size) is not int:
            raise ValueError("expected boolean is_byte_level and integer vocab_size")
        if self.modality not in ("text_1d", "image_2d", "video_3d"):
            raise ValueError("invalid modality")
        for value in (self.rms_norm_eps, self.rope_theta, self.ratio_loss_weight):
            if type(value) not in (float, int) or not 0 <= value <= sys.float_info.max:
                raise ValueError("expected finite nonnegative model scalars")
        float_limit = float(np.finfo(np.float32).max)
        if not 0 < self.rms_norm_eps <= float_limit or not 0 < self.rope_theta <= float_limit:
            raise ValueError("expected positive finite Float32 scales")
        if self.vocab_size <= 0 or (self.is_byte_level and self.vocab_size < 256):
            raise ValueError(f"invalid vocab_size={self.vocab_size} for is_byte_level={self.is_byte_level}")
        return self

    def to_basalt_config(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "stages": self.stages,
            "d_model": list(self.d_model),
            "d_intermediate": list(self.d_intermediate),
            "arch_layout": list(self.arch_layout),
            "num_heads": list(self.num_heads),
            "num_key_value_heads": list(self.num_key_value_heads),
            "target_ratios": list(self.target_ratios),
            "vocab_size": self.vocab_size,
            "is_byte_level": self.is_byte_level,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "modality": self.modality,
            "ratio_loss_weight": self.ratio_loss_weight,
            "protected_weight_substrings": list(self.protected_weight_substrings),
            "tie_word_embeddings": self.tie_word_embeddings,
            "d_conv": self.d_conv,
        }


def encode_utf8_bytes(
    text: str,
    *,
    add_bos: bool = True,
    add_eos: bool = False,
    bos_id: int = BOS_BYTE_ID,
    eos_id: int = EOS_BYTE_ID,
) -> list[int]:
    ids: list[int] = []
    if add_bos:
        ids.append(bos_id)
    ids.extend(text.encode("utf-8"))
    if add_eos:
        ids.append(eos_id)
    return ids


def decode_utf8_bytes(
    ids: Sequence[int],
    *,
    skip_special: bool = True,
    bos_id: int = BOS_BYTE_ID,
    eos_id: int = EOS_BYTE_ID,
) -> str:
    raw = bytearray()
    for token_id in ids:
        if skip_special and token_id in (bos_id, eos_id):
            continue
        if 0 <= token_id <= 255:
            raw.append(token_id)
    return bytes(raw).decode("utf-8", errors="replace")


def compute_boundary_decision(
    cosine_sims: Sequence[float],
    *,
    force_first_boundary: bool = True,
) -> tuple[list[float], list[bool]]:
    probs: list[float] = []
    mask: list[bool] = []
    for idx, raw in enumerate(cosine_sims):
        if idx == 0 and force_first_boundary:
            p = 1.0
        else:
            clamped = max(-1.0, min(1.0, raw)) if math.isfinite(raw) else -1.0
            p = max(0.0, min(1.0, 0.5 * (1.0 - clamped)))
        probs.append(p)
        mask.append(p >= 0.5)
    return probs, mask


def compute_ratio_loss(
    probabilities: Sequence[float],
    hard_mask: Sequence[bool],
    target_ratio: float,
) -> float:
    if not probabilities or len(probabilities) != len(hard_mask):
        return 0.0
    if not math.isfinite(target_ratio) or target_ratio <= 1.0:
        return 0.0
    n = float(target_ratio)
    f = sum(1.0 for b in hard_mask if b) / float(len(hard_mask))
    g = sum(float(p) for p in probabilities) / float(len(probabilities))
    return (n / (n - 1.0)) * ((n - 1.0) * f * g + (1.0 - f) * (1.0 - g))


def is_protected_hnet_weight_key(key: str) -> bool:
    lower = key.lower()
    return any(tok in lower for tok in PROTECTED_WEIGHT_TOKENS)


def flatten_arch_layout(raw_layout: Any) -> list[str]:
    if isinstance(raw_layout, str):
        return [raw_layout]
    if isinstance(raw_layout, (list, tuple)):
        out: list[str] = []
        for item in raw_layout:
            out.extend(flatten_arch_layout(item))
        return out
    raise ValueError(f"Unsupported arch_layout element: {raw_layout!r}")


_SSM_LEAF_MAP: dict[str, str] = {
    "mixer.in_proj.weight": "in_proj.weight",
    "mixer.conv1d.weight": "conv_weight",
    "mixer.conv1d.bias": "conv_bias",
    "mixer.dt_proj.weight": "dt_proj.weight",
    "mixer.dt_proj.bias": "dt_proj.bias",
    "mixer.dt_bias": "dt_proj.bias",
    "mixer.in_proj_ba.weight": "in_proj_ba.weight",
    "mixer.A_log": "A_log",
    "mixer.D": "D",
}

_ATTN_LEAF_MAP: dict[str, str] = {
    "input_layernorm.weight": "input_layernorm.weight",
    "norm2.weight": "post_attention_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    "mixer.q_proj.weight": "q_proj.weight",
    "self_attn.q_proj.weight": "q_proj.weight",
    "mixer.k_proj.weight": "k_proj.weight",
    "self_attn.k_proj.weight": "k_proj.weight",
    "mixer.v_proj.weight": "v_proj.weight",
    "self_attn.v_proj.weight": "v_proj.weight",
    "mixer.o_proj.weight": "o_proj.weight",
    "self_attn.o_proj.weight": "o_proj.weight",
    "self_attn.out_proj.weight": "o_proj.weight",
    "mlp.fc1.weight": "gate_proj.weight",
    "mlp.gate_proj.weight": "gate_proj.weight",
    "mlp.fc3.weight": "up_proj.weight",
    "mlp.up_proj.weight": "up_proj.weight",
    "mlp.fc2.weight": "down_proj.weight",
    "mlp.down_proj.weight": "down_proj.weight",
}


def _map_layer_key(prefix: str, layer_subkey: str, default_ssm: bool) -> str | None:
    parts = layer_subkey.split(".", 2)
    if len(parts) != 3 or parts[0] != "layers" or not parts[1].isascii() or not parts[1].isdecimal():
        return None
    _, idx, leaf = parts
    layer_base = f"{prefix}layers.{idx}."
    if leaf == "mixer.out_proj.weight":
        return layer_base + ("ssm.out_proj.weight" if default_ssm else "attn.o_proj.weight")
    if leaf in ("norm1.weight", "norm.weight"):
        return layer_base + ("ssm.norm.weight" if default_ssm else "attn.input_layernorm.weight")
    if leaf in _SSM_LEAF_MAP:
        return layer_base + "ssm." + _SSM_LEAF_MAP[leaf]
    if leaf in _ATTN_LEAF_MAP:
        return layer_base + "attn." + _ATTN_LEAF_MAP[leaf]
    return None


def _is_rotary_table(key: str) -> bool:
    return key in ("rotary_emb.inv_freq", "freqs_cis") or key.endswith((".rotary_emb.inv_freq", ".freqs_cis"))


def map_cartesia_pt_key(key: str) -> str | None:
    if _is_rotary_table(key):
        return None
    if key in ("embeddings.weight", "backbone.embeddings.weight"):
        return "embeddings.weight"
    if key == "lm_head.weight":
        return "lm_head.weight"
    if key in ("norm_f.weight", "backbone.norm_f.weight"):
        return "norm_f.weight"
    if not key.startswith("backbone."):
        return None
    rest = key[len("backbone.") :]
    depth = 0
    while rest.startswith("main_network."):
        rest = rest[len("main_network.") :]
        depth += 1
    if rest.startswith("layers."):
        return _map_layer_key("trunk.", rest, default_ssm=False)
    if rest == "norm_f.weight":
        return "norm_f.weight"
    stage_prefix = f"stages.{depth}."
    if rest in ("routing_module.q_proj_layer.weight", "routing_module.k_proj_layer.weight", "pad_dimension"):
        return stage_prefix + rest
    if rest == "residual_proj.weight":
        return stage_prefix + "dechunk." + rest
    if rest.startswith("encoder.layers."):
        return _map_layer_key(stage_prefix + "encoder.", rest[len("encoder.") :], default_ssm=True)
    if rest.startswith("decoder.layers."):
        return _map_layer_key(stage_prefix + "decoder.", rest[len("decoder.") :], default_ssm=True)
    return None


def _first_present(*values: Any) -> Any:
    return next(value for value in values if value is not None)


def _head_counts(depths: int, defaults: list[int], *sources: Any) -> list[int]:
    raw = _first_present(*sources, defaults)
    if type(raw) is int:
        return [raw] * depths
    if not isinstance(raw, (list, tuple)):
        raise ValueError("expected a head count or a list of head counts")
    return list(raw)


def build_basalt_hnet_config(raw_config: Mapping[str, Any]) -> dict[str, Any]:
    dims = raw_config.get("d_model")
    if dims is not None and not isinstance(dims, (list, tuple)):
        raise ValueError("d_model must be an array")
    stages = _first_present(raw_config.get("stages"), max(1, len(dims) - 1) if dims is not None else 1)
    if type(stages) is not int or stages not in (1, 2):
        raise ValueError("stages must be 1 or 2")
    d_model = _first_present(dims, [512, 1024, 1536][:stages + 1])
    if len(d_model) != stages + 1 or any(type(d) is not int or not 0 < d <= 2_147_483_647 for d in d_model):
        raise ValueError("d_model must contain one positive Int32 per depth")
    d_inter = _first_present(raw_config.get("d_intermediate"), [d * 2 for d in d_model])
    if not isinstance(d_inter, (list, tuple)):
        raise ValueError("d_intermediate must be an array")
    default_layout = ["m4"] * stages + ["T12"] + ["m4"] * stages
    arch_layout = flatten_arch_layout(_first_present(raw_config.get("arch_layout"), default_layout))
    attention = raw_config.get("attn_cfg")
    ssm = raw_config.get("ssm_cfg")
    attn_cfg = {} if attention is None else attention
    ssm_cfg = {} if ssm is None else ssm
    if not isinstance(attn_cfg, Mapping) or not isinstance(ssm_cfg, Mapping):
        raise ValueError("attn_cfg and ssm_cfg must be objects")
    default_heads = [max(1, d // 64) for d in d_model]
    num_heads = _head_counts(stages + 1, default_heads, raw_config.get("num_heads"), attn_cfg.get("num_heads"))
    num_kv_heads = _head_counts(
        stages + 1, num_heads, raw_config.get("num_key_value_heads"), raw_config.get("num_kv_heads"),
        attn_cfg.get("num_key_value_heads"), attn_cfg.get("num_kv_heads"),
    )
    default_ratios = [4.0] if stages == 1 else [4.0, 2.0]
    target_ratios = _first_present(raw_config.get("target_ratios"), default_ratios)
    if not isinstance(target_ratios, (list, tuple)):
        raise ValueError("target_ratios must be an array of numbers")
    cfg = HNetTrainConfig(
        model_type="hnet",
        stages=stages,
        d_model=tuple(d_model),
        d_intermediate=tuple(d_inter),
        arch_layout=tuple(arch_layout),
        num_heads=tuple(num_heads),
        num_key_value_heads=tuple(num_kv_heads),
        target_ratios=tuple(target_ratios),
        vocab_size=_first_present(raw_config.get("vocab_size"), 256),
        is_byte_level=_first_present(raw_config.get("is_byte_level"), True),
        rms_norm_eps=_first_present(raw_config.get("rms_norm_eps"), 1e-5),
        rope_theta=_first_present(raw_config.get("rope_theta"), 10_000.0),
        modality=_first_present(raw_config.get("modality"), "text_1d"),
        ratio_loss_weight=_first_present(raw_config.get("ratio_loss_weight"), 0.03),
        tie_word_embeddings=_first_present(raw_config.get("tie_word_embeddings"), raw_config.get("tie_embeddings"), False),
        d_conv=_first_present(raw_config.get("d_conv"), ssm_cfg.get("d_conv"), 4),
    ).validate()
    return cfg.to_basalt_config()


def _cartesia_targets(state: Mapping[str, object], tied: bool) -> dict[str, str]:
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Expected a nonempty H-Net state dictionary")
    sources: dict[str, str] = {}
    errors: list[str] = []
    for key in state:
        if not isinstance(key, str) or not key:
            raise ValueError("Invalid H-Net state key")
        if _is_rotary_table(key):
            continue
        target = map_cartesia_pt_key(key)
        if ".mixer.Wqkv." in "." + key or ".attn.wqkv." in "." + key:
            errors.append(f"incompatible projection layout: {key}")
        elif target is None:
            errors.append(f"unmapped weight: {key}")
        elif target in sources:
            errors.append(f"collision at {target}: {sources[target]} and {key}")
        else:
            sources[target] = key
    if errors:
        raise ValueError("Invalid H-Net weights: " + "; ".join(sorted(errors)))
    if tied and "lm_head.weight" in sources:
        if "embeddings.weight" not in sources:
            raise ValueError("Tied head requires embeddings.weight")
        del sources["lm_head.weight"]
    if not sources:
        raise ValueError("No H-Net model weights")
    return {key: target for target, key in sources.items()}


def convert_state_dict_to_mlx_arrays(
    state_dict: Mapping[str, np.ndarray],
    *,
    tie_word_embeddings: bool = False,
) -> dict[str, np.ndarray]:
    mapped: dict[str, np.ndarray] = {}
    for raw_key, target in _cartesia_targets(state_dict, tie_word_embeddings).items():
        arr = np.asarray(state_dict[raw_key])
        if target.endswith(".ssm.conv_weight") and arr.ndim == 3 and arr.shape[1] == 1:
            arr = np.ascontiguousarray(arr[:, 0, :].T)
        else:
            arr = np.ascontiguousarray(arr)
        mapped[target] = arr
    return mapped


def export_mlx_safetensors(
    state_dict: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    output_dir: Path,
) -> Path:
    if not HAS_SAFETENSORS or save_safetensors_numpy is None:
        raise RuntimeError("safetensors is required to export MLX safetensors")
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "model.safetensors"
    save_safetensors_numpy(dict(state_dict), str(weights_path), metadata={"format": "mlx", "architecture": "hnet"})
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(dict(config), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return weights_path


def convert_cartesia_pt_checkpoint(
    pt_path: Path,
    config_path: Path | None,
    output_dir: Path,
) -> Path:
    if not HAS_TORCH or torch is None:
        raise RuntimeError("PyTorch is required to read .pt checkpoints")
    raw_obj = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    raw_sd = raw_obj["state_dict"] if isinstance(raw_obj, Mapping) and "state_dict" in raw_obj else raw_obj
    if not isinstance(raw_sd, Mapping):
        raise ValueError("Expected a H-Net state dictionary")
    raw_cfg: dict[str, Any] = {}
    if config_path is not None and config_path.exists():
        raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    basalt_cfg = build_basalt_hnet_config(raw_cfg)
    targets = _cartesia_targets(raw_sd, basalt_cfg["tie_word_embeddings"])
    np_sd: dict[str, np.ndarray] = {}
    for k in targets:
        t = raw_sd[k].detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        np_sd[k] = t.numpy()
    mlx_sd = convert_state_dict_to_mlx_arrays(
        np_sd,
        tie_word_embeddings=bool(basalt_cfg.get("tie_word_embeddings", False)),
    )
    return export_mlx_safetensors(mlx_sd, basalt_cfg, output_dir)


if HAS_TORCH:

    class TorchHNetRoutingModule(nn.Module):
        def __init__(self, d_model: int, target_ratio: float = 4.0) -> None:
            super().__init__()
            self.d_model = d_model
            self.target_ratio = float(target_ratio)
            self.q_proj_layer = nn.Linear(d_model, d_model, bias=False)
            self.k_proj_layer = nn.Linear(d_model, d_model, bias=False)

        def forward(
            self,
            hidden_states: torch.Tensor,
            force_first_boundary: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            q = F.normalize(self.q_proj_layer(hidden_states).float(), p=2, dim=-1, eps=1e-6)
            k = F.normalize(self.k_proj_layer(hidden_states).float(), p=2, dim=-1, eps=1e-6)
            batch, seq_len, _ = hidden_states.shape
            first_val = 1.0 if force_first_boundary else 0.5
            first_p = torch.full((batch, 1), first_val, device=hidden_states.device, dtype=torch.float32)
            if seq_len > 1:
                cos_sim = (q[:, 1:, :] * k[:, :-1, :]).sum(dim=-1)
                tail_p = torch.clamp(0.5 * (1.0 - cos_sim), 0.0, 1.0)
                probs = torch.cat([first_p, tail_p], dim=1)
            else:
                probs = first_p
            hard_mask = probs >= 0.5
            f = hard_mask.float().detach().mean()
            g = probs.mean()
            n = self.target_ratio
            ratio_loss = (n / (n - 1.0)) * ((n - 1.0) * f * g + (1.0 - f) * (1.0 - g))
            return probs, hard_mask, ratio_loss


    class TorchHNetRatioLossTrainer:
        def __init__(self, config: HNetTrainConfig, device: str = "cuda") -> None:
            self.config = config.validate()
            self.device = torch.device(device if torch.cuda.is_available() else "cpu")
            self.routers = nn.ModuleList(
                [
                    TorchHNetRoutingModule(self.config.d_model[s], self.config.target_ratios[s])
                    for s in range(self.config.stages)
                ]
            ).to(self.device)

        def compute_step_loss(
            self,
            student_logits: torch.Tensor,
            targets: torch.Tensor,
            stage_hidden_states: Sequence[torch.Tensor],
            teacher_logits: torch.Tensor | None = None,
            kl_weight: float = 0.0,
        ) -> dict[str, torch.Tensor]:
            ce_loss = F.cross_entropy(
                student_logits.reshape(-1, student_logits.size(-1)).float(),
                targets.reshape(-1).long(),
            )
            ratio_total = torch.zeros((), device=student_logits.device, dtype=torch.float32)
            boundary_rates: list[torch.Tensor] = []
            for router, hidden in zip(self.routers, stage_hidden_states):
                _, hard_mask, r_loss = router(hidden)
                ratio_total = ratio_total + r_loss
                boundary_rates.append(hard_mask.float().mean())
            kl_loss = torch.zeros((), device=student_logits.device, dtype=torch.float32)
            if teacher_logits is not None and kl_weight > 0.0:
                s_logp = F.log_softmax(student_logits.float(), dim=-1)
                t_prob = F.softmax(teacher_logits.float(), dim=-1)
                kl_loss = F.kl_div(s_logp, t_prob, reduction="batchmean")
            total = ce_loss + self.config.ratio_loss_weight * ratio_total + kl_weight * kl_loss
            return {
                "total_loss": total,
                "ce_loss": ce_loss,
                "ratio_loss": ratio_total,
                "kl_loss": kl_loss,
                "boundary_rate": boundary_rates[0] if boundary_rates else torch.zeros((), device=student_logits.device),
            }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cartesia H-Net Ratio-Loss Trainer & .pt -> MLX Safetensors Converter")
    parser.add_argument("--convert-pt", type=Path, default=None, help="Path to cartesia-ai hnet_*.pt checkpoint")
    parser.add_argument("--config-json", type=Path, default=None, help="Optional Cartesia config.json for conversion")
    parser.add_argument("--output-dir", type=Path, default=Path("./hnet-mlx-out"), help="Output directory")
    parser.add_argument("--stages", type=int, default=1, choices=(1, 2))
    parser.add_argument("--ratio-loss-weight", type=float, default=0.03)
    parser.add_argument("--teacher-cache", type=str, default="goodmai/gemma-4-photon-teacher-cache")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        probs = [0.25] * 8
        mask = [True, False, False, False, True, False, False, False]
        loss = compute_ratio_loss(probs, mask, target_ratio=4.0)
        assert abs(loss - 1.0) < 1e-9, f"Expected ratio loss 1.0 at F=G=1/4, got {loss}"
        encoded = encode_utf8_bytes("H-Net 🚀 привет 世界")
        assert decode_utf8_bytes(encoded) == "H-Net 🚀 привет 世界"
        print(json.dumps({"ok": True, "ratio_loss_at_opt": loss, "has_torch": HAS_TORCH}))
        return 0
    if args.convert_pt is not None:
        out_path = convert_cartesia_pt_checkpoint(args.convert_pt, args.config_json, args.output_dir)
        print(json.dumps({"ok": True, "exported": str(out_path)}))
        return 0
    cfg = HNetTrainConfig(
        stages=args.stages,
        d_model=(512, 1024) if args.stages == 1 else (512, 1024, 1536),
        d_intermediate=(1024, 2048) if args.stages == 1 else (1024, 2048, 3072),
        arch_layout=("m4", "T12", "m4") if args.stages == 1 else ("m4", "m4", "T12", "m4", "m4"),
        num_heads=(8, 16) if args.stages == 1 else (8, 16, 24),
        num_key_value_heads=(8, 16) if args.stages == 1 else (8, 16, 24),
        target_ratios=(4.0,) if args.stages == 1 else (4.0, 2.0),
        ratio_loss_weight=args.ratio_loss_weight,
        teacher_cache_repo=args.teacher_cache,
    ).validate()
    print(json.dumps({"ok": True, "config": asdict(cfg), "has_torch": HAS_TORCH}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
