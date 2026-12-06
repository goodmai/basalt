from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from envs_unified import (
    ENV_CHESS,
    ENV_DRAUGHTS100,
    ENV_RUBIK,
    VAR_RUBIK_2,
    VAR_RUBIK_6,
    VAR_RUBIK_7,
)
from solver_model import (
    SolverActionClassifier,
    SolverConditionEncoder,
    SolverGoalEncoder,
    SolverSystemTwoModel,
    l2_normalize,
    rms_norm0,
)

DOMAIN_ADAPTER_NAMES: tuple[str, ...] = (
    "rubik_2x2",
    "rubik_3x3_5x5",
    "rubik_6x6_7x7",
    "draughts100",
    "chess_and_960",
)
DOMAIN_ADAPTER_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(DOMAIN_ADAPTER_NAMES)
}

BUCKET_TO_ADAPTER: dict[str, str] = {
    "rubik_2x2": "rubik_2x2",
    "rubik_3x3": "rubik_3x3_5x5",
    "rubik_4x4": "rubik_3x3_5x5",
    "rubik_5x5": "rubik_3x3_5x5",
    "rubik_6x6": "rubik_6x6_7x7",
    "rubik_7x7": "rubik_6x6_7x7",
    "draughts100": "draughts100",
    "chess": "chess_and_960",
    "chess960": "chess_and_960",
}

ADAPTER_TO_BUCKETS: dict[str, tuple[str, ...]] = {
    "rubik_2x2": ("rubik_2x2",),
    "rubik_3x3_5x5": ("rubik_3x3", "rubik_4x4", "rubik_5x5"),
    "rubik_6x6_7x7": ("rubik_6x6", "rubik_7x7"),
    "draughts100": ("draughts100",),
    "chess_and_960": ("chess", "chess960"),
}

DEFAULT_EMBEDDING_ADAPTERS: tuple[str, ...] = ("rubik_6x6_7x7",)


def route_domain_adapter_name(env_tok: int, var_tok: int) -> str:
    if env_tok == ENV_RUBIK:
        if var_tok == VAR_RUBIK_2:
            return "rubik_2x2"
        if var_tok in (VAR_RUBIK_6, VAR_RUBIK_7):
            return "rubik_6x6_7x7"
        return "rubik_3x3_5x5"
    if env_tok == ENV_DRAUGHTS100:
        return "draughts100"
    if env_tok == ENV_CHESS:
        return "chess_and_960"
    raise ValueError(f"Unknown domain tokens: env={env_tok}, var={var_tok}")


def route_domain_adapter_ids(obs: torch.Tensor) -> torch.Tensor:
    env_tok = obs[:, 0].long()
    var_tok = obs[:, 1].long()
    out = torch.full(
        (obs.shape[0],),
        DOMAIN_ADAPTER_TO_ID["chess_and_960"],
        dtype=torch.long,
        device=obs.device,
    )
    is_rubik = env_tok == ENV_RUBIK
    out = torch.where(is_rubik, torch.full_like(out, DOMAIN_ADAPTER_TO_ID["rubik_3x3_5x5"]), out)
    out = torch.where(
        is_rubik & (var_tok == VAR_RUBIK_2),
        torch.full_like(out, DOMAIN_ADAPTER_TO_ID["rubik_2x2"]),
        out,
    )
    out = torch.where(
        is_rubik & ((var_tok == VAR_RUBIK_6) | (var_tok == VAR_RUBIK_7)),
        torch.full_like(out, DOMAIN_ADAPTER_TO_ID["rubik_6x6_7x7"]),
        out,
    )
    out = torch.where(
        env_tok == ENV_DRAUGHTS100,
        torch.full_like(out, DOMAIN_ADAPTER_TO_ID["draughts100"]),
        out,
    )
    return out


class _LoRADoRAWeights(nn.Module):
    def __init__(
        self,
        out_features: int,
        in_features: int,
        rank: int,
        row_norms: torch.Tensor | None,
        use_dora: bool,
    ) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        if use_dora and row_norms is not None:
            self.dora_m: nn.Parameter | None = nn.Parameter(row_norms.detach().float().clone())
        else:
            self.dora_m = None


class DomainDoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        adapter_names: Sequence[str],
        rank: int = 24,
        alpha: float = 24.0,
        use_dora: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scale = float(alpha) / math.sqrt(float(self.rank))
        self.use_dora = bool(use_dora)
        self.active_adapter: str | None = None

        row_norms = (
            torch.linalg.vector_norm(base.weight.detach().float(), dim=1).clamp(min=1e-8)
            if self.use_dora
            else None
        )
        self.adapters = nn.ModuleDict()
        for name in adapter_names:
            self.adapters[name] = _LoRADoRAWeights(
                out_features=self.out_features,
                in_features=self.in_features,
                rank=self.rank,
                row_norms=row_norms,
                use_dora=self.use_dora,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        name = self.active_adapter
        if name is None or name not in self.adapters:
            return self.base(x)
        ad: _LoRADoRAWeights = self.adapters[name]  # type: ignore[assignment]
        w_eff = self.base.weight.float() + self.scale * torch.matmul(ad.lora_b.float(), ad.lora_a.float())
        if self.use_dora and ad.dora_m is not None:
            row_norm = torch.linalg.vector_norm(w_eff, dim=1, keepdim=True).clamp(min=1e-8)
            w_eff = (ad.dora_m.float().unsqueeze(1) / row_norm) * w_eff
        bias = self.base.bias.float() if self.base.bias is not None else None
        out = F.linear(x.float(), w_eff, bias)
        return out.to(x.dtype) if x.dtype != out.dtype else out


class _ActionClassifierLoRAWeights(nn.Module):
    def __init__(self, action_count: int, op_dim: int, rank: int) -> None:
        super().__init__()
        self.lora_a = nn.Parameter(torch.empty(rank, op_dim, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_b = nn.Parameter(torch.zeros(action_count, rank, dtype=torch.float32))
        self.scale_delta = nn.Parameter(torch.zeros(1, dtype=torch.float32))


class DomainActionClassifier(nn.Module):
    def __init__(
        self,
        base: SolverActionClassifier,
        adapter_names: Sequence[str],
        rank: int = 24,
        alpha: float = 24.0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        action_count, op_dim = base.weights.shape
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scale = float(alpha) / math.sqrt(float(self.rank))
        self.active_adapter: str | None = None
        self.adapters = nn.ModuleDict()
        for name in adapter_names:
            self.adapters[name] = _ActionClassifierLoRAWeights(action_count, op_dim, self.rank)

    @property
    def weights(self) -> nn.Parameter:
        return self.base.weights

    @property
    def max_scale(self) -> float:
        return self.base.max_scale

    @property
    def current_scale(self) -> torch.Tensor:
        name = self.active_adapter
        if name is None or name not in self.adapters:
            return self.base.current_scale
        ad: _ActionClassifierLoRAWeights = self.adapters[name]  # type: ignore[assignment]
        return torch.clamp(torch.exp(self.base.log_scale + ad.scale_delta), max=self.base.max_scale)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        name = self.active_adapter
        if name is None or name not in self.adapters:
            return self.base(u)
        ad: _ActionClassifierLoRAWeights = self.adapters[name]  # type: ignore[assignment]
        eff_w = self.base.weights.float() + self.scale * torch.matmul(ad.lora_b.float(), ad.lora_a.float())
        w = l2_normalize(eff_w)
        cos_sim = torch.matmul(l2_normalize(u), w.transpose(-1, -2))
        eff_scale = torch.clamp(torch.exp(self.base.log_scale + ad.scale_delta), max=self.base.max_scale)
        return eff_scale * cos_sim


class DomainEmbeddingDelta(nn.Module):
    def __init__(self, base: nn.Embedding, opt_in_adapters: Sequence[str]) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.active_adapter: str | None = None
        self.deltas = nn.ParameterDict()
        num_emb, emb_dim = base.weight.shape
        for name in opt_in_adapters:
            self.deltas[name] = nn.Parameter(torch.zeros(num_emb, emb_dim, dtype=torch.float32))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out = self.base(tokens.long()).float()
        name = self.active_adapter
        if name is not None and name in self.deltas:
            out = out + F.embedding(tokens.long(), self.deltas[name].float())
        return out


class DomainAdaptedConditionEncoder(nn.Module):
    def __init__(
        self,
        base_encoder: SolverConditionEncoder,
        embedding_adapters: Sequence[str] = DEFAULT_EMBEDDING_ADAPTERS,
    ) -> None:
        super().__init__()
        self.token_embed = DomainEmbeddingDelta(base_encoder.token_embed, embedding_adapters)
        self.pos_embed = base_encoder.pos_embed
        self.pos_embed.requires_grad_(False)
        self.blocks = base_encoder.blocks
        self.active_adapter: str | None = None
        self.pos_deltas = nn.ParameterDict()
        for name in embedding_adapters:
            self.pos_deltas[name] = nn.Parameter(torch.zeros_like(base_encoder.pos_embed, dtype=torch.float32))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.token_embed(tokens).float() + self.pos_embed.float()
        name = self.active_adapter
        if name is not None and name in self.pos_deltas:
            h = h + self.pos_deltas[name].float()
        for block in self.blocks:
            h = block(h)
        return rms_norm0(torch.mean(rms_norm0(h), dim=1))


class DomainAdaptedGoalEncoder(nn.Module):
    def __init__(
        self,
        base_encoder: SolverGoalEncoder,
        embedding_adapters: Sequence[str] = DEFAULT_EMBEDDING_ADAPTERS,
    ) -> None:
        super().__init__()
        self.goal_embed = DomainEmbeddingDelta(base_encoder.goal_embed, embedding_adapters)
        self.goal_pos = base_encoder.goal_pos
        self.goal_pos.requires_grad_(False)
        self.blocks = base_encoder.blocks
        self.active_adapter: str | None = None
        self.pos_deltas = nn.ParameterDict()
        for name in embedding_adapters:
            self.pos_deltas[name] = nn.Parameter(torch.zeros_like(base_encoder.goal_pos, dtype=torch.float32))

    def encode_goal_tokens(self, goal_tokens: torch.Tensor) -> torch.Tensor:
        h = self.goal_embed(goal_tokens).float() + self.goal_pos.float()
        name = self.active_adapter
        if name is not None and name in self.pos_deltas:
            h = h + self.pos_deltas[name].float()
        for block in self.blocks:
            h = block(h)
        return h

    def goal_subgoal_sequence(self, h_goal: torch.Tensor) -> torch.Tensor:
        z0 = rms_norm0(torch.mean(h_goal, dim=1, keepdim=True))
        h_norm = rms_norm0(h_goal)
        return torch.cat([h_norm, z0], dim=1)


def _replace_linears_with_dora(
    root: nn.Module,
    adapter_names: Sequence[str],
    rank: int,
    alpha: float,
    use_dora: bool,
) -> None:
    for child_name, child in list(root.named_children()):
        if isinstance(child, DomainDoRALinear):
            continue
        if isinstance(child, nn.Linear):
            setattr(
                root,
                child_name,
                DomainDoRALinear(child, adapter_names=adapter_names, rank=rank, alpha=alpha, use_dora=use_dora),
            )
        else:
            _replace_linears_with_dora(child, adapter_names, rank, alpha, use_dora)


class DomainAdaptedSolverModel(nn.Module):
    def __init__(
        self,
        base_model: SolverSystemTwoModel,
        adapter_names: Sequence[str] = DOMAIN_ADAPTER_NAMES,
        embedding_adapters: Sequence[str] = DEFAULT_EMBEDDING_ADAPTERS,
        rank: int = 24,
        alpha: float = 24.0,
        use_dora: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.adapter_names = tuple(adapter_names)
        self.embedding_adapters = tuple(embedding_adapters)
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.use_dora = bool(use_dora)
        self.active_domain_name: str | None = None

        self.base_model.phase1.cond_encoder = DomainAdaptedConditionEncoder(
            self.base_model.phase1.cond_encoder, embedding_adapters=self.embedding_adapters
        )
        self.base_model.phase1.ema_cond_encoder = DomainAdaptedConditionEncoder(
            self.base_model.phase1.ema_cond_encoder, embedding_adapters=self.embedding_adapters
        )
        self.base_model.phase1.goal_encoder = DomainAdaptedGoalEncoder(
            self.base_model.phase1.goal_encoder, embedding_adapters=self.embedding_adapters
        )
        self.base_model.phase1.action_classifier = DomainActionClassifier(
            self.base_model.phase1.action_classifier,
            adapter_names=self.adapter_names,
            rank=self.rank,
            alpha=self.alpha,
        )

        adapted_roots: tuple[nn.Module, ...] = (
            self.base_model.phase1.cond_encoder,
            self.base_model.phase1.ema_cond_encoder,
            self.base_model.phase1.goal_encoder,
            self.base_model.phase1.cross_synth,
            self.base_model.tactical_experts,
            self.base_model.structural_experts,
            self.base_model.subgoal_expert,
            self.base_model.verifier,
            self.base_model.goal_projector,
            self.base_model.router,
        )
        for mod in adapted_roots:
            _replace_linears_with_dora(mod, self.adapter_names, self.rank, self.alpha, self.use_dora)

        self._cond_pair_cache: list[tuple[DomainDoRALinear, DomainDoRALinear]] = []
        self._build_cond_pair_cache()

    def _build_cond_pair_cache(self) -> None:
        on_mods = {n: m for n, m in self.base_model.phase1.cond_encoder.named_modules() if isinstance(m, DomainDoRALinear)}
        ema_mods = {n: m for n, m in self.base_model.phase1.ema_cond_encoder.named_modules() if isinstance(m, DomainDoRALinear)}
        self._cond_pair_cache = [(on_mods[k], ema_mods[k]) for k in on_mods if k in ema_mods]

    @property
    def config(self):
        return self.base_model.config

    @property
    def phase1(self):
        return self.base_model.phase1

    @property
    def router(self):
        return self.base_model.router

    @property
    def verifier(self):
        return self.base_model.verifier

    @property
    def tactical_experts(self):
        return self.base_model.tactical_experts

    @property
    def structural_experts(self):
        return self.base_model.structural_experts

    @property
    def subgoal_expert(self):
        return self.base_model.subgoal_expert

    @property
    def goal_projector(self):
        return self.base_model.goal_projector

    def project_goal_to_condition_space(self, z_goal: torch.Tensor) -> torch.Tensor:
        return self.base_model.project_goal_to_condition_space(z_goal)

    def forward_step(
        self,
        z_cond: torch.Tensor,
        z_sub: torch.Tensor,
        z0_goal: torch.Tensor,
        motivation: torch.Tensor,
        bank_s: Any,
        bank_o: Any,
        subgoal_active: bool | None = None,
    ) -> dict[str, Any]:
        return self.base_model.forward_step(
            z_cond=z_cond,
            z_sub=z_sub,
            z0_goal=z0_goal,
            motivation=motivation,
            bank_s=bank_s,
            bank_o=bank_o,
            subgoal_active=subgoal_active,
        )

    def decode_policy(self, operator_vector: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base_model.decode_policy(operator_vector, legal_mask)

    def set_active_domain(self, name: str | None) -> None:
        if name is not None and name not in self.adapter_names:
            raise ValueError(f"Unknown domain adapter '{name}'; expected one of {self.adapter_names}")
        self.active_domain_name = name
        for mod in self.modules():
            if isinstance(
                mod,
                (
                    DomainDoRALinear,
                    DomainActionClassifier,
                    DomainEmbeddingDelta,
                    DomainAdaptedConditionEncoder,
                    DomainAdaptedGoalEncoder,
                ),
            ):
                mod.active_adapter = name

    def set_active_domain_for_bucket(self, bucket: str) -> str:
        name = BUCKET_TO_ADAPTER[bucket]
        self.set_active_domain(name)
        return name

    @contextlib.contextmanager
    def active_domain(self, name: str | None) -> Iterator[None]:
        prev = self.active_domain_name
        self.set_active_domain(name)
        try:
            yield
        finally:
            self.set_active_domain(prev)

    def _adapter_named_params(self, name: str, include_ema: bool = False) -> list[tuple[str, nn.Parameter]]:
        out: list[tuple[str, nn.Parameter]] = []
        tokens = (f".adapters.{name}.", f".deltas.{name}", f".pos_deltas.{name}")
        for full_name, param in self.named_parameters():
            if not include_ema and ".ema_cond_encoder." in full_name:
                continue
            if any(tok in full_name for tok in tokens):
                out.append((full_name, param))
        return out

    def configure_trainable_domain(self, name: str | None) -> list[nn.Parameter]:
        for param in self.parameters():
            param.requires_grad_(False)
        if name is None:
            return []
        trainable: list[nn.Parameter] = []
        for _, param in self._adapter_named_params(name, include_ema=False):
            param.requires_grad_(True)
            trainable.append(param)
        return trainable

    def trainable_parameters_for(self, name: str) -> list[nn.Parameter]:
        return [p for _, p in self._adapter_named_params(name, include_ema=False)]

    def trainable_parameter_groups_for(
        self,
        name: str,
        lr: float,
        lora_plus_ratio: float = 4.0,
    ) -> list[dict[str, Any]]:
        slow: list[nn.Parameter] = []
        fast: list[nn.Parameter] = []
        for pname, param in self._adapter_named_params(name, include_ema=False):
            param.requires_grad_(True)
            if pname.endswith(".lora_b") or pname.endswith(".scale_delta"):
                fast.append(param)
            else:
                slow.append(param)
        groups: list[dict[str, Any]] = []
        if slow:
            groups.append({"params": slow, "lr": float(lr)})
        if fast:
            groups.append({"params": fast, "lr": float(lr) * float(lora_plus_ratio)})
        return groups

    @torch.no_grad()
    def update_ema_adapter(self, name: str, decay: float = 0.99) -> None:
        keep = float(decay)
        blend = 1.0 - keep
        for on_lin, ema_lin in self._cond_pair_cache:
            if name not in on_lin.adapters or name not in ema_lin.adapters:
                continue
            on_ad = on_lin.adapters[name]
            ema_ad = ema_lin.adapters[name]
            ema_ad.lora_a.data.mul_(keep).add_(on_ad.lora_a.data, alpha=blend)
            ema_ad.lora_b.data.mul_(keep).add_(on_ad.lora_b.data, alpha=blend)
            if on_ad.dora_m is not None and ema_ad.dora_m is not None:
                ema_ad.dora_m.data.mul_(keep).add_(on_ad.dora_m.data, alpha=blend)
        on_enc = self.base_model.phase1.cond_encoder
        ema_enc = self.base_model.phase1.ema_cond_encoder
        if isinstance(on_enc, DomainAdaptedConditionEncoder) and isinstance(ema_enc, DomainAdaptedConditionEncoder):
            if name in on_enc.token_embed.deltas and name in ema_enc.token_embed.deltas:
                ema_enc.token_embed.deltas[name].data.mul_(keep).add_(
                    on_enc.token_embed.deltas[name].data, alpha=blend
                )
            if name in on_enc.pos_deltas and name in ema_enc.pos_deltas:
                ema_enc.pos_deltas[name].data.mul_(keep).add_(
                    on_enc.pos_deltas[name].data, alpha=blend
                )

    @torch.no_grad()
    def extract_adapter_shadow(self, name: str) -> dict[str, torch.Tensor]:
        return {k: v.detach().float().clone() for k, v in self._adapter_named_params(name, include_ema=True)}

    @torch.no_grad()
    def swap_adapter_weights(self, name: str, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        param_map = dict(self._adapter_named_params(name, include_ema=True))
        for k, p in param_map.items():
            backup[k] = p.detach().clone()
            if k in state:
                p.data.copy_(state[k].to(device=p.device, dtype=p.dtype))
        return backup

    def export_adapter_state(self, name: str) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self._adapter_named_params(name, include_ema=True)
        }

    @torch.no_grad()
    def load_adapter_state(self, state: dict[str, torch.Tensor]) -> int:
        own = dict(self.named_parameters())
        loaded = 0
        for k, ten in state.items():
            if k in own:
                own[k].data.copy_(ten.to(device=own[k].device, dtype=own[k].dtype))
                loaded += 1
        return loaded

    def save_domain_adapters(
        self,
        out_dir: str | Path,
        names: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        filename: str = "domain_adapters.safetensors",
    ) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sel = tuple(names) if names is not None else self.adapter_names
        tensors: dict[str, torch.Tensor] = {}
        for name in sel:
            tensors.update(self.export_adapter_state(name))
        weights_path = out / filename
        save_safetensors(tensors, str(weights_path))
        cfg_payload: dict[str, Any] = {
            "schema_version": 1,
            "adapter_names": list(sel),
            "embedding_adapters": [n for n in sel if n in self.embedding_adapters],
            "rank": self.rank,
            "alpha": self.alpha,
            "use_dora": self.use_dora,
            "bucket_to_adapter": BUCKET_TO_ADAPTER,
            "tensor_count": len(tensors),
        }
        if metadata:
            cfg_payload["metadata"] = metadata
        (out / "domain_adapters_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
        return weights_path

    def load_domain_adapters(self, source_path: str | Path) -> int:
        p = Path(source_path)
        if p.is_dir():
            cand = p / "domain_adapters.safetensors"
            total = 0
            if cand.is_file():
                total += self.load_adapter_state(load_safetensors(str(cand), device="cpu"))
            for name in self.adapter_names:
                per = p / f"adapter_{name}.safetensors"
                if per.is_file():
                    total += self.load_adapter_state(load_safetensors(str(per), device="cpu"))
            return total
        return self.load_adapter_state(load_safetensors(str(p), device="cpu"))
