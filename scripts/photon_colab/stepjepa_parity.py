#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from typing import Sequence


@dataclass(frozen=True, slots=True)
class StepJEPAColabConfig:
    stepjepa_weight: float = 0.0
    stepjepa_sigreg: float = 0.04
    ema_decay: float = 0.99
    max_latent_steps: int = 8
    halt_threshold: float = 0.85

    def validate(self) -> "StepJEPAColabConfig":
        if self.stepjepa_weight < 0 or self.stepjepa_sigreg < 0:
            raise ValueError("stepjepa weights must be non-negative")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0, 1)")
        if not (1 <= self.max_latent_steps <= 64):
            raise ValueError("max_latent_steps must be in 1..64")
        if not (0.0 <= self.halt_threshold <= 1.0):
            raise ValueError("halt_threshold must be in [0, 1]")
        return self


def add_stepjepa_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--stepjepa-weight", type=float, default=0.0, help="PHOTON-16x Level-1/2 StepJEPA transition weight")
    parser.add_argument("--stepjepa-sigreg", type=float, default=0.04, help="SIGReg isotropic covariance weight for StepJEPA latents")
    parser.add_argument("--stepjepa-ema-decay", type=float, default=0.99, help="Stop-grad EMA target step encoder decay")
    parser.add_argument("--stepjepa-max-steps", type=int, default=8, help="Max latent reasoning rollout steps")
    parser.add_argument("--stepjepa-halt-threshold", type=float, default=0.85, help="Adaptive p_halt threshold")
    return parser


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(max(1e-12, sum(x * x for x in a)))
    nb = math.sqrt(max(1e-12, sum(y * y for y in b)))
    return dot / (na * nb)


def photon_stepjepa_loss(
    level_states: Sequence[Sequence[Sequence[float]]],
    config: StepJEPAColabConfig,
) -> dict[str, float]:
    jepa_terms: list[float] = []
    cos_terms: list[float] = []
    for states in level_states:
        if len(states) < 2:
            continue
        for idx in range(len(states) - 1):
            curr = states[idx]
            nxt = states[idx + 1]
            smooth_terms = []
            for p, t in zip(curr, nxt):
                d = abs(p - t)
                smooth_terms.append(0.5 * d * d if d < 1.0 else d - 0.5)
            smooth = sum(smooth_terms) / max(1, len(smooth_terms))
            cos = cosine_sim(curr, nxt)
            jepa_terms.append(smooth + (1.0 - cos))
            cos_terms.append(cos)
    jepa_loss = sum(jepa_terms) / len(jepa_terms) if jepa_terms else 0.0
    enc_cos = sum(cos_terms) / len(cos_terms) if cos_terms else 1.0
    sigreg_proxy = max(0.0, 1.0 - max(0.0, enc_cos)) * config.stepjepa_sigreg
    total = config.stepjepa_weight * jepa_loss + sigreg_proxy
    return {
        "jepa_loss": round(jepa_loss, 6),
        "sigreg_loss": round(sigreg_proxy, 6),
        "enc_cos": round(enc_cos, 6),
        "total_loss": round(total, 6),
    }


def main() -> int:
    parser = add_stepjepa_args(argparse.ArgumentParser(description="PHOTON-16x StepJEPA parity helper"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    cfg = StepJEPAColabConfig(
        stepjepa_weight=args.stepjepa_weight,
        stepjepa_sigreg=args.stepjepa_sigreg,
        ema_decay=args.stepjepa_ema_decay,
        max_latent_steps=args.stepjepa_max_steps,
        halt_threshold=args.stepjepa_halt_threshold,
    ).validate()
    if args.self_test:
        dummy_levels = [
            [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.85, 0.15, 0.0]],
            [[0.0, 1.0, 0.0], [0.05, 0.95, 0.0]],
        ]
        res = photon_stepjepa_loss(dummy_levels, cfg)
        assert math.isfinite(res["total_loss"]) and res["enc_cos"] > 0.9
        print(json.dumps({"ok": True, "metrics": res}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
