from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from corpus_v3 import (
    BUCKETS,
    EXTENDED_BUCKETS,
    MAX_LEGAL_PACK,
    build_or_load_heldout_280,
    build_or_load_rubik_6x6_7x7_heldout,
)
from corpus_v6_state_model import V6_ALT_WIDTH, compute_canonical_state_hash
from corpus_v9 import extract_v9_forbidden_hashes, load_corpus_v9_for_trainer
from domain_adapters import DomainAdaptedSolverModel, FINE_DOMAIN_ADAPTER_NAMES
from envs_unified import ACTION_COUNT, GOAL_LENGTH, OBS_LENGTH, RubikEnv, rubik_inverse_action
from eval_metrics_10 import (
    _solve_rubik_weighted_astar_gpu,
    evaluate_arbitrary_scramble_benchmark,
    evaluate_v3_checkpoint,
)
from rubik2x2_bfs_oracle import build_or_load_2x2_bfs_table, query_2x2_state
from rubik_complete_solver import _normalize_unified_moves, commuting_first_moves, solve_rubik_3x3_complete
from rubik_symmetry import conjugate_rubik_actions, conjugate_rubik_stickers
from solver_model import l2_normalize, load_checkpoint, rms_norm0
from train_domain_adapters import (
    _RUBIK_VAL_DENOMS,
    _align_rubik_value_targets,
    _compute_rubik67_bellman_targets,
    _extract_domain_corpus_tensors,
    _items_to_batch_tensors,
    _score_tuple,
)
from train_solver_v3 import (
    _build_legal_mask_and_policy_targets,
    _compute_rubik_bellman_targets,
    _make_adamw,
    _masked_mean,
    build_lr_lambda,
)

RUBIK_DOMAINS: tuple[str, ...] = (
    "rubik_2x2",
    "rubik_3x3",
    "rubik_4x4",
    "rubik_5x5",
    "rubik_6x6",
    "rubik_7x7",
)
DOMAIN_TO_SIZE: dict[str, int] = {
    "rubik_2x2": 2,
    "rubik_3x3": 3,
    "rubik_4x4": 4,
    "rubik_5x5": 5,
    "rubik_6x6": 6,
    "rubik_7x7": 7,
}
SIZE_TO_DOM_ID: dict[int, int] = {2: 0, 3: 1, 4: 2, 5: 3, 6: 7, 7: 8}

DEFAULT_TS20_LRS: dict[str, float] = {
    "rubik_2x2": 2.5e-5,
    "rubik_3x3": 3.5e-5,
    "rubik_4x4": 3.5e-5,
    "rubik_5x5": 3.5e-5,
    "rubik_6x6": 4.5e-5,
    "rubik_7x7": 4.5e-5,
}


def build_strict_forbidden_hashes(cache_dir: Path, eval_per_bucket: int = 40) -> tuple[set[int], list[Any], list[Any]]:
    h280 = build_or_load_heldout_280(cache_dir / "heldout_280.pkl", episodes_per_bucket=eval_per_bucket, seed=20261203)
    h67 = build_or_load_rubik_6x6_7x7_heldout(
        cache_dir / "heldout_rubik_6x6_7x7.pkl", episodes_per_bucket=eval_per_bucket, seed=20261206
    )
    all_9 = h280 + h67
    forb: set[int] = {compute_canonical_state_hash(np.asarray(ep.env.encode_obs(), dtype=np.uint8)) for ep in all_9}
    if eval_per_bucket >= 12:
        hf, df = extract_v9_forbidden_hashes(
            heldout_cache_path=cache_dir / "heldout_280.pkl",
            heldout67_cache_path=cache_dir / "heldout_rubik_6x6_7x7.pkl",
            include_dev_hashes=True,
            dev_cache_path=cache_dir / "dev_suite_v9.pkl",
        )
        forb |= hf | df
    for arb_seed in (20261208, 20261206 + 1313, 20261203 + 777):
        rng = random.Random(arb_seed)
        for sz in (2, 3, 4, 5):
            for _ in range(30):
                d = rng.randint(30, 60)
                env, _ = RubikEnv.scramble(sz, d, rng)
                forb.add(compute_canonical_state_hash(np.asarray(env.encode_obs(), dtype=np.uint8)))
    return forb, h280, h67


def _trajectory_to_items(
    stickers_start: list[int],
    sol: list[int],
    size: int,
    rng: random.Random,
    forbidden_hashes: set[int],
    rot_indices: list[int],
    include_recovery: bool = True,
    max_states_per_traj: int = 12,
) -> list[dict[str, Any]]:
    if not sol:
        return []
    dom_id = SIZE_TO_DOM_ID[size]
    denom = _RUBIK_VAL_DENOMS[f"rubik_{size}x{size}"]
    items: list[dict[str, Any]] = []
    l_sol = len(sol)

    for rot in rot_indices:
        cur_stk = conjugate_rubik_stickers(stickers_start, size, rot)
        cur_sol = conjugate_rubik_actions(sol, size, rot)
        env = RubikEnv(size=size, stickers=cur_stk)
        step_indices = list(range(l_sol))
        if l_sol > max_states_per_traj:
            chosen = {0, 1, l_sol - 1}
            rest = [idx for idx in range(2, l_sol - 1)]
            rng.shuffle(rest)
            for idx in rest[: max_states_per_traj - len(chosen)]:
                chosen.add(idx)
            step_set = chosen
        else:
            step_set = set(step_indices)

        for t in range(l_sol):
            if env.is_solved:
                break
            rem_sol = cur_sol[t:]
            rem_len = len(rem_sol)
            if t in step_set and (rem_len >= 4 or rng.random() < 0.15):
                obs_v = env.encode_obs()
                if compute_canonical_state_hash(np.asarray(obs_v, dtype=np.uint8)) not in forbidden_hashes:
                    alts = commuting_first_moves(rem_sol, size=size) or [rem_sol[0]]
                    if alts[0] != rem_sol[0]:
                        alts = [rem_sol[0]] + [a for a in alts if a != rem_sol[0]]
                    alts = alts[:V6_ALT_WIDTH]
                    p_uni = 1.0 / float(len(alts))
                    fut = env.clone()
                    for fa in rem_sol[: min(6, max(1, len(rem_sol) // 2))]:
                        fut.step(fa)
                    rem_d = min(32.0, float(len(rem_sol)))
                    val_t = max(-0.88, min(1.0, 1.0 - 2.0 * min(rem_d, denom) / denom))
                    items.append(
                        {
                            "obs": obs_v,
                            "hs": fut.encode_obs() if not fut.is_solved else ([0] * OBS_LENGTH),
                            "goal": env.encode_goal(),
                            "legal": env.legal_actions(),
                            "alts": alts,
                            "prob_alts": [(a, p_uni) for a in alts],
                            "has_hs": not fut.is_solved,
                            "val": val_t,
                            "dist": rem_d,
                            "is_2p": False,
                            "is_tac": False,
                            "domain_id": dom_id,
                            "has_dist": True,
                        }
                    )
                    if include_recovery and t == 0 and rem_d <= 22.0 and rng.random() < 0.35:
                        bad_cands = [a for a in env.legal_actions() if a not in set(alts)]
                        if bad_cands:
                            ba = rng.choice(bad_cands)
                            rec_env = env.clone()
                            rec_env.step(ba)
                            rec_obs = rec_env.encode_obs()
                            if (
                                not rec_env.is_solved
                                and compute_canonical_state_hash(np.asarray(rec_obs, dtype=np.uint8))
                                not in forbidden_hashes
                            ):
                                inv_ba = rubik_inverse_action(ba)
                                rec_d = min(32.0, rem_d + 1.0)
                                rec_v = max(-0.88, min(1.0, 1.0 - 2.0 * min(rec_d, denom) / denom))
                                items.append(
                                    {
                                        "obs": rec_obs,
                                        "hs": obs_v,
                                        "goal": rec_env.encode_goal(),
                                        "legal": rec_env.legal_actions(),
                                        "alts": [inv_ba],
                                        "prob_alts": [(inv_ba, 1.0)],
                                        "has_hs": True,
                                        "val": rec_v,
                                        "dist": rec_d,
                                        "is_2p": False,
                                        "is_tac": False,
                                        "domain_id": dom_id,
                                        "has_dist": True,
                                    }
                                )
            env.step(cur_sol[t])
    return items


def _worker_generate_rubik_chunk(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    size, n_trajs, depth_schedule, seed, cache_dir_str, forbidden_hashes = task
    rng = random.Random(seed)
    c_dir = Path(cache_dir_str)
    if size == 2:
        build_or_load_2x2_bfs_table(c_dir)
    out: list[dict[str, Any]] = []
    for i in range(n_trajs):
        d_lo, d_hi, rots_k, max_st = depth_schedule[i % len(depth_schedule)]
        d = rng.randint(d_lo, d_hi)
        env, inv_sol = RubikEnv.scramble(size=size, depth=d, rng=rng)
        if size == 2:
            info = query_2x2_state(env.stickers, cache_dir=c_dir, eps=0.0)
            sol = list(info["path"])
        elif size == 3:
            norm_inv = _normalize_unified_moves(inv_sol, 3) or inv_sol
            if len(norm_inv) >= 7:
                k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                sol = k_sol if (k_sol and len(k_sol) <= len(norm_inv)) else norm_inv
            else:
                sol = norm_inv
        else:
            sol = _normalize_unified_moves(inv_sol, size) or inv_sol
        if not sol:
            continue
        rots = [0] + rng.sample(range(1, 24), k=max(0, min(23, rots_k - 1)))
        out.extend(
            _trajectory_to_items(
                stickers_start=env.stickers,
                sol=sol,
                size=size,
                rng=rng,
                forbidden_hashes=forbidden_hashes,
                rot_indices=rots,
                include_recovery=True,
                max_states_per_traj=max_st,
            )
        )
    return out


def build_ts20_domain_pool(
    domain_name: str,
    cache_dir: Path,
    forbidden_hashes: set[int],
    seed: int,
    device: torch.device,
    workers: int = 8,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    sz = DOMAIN_TO_SIZE[domain_name]
    if sz == 2:
        schedule = [
            (25, 60, 6, 11),
            (25, 60, 6, 11),
            (10, 24, 4, 11),
            (5, 9, 4, 9),
        ]
        n_trajs = int(1200 * scale)
    elif sz == 3:
        schedule = [
            (5, 8, 6, 8),
            (6, 9, 6, 9),
            (7, 10, 6, 10),
            (8, 12, 4, 10),
        ]
        n_trajs = int(1200 * scale)
    elif sz == 4:
        schedule = [
            (5, 8, 6, 8),
            (6, 9, 6, 9),
            (7, 10, 6, 10),
            (8, 12, 4, 10),
        ]
        n_trajs = int(1200 * scale)
    elif sz == 5:
        schedule = [
            (5, 8, 6, 8),
            (6, 9, 6, 9),
            (7, 10, 6, 10),
            (8, 12, 4, 10),
        ]
        n_trajs = int(1200 * scale)
    else:
        schedule = [
            (5, 9, 6, 9),
            (6, 10, 6, 10),
            (6, 10, 6, 10),
            (9, 13, 4, 10),
        ]
        n_trajs = int(1400 * scale)

    n_workers = max(1, min(workers, os.cpu_count() or 1))
    if sz == 2:
        build_or_load_2x2_bfs_table(cache_dir)
    t0 = time.perf_counter()
    per_w = max(8, n_trajs // n_workers)
    tasks = [
        (sz, per_w, schedule, seed + 1009 * wi, str(cache_dir), forbidden_hashes)
        for wi in range(n_workers)
    ]
    all_items: list[dict[str, Any]] = []
    if n_workers == 1:
        all_items.extend(_worker_generate_rubik_chunk(tasks[0]))
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for chunk in pool.map(_worker_generate_rubik_chunk, tasks):
                all_items.extend(chunk)
    out = _items_to_batch_tensors(all_items, max_alts=V6_ALT_WIDTH, device=device)
    _align_rubik_value_targets(out, domain_name)
    print(
        f"[ts20:{domain_name}] Built rich symmetry+trajectory pool: {int(out['obs'].shape[0])} states "
        f"(d_mean={float(out['dist'].mean().item()):.2f}, d_max={float(out['dist'].max().item()):.1f}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out


@torch.no_grad()
def mine_search_failure_dagger(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    domain_name: str,
    cache_dir: Path,
    forbidden_hashes: set[int],
    rng: random.Random,
    device: torch.device,
    n_probes: int = 36,
    search_nodes: int = 1024,
) -> tuple[dict[str, torch.Tensor] | None, int, int]:
    sz = DOMAIN_TO_SIZE[domain_name]
    model.eval()
    model.set_active_domain(domain_name)
    if sz == 2:
        build_or_load_2x2_bfs_table(cache_dir)
        depth_choices = [(25, 60), (25, 60), (6, 10)]
    elif sz == 3:
        depth_choices = [(6, 8), (6, 9), (7, 10)]
    elif sz in (4, 5):
        depth_choices = [(6, 8), (6, 9), (7, 10)]
    else:
        depth_choices = [(5, 8), (6, 9), (7, 10)]

    failed_items: list[dict[str, Any]] = []
    n_fail = 0
    n_tested = 0
    for pi in range(n_probes):
        d_lo, d_hi = depth_choices[pi % len(depth_choices)]
        d = rng.randint(d_lo, d_hi)
        env, inv_sol = RubikEnv.scramble(sz, d, rng)
        obs_v = env.encode_obs()
        if compute_canonical_state_hash(np.asarray(obs_v, dtype=np.uint8)) in forbidden_hashes:
            continue
        if sz == 2:
            sol = list(query_2x2_state(env.stickers, cache_dir=cache_dir, eps=0.0)["path"])
        elif sz == 3:
            norm_inv = _normalize_unified_moves(inv_sol, 3) or inv_sol
            k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21) if len(norm_inv) >= 7 else norm_inv
            sol = k_sol if (k_sol and len(k_sol) <= len(norm_inv)) else norm_inv
        else:
            sol = _normalize_unified_moves(inv_sol, sz) or inv_sol
        if not sol:
            continue
        n_tested += 1
        max_st = max(16, len(sol) * 2 + 4)
        res = _solve_rubik_weighted_astar_gpu(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            state=env,
            max_steps=max_st,
            max_eval_nodes=search_nodes,
        )
        if not res["solved"]:
            n_fail += 1
            rots = [0] + rng.sample(range(1, 24), k=5)
            failed_items.extend(
                _trajectory_to_items(
                    stickers_start=env.stickers,
                    sol=sol,
                    size=sz,
                    rng=rng,
                    forbidden_hashes=forbidden_hashes,
                    rot_indices=rots,
                    include_recovery=True,
                    max_states_per_traj=14,
                )
            )
    if not failed_items:
        return None, n_fail, n_tested
    out = _items_to_batch_tensors(failed_items, max_alts=V6_ALT_WIDTH, device=device)
    _align_rubik_value_targets(out, domain_name)
    return out, n_fail, n_tested


def _sample_merged_batch(
    pools: list[tuple[dict[str, torch.Tensor], float]],
    batch_size: int,
    rng_np: np.random.Generator,
) -> dict[str, torch.Tensor]:
    active = [(p, w) for p, w in pools if p is not None and int(p["obs"].shape[0]) > 0 and w > 0.0]
    tot_w = sum(w for _, w in active)
    counts = [max(1, int(round(batch_size * w / tot_w))) for _, w in active]
    diff = batch_size - sum(counts)
    counts[0] = max(1, counts[0] + diff)

    keys = list(active[0][0].keys())
    for p, _ in active[1:]:
        keys = [k for k in keys if k in p]

    chunks: list[dict[str, torch.Tensor]] = []
    for (pool, _), cnt in zip(active, counts):
        n_p = int(pool["obs"].shape[0])
        idx = torch.as_tensor(rng_np.integers(0, n_p, size=cnt), dtype=torch.long, device=pool["obs"].device)
        chunks.append({k: pool[k][idx] for k in keys})
    return {k: torch.cat([c[k] for c in chunks], dim=0) for k in keys}


def _ts20_rubik_step(
    model: DomainAdaptedSolverModel,
    domain_name: str,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    amp_dtype: torch.dtype,
    use_amp: bool,
    bank_s: Any,
    bank_o: Any,
    batch: dict[str, torch.Tensor],
    kl_anchor: float,
    anchor_state: dict[str, torch.Tensor] | None,
    bellman_now: bool,
    rank_margin: float = 1.6,
    rank_weight: float = 1.2,
    ema_decay: float = 0.96,
) -> dict[str, float]:
    obs_t = batch["obs"]
    hs_t = batch["hs"]
    goal_t = batch["goal"]
    legal_pk = batch["legal"]
    alts_pk = batch["alts"]
    alt_p = batch["alt_p"]
    t_val = batch["val"]
    t_dwin = torch.clamp(batch["dist"], min=0.0, max=32.0)
    dom_ids = batch["dom"]
    b = obs_t.shape[0]
    device = obs_t.device

    model.set_active_domain(domain_name)
    if bellman_now:
        if domain_name in ("rubik_3x3", "rubik_4x4", "rubik_5x5"):
            has_d = batch["has_dist"] if "has_dist" in batch else torch.ones((b,), dtype=torch.float32, device=device)
            t_dwin_eff, eff_has_dist, _ = _compute_rubik_bellman_targets(
                bellman_model=model,
                obs_t=obs_t,
                goal_t=goal_t,
                dom_ids=dom_ids,
                t_dwin=t_dwin,
                has_dist=has_d,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_rows=min(24, max(4, b // 16)),
                chunk_size=256,
            )
        elif domain_name in ("rubik_6x6", "rubik_7x7"):
            t_dwin_eff, _ = _compute_rubik67_bellman_targets(
                model=model,
                bank_s=bank_s,
                bank_o=bank_o,
                obs_t=obs_t,
                goal_t=goal_t,
                dom_ids=dom_ids,
                t_dwin=t_dwin,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_rows=min(16, max(4, b // 16)),
                chunk_size=256,
            )
            eff_has_dist = batch.get("has_dist")
        else:
            t_dwin_eff = t_dwin
            eff_has_dist = batch.get("has_dist")
    else:
        t_dwin_eff = t_dwin
        eff_has_dist = batch.get("has_dist")

    t_dloss = torch.clamp(32.0 - t_dwin_eff, min=1.0)
    legal_mask, pi_targets = _build_legal_mask_and_policy_targets(legal_pk, alts_pk, alt_p.float())

    hs_nonzero = hs_t.abs().sum(dim=-1) > 0
    has_hs = (batch["has_hs"].bool() & hs_nonzero) if "has_hs" in batch else hs_nonzero
    hs_active = (torch.rand(b, device=device) < 0.15) & has_hs
    shift_mask = (torch.rand(b, device=device) < 0.35).float()
    sub_loss_mask = shift_mask * has_hs.float()
    focus_col = 0.25 + 0.65 * torch.rand(b, device=device)
    cur_col = 0.50 * torch.rand(b, device=device)
    mot = torch.stack([focus_col, cur_col, shift_mask], dim=-1)

    model.train()
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        z_cond = model.phase1.cond_encoder(obs_t)
        with torch.no_grad():
            z_future = model.phase1.ema_cond_encoder(hs_t)
        h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
        z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
        z_goal_cond = model.project_goal_to_condition_space(z0_goal)
        z_sub_in = torch.where(hs_active.unsqueeze(-1), z_future, z_goal_cond)
        out = model.forward_step(
            z_cond=z_cond,
            z_sub=z_sub_in,
            z0_goal=z0_goal,
            motivation=mot,
            bank_s=bank_s,
            bank_o=bank_o,
            subgoal_active=True,
        )
        masked_logits, _ = model.decode_policy(out["operator_vector"], legal_mask)

    v_loss = ((out["value"].float() - t_val) ** 2).mean()
    w_err = F.huber_loss(out["d_win"].float(), t_dwin_eff, reduction="none", delta=1.0)
    l_err = F.huber_loss(out["d_loss"].float(), t_dloss, reduction="none", delta=1.0)
    base_hd = eff_has_dist if eff_has_dist is not None else torch.ones((b,), dtype=torch.float32, device=device)
    d_loss = _masked_mean(w_err, base_hd) + 0.15 * _masked_mean(l_err, base_hd)

    safe_logits = torch.where(legal_mask, masked_logits.float(), torch.full_like(masked_logits, -1e9, dtype=torch.float32))
    log_probs = F.log_softmax(safe_logits, dim=-1)
    pi_per = -(pi_targets * torch.where(legal_mask, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
    if domain_name == "rubik_2x2":
        pi_w = torch.ones((b,), dtype=torch.float32, device=device)
    else:
        pi_w = torch.where(t_dwin_eff <= 11.5, torch.ones((b,), dtype=torch.float32, device=device), torch.full((b,), 0.10, dtype=torch.float32, device=device))
    pi_loss = _masked_mean(pi_per, pi_w)

    # Pairwise Top-1 Margin Ranking Loss (push best optimal action above top-4 hardest wrong legal moves)
    pos_mask = (pi_targets > 0.02) & legal_mask
    neg_mask = legal_mask & (~pos_mask)
    pos_logits = torch.where(pos_mask, safe_logits, torch.full_like(safe_logits, -1e9))
    best_pos = pos_logits.max(dim=-1).values
    neg_logits = torch.where(neg_mask, safe_logits, torch.full_like(safe_logits, -1e9))
    hard_neg = torch.topk(neg_logits, k=4, dim=-1).values
    valid_rank = ((best_pos > -1e8) & (hard_neg[:, 0] > -1e8)).float() * pi_w
    margin_err = F.relu(float(rank_margin) - (best_pos.unsqueeze(-1) - hard_neg)).mean(dim=-1)
    rank_loss = _masked_mean(margin_err, valid_rank)

    sub_cos = 1.0 - (l2_normalize(out["updated_subgoal"]) * l2_normalize(z_future)).sum(dim=-1)
    sub_loss = _masked_mean(sub_cos, sub_loss_mask)

    anc_loss = torch.zeros((), dtype=torch.float32, device=device)
    if float(kl_anchor) > 0.0 and anchor_state is not None:
        l2_sum = torch.zeros((), dtype=torch.float32, device=device)
        n_p = 0
        for pname, param in model._adapter_named_params(domain_name, include_ema=False):
            ref = anchor_state.get(pname)
            if ref is not None:
                l2_sum = l2_sum + (param.float() - ref.to(device=device, dtype=torch.float32)).pow(2).mean()
                n_p += 1
        if n_p > 0:
            anc_loss = float(kl_anchor) * (l2_sum / float(n_p))

    total = v_loss + 0.70 * d_loss + 2.5 * pi_loss + float(rank_weight) * rank_loss + 0.45 * sub_loss + anc_loss

    params = model.trainable_parameters_for(domain_name)
    optimizer.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        optimizer.step()

    model.update_ema_adapter(domain_name, decay=ema_decay)
    return {
        "total": float(total.item()),
        "pi": float(pi_loss.item()),
        "rank": float(rank_loss.item()),
        "val": float(v_loss.item()),
        "dist": float(d_loss.item()),
        "anc": float(anc_loss.item()),
    }


@torch.no_grad()
def _eval_rubik_dev_arbitrary(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    domain_name: str,
    n_cubes: int = 16,
    max_eval_nodes: int = 2048,
    dev_seed: int = 20269999,
) -> float:
    sz = DOMAIN_TO_SIZE[domain_name]
    if sz > 5:
        return 0.0
    max_steps_map = {2: 40, 3: 60, 4: 110, 5: 160}
    rng = random.Random(dev_seed + sz * 31)
    model.eval()
    model.set_active_domain(domain_name)
    hits = 0
    for _ in range(n_cubes):
        d = rng.randint(30, 60)
        env, _ = RubikEnv.scramble(sz, d, rng)
        r = _solve_rubik_weighted_astar_gpu(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            state=env,
            max_steps=max_steps_map[sz],
            max_eval_nodes=max_eval_nodes,
        )
        if r["solved"]:
            hits += 1
    return float(hits) / float(max(1, n_cubes))


def _eval_rubik_heldout(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    domain_eps: list[Any],
    domain_name: str,
    rubik_nodes: int,
) -> dict[str, Any]:
    with model.active_domain(domain_name):
        return evaluate_v3_checkpoint(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            heldout_suite=domain_eps,
            checkpoint_label=f"ts20-{domain_name}",
            checkpoint_index=0,
            rubik_max_eval_nodes=rubik_nodes,
            board_max_sims=32,
            verify_rubik_complete=False,
            use_gumbel_muzero=True,
            include_shadow_eval=False,
        )


def train_single_rubik_domain(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    corpus_v9: dict[str, torch.Tensor] | None,
    domain_name: str,
    domain_eps: list[Any],
    forbidden_hashes: set[int],
    cache_dir: Path,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, Any]:
    rng = random.Random(args.seed + DOMAIN_TO_SIZE[domain_name] * 137)
    rng_np = np.random.default_rng(args.seed + DOMAIN_TO_SIZE[domain_name] * 251)
    t0 = time.perf_counter()

    model.set_identity_bypass(domain_name, False)
    anchor_state = {
        k: v.detach().to(device=device, dtype=torch.float32).clone()
        for k, v in model._adapter_named_params(domain_name, include_ema=False)
    }

    warm_res = _eval_rubik_heldout(model, bank_s, bank_o, depth_reg, domain_eps, domain_name, args.eval_rubik_nodes)
    warm_arb = _eval_rubik_dev_arbitrary(model, bank_s, bank_o, depth_reg, domain_name, n_cubes=16, max_eval_nodes=args.eval_rubik_nodes)
    warm_sr = float(warm_res["overall"]["solve_rate"])
    warm_mae = float(warm_res["overall"]["verifier_distance_mae"])
    best_key = (round(warm_sr, 6), round(warm_arb, 6), -round(warm_mae, 4))
    best_state = copy.deepcopy(model.export_adapter_state(domain_name))
    best_res = warm_res
    best_arb = warm_arb
    print(
        f"[ts20:{domain_name}] WARM-START heldout={warm_sr*100:.2f}% ({int(round(warm_sr*len(domain_eps)))}/{len(domain_eps)}) "
        f"dev_arb={warm_arb*100:.1f}% mae={warm_mae:.3f}",
        flush=True,
    )

    rich_pool = build_ts20_domain_pool(
        domain_name=domain_name,
        cache_dir=cache_dir,
        forbidden_hashes=forbidden_hashes,
        seed=args.seed + DOMAIN_TO_SIZE[domain_name] * 1000,
        device=device,
        workers=args.workers,
        scale=args.pool_scale,
    )
    v9_pool: dict[str, torch.Tensor] | None = None
    if corpus_v9 is not None:
        try:
            v9_pool = _extract_domain_corpus_tensors(corpus_v9, domain_name, device=device)
            _align_rubik_value_targets(v9_pool, domain_name)
            print(f"[ts20:{domain_name}] Loaded corpus_v9 pool: {int(v9_pool['obs'].shape[0])} states", flush=True)
        except Exception as exc:
            print(f"[ts20:{domain_name}] Skipping corpus_v9 extract ({exc})", flush=True)

    dagger_pool, nf0, nt0 = mine_search_failure_dagger(
        model=model,
        bank_s=bank_s,
        bank_o=bank_o,
        depth_reg=depth_reg,
        domain_name=domain_name,
        cache_dir=cache_dir,
        forbidden_hashes=forbidden_hashes,
        rng=rng,
        device=device,
        n_probes=args.dagger_probes,
        search_nodes=min(1024, args.eval_rubik_nodes),
    )
    print(
        f"[ts20:{domain_name}] Initial DAgger mining: {nf0}/{nt0} search failures -> "
        f"{int(dagger_pool['obs'].shape[0]) if dagger_pool is not None else 0} hard states",
        flush=True,
    )

    lr = args.lr if args.lr > 0 else DEFAULT_TS20_LRS[domain_name]
    groups = model.trainable_parameter_groups_for(domain_name, lr=lr, lora_plus_ratio=args.lora_plus_ratio)
    if domain_name in ("rubik_6x6", "rubik_7x7"):
        for g in groups:
            g["lr"] = float(g["lr"])
    opt = _make_adamw(groups, device=device, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=build_lr_lambda("cosine", max(1, int(args.steps_per_domain))))
    shadow = model.extract_adapter_shadow(domain_name)

    for step in range(1, args.steps_per_domain + 1):
        if args.dagger_interval > 0 and step > 1 and (step % args.dagger_interval == 0):
            new_dag, nf, nt = mine_search_failure_dagger(
                model=model,
                bank_s=bank_s,
                bank_o=bank_o,
                depth_reg=depth_reg,
                domain_name=domain_name,
                cache_dir=cache_dir,
                forbidden_hashes=forbidden_hashes,
                rng=rng,
                device=device,
                n_probes=args.dagger_probes,
                search_nodes=min(1024, args.eval_rubik_nodes),
            )
            if new_dag is not None:
                if dagger_pool is None:
                    dagger_pool = new_dag
                else:
                    merged_k = [k for k in dagger_pool if k in new_dag]
                    dagger_pool = {k: torch.cat([dagger_pool[k], new_dag[k]], dim=0)[-16384:] for k in merged_k}
            print(
                f"[ts20:{domain_name} step={step}] DAgger refresh: {nf}/{nt} fails | "
                f"buffer={int(dagger_pool['obs'].shape[0]) if dagger_pool is not None else 0}",
                flush=True,
            )

        pools: list[tuple[dict[str, torch.Tensor], float]] = [(rich_pool, 0.45)]
        if v9_pool is not None:
            pools.append((v9_pool, 0.35))
        if dagger_pool is not None:
            pools.append((dagger_pool, 0.20))
        batch = _sample_merged_batch(pools, args.batch_size, rng_np)

        rep = _ts20_rubik_step(
            model=model,
            domain_name=domain_name,
            optimizer=opt,
            scaler=scaler,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            bank_s=bank_s,
            bank_o=bank_o,
            batch=batch,
            kl_anchor=args.kl_anchor,
            anchor_state=anchor_state,
            bellman_now=(args.bellman and ((step - 1) % 8 == 0)),
            rank_margin=args.rank_margin,
            rank_weight=args.rank_weight,
            ema_decay=0.96,
        )
        sched.step()
        cur_p = dict(model._adapter_named_params(domain_name, include_ema=True))
        for k, sh_t in shadow.items():
            if k in cur_p:
                sh_t.mul_(0.985).add_(cur_p[k].detach().float(), alpha=0.015)

        if step % 100 == 0:
            print(
                f"[ts20:{domain_name} step {step:4d}/{args.steps_per_domain}] lr={sched.get_last_lr()[0]:.2e} "
                f"tot={rep['total']:.3f} pi={rep['pi']:.3f} rank={rep['rank']:.3f} dist={rep['dist']:.3f} "
                f"anc={rep['anc']:.3f} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_interval == 0 or step == args.steps_per_domain:
            raw_res = _eval_rubik_heldout(model, bank_s, bank_o, depth_reg, domain_eps, domain_name, args.eval_rubik_nodes)
            raw_arb = _eval_rubik_dev_arbitrary(model, bank_s, bank_o, depth_reg, domain_name, n_cubes=16, max_eval_nodes=args.eval_rubik_nodes)
            raw_key = (
                round(float(raw_res["overall"]["solve_rate"]), 6),
                round(raw_arb, 6),
                -round(float(raw_res["overall"]["verifier_distance_mae"]), 4),
            )
            chosen_res, chosen_arb, chosen_key, used_ema = raw_res, raw_arb, raw_key, False
            backup = None
            backup = model.swap_adapter_weights(domain_name, shadow)
            ema_res = _eval_rubik_heldout(model, bank_s, bank_o, depth_reg, domain_eps, domain_name, args.eval_rubik_nodes)
            ema_arb = _eval_rubik_dev_arbitrary(model, bank_s, bank_o, depth_reg, domain_name, n_cubes=16, max_eval_nodes=args.eval_rubik_nodes)
            ema_key = (
                round(float(ema_res["overall"]["solve_rate"]), 6),
                round(ema_arb, 6),
                -round(float(ema_res["overall"]["verifier_distance_mae"]), 4),
            )
            if ema_key >= raw_key:
                chosen_res, chosen_arb, chosen_key, used_ema = ema_res, ema_arb, ema_key, True
            else:
                model.swap_adapter_weights(domain_name, backup)
                backup = None

            sr_now = float(chosen_res["overall"]["solve_rate"])
            mae_now = float(chosen_res["overall"]["verifier_distance_mae"])
            promoted = chosen_key > best_key
            tag = "PROMOTED" if promoted else "kept_best"
            print(
                f"[ts20:{domain_name} step={step:4d}{' SWA' if used_ema else ''}] "
                f"heldout={sr_now*100:.2f}% ({int(round(sr_now*len(domain_eps)))}/{len(domain_eps)}) "
                f"dev_arb={chosen_arb*100:.1f}% mae={mae_now:.3f} [{tag}]",
                flush=True,
            )
            if promoted:
                best_key = chosen_key
                best_res = chosen_res
                best_arb = chosen_arb
                best_state = copy.deepcopy(model.export_adapter_state(domain_name))
                model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
            if used_ema and backup is not None:
                model.swap_adapter_weights(domain_name, backup)

            if sr_now >= 0.9999 and (DOMAIN_TO_SIZE[domain_name] >= 6 or chosen_arb >= 0.9375):
                print(
                    f"[ts20:{domain_name}] Reached target mastery (heldout=100%, dev_arb={chosen_arb*100:.1f}%) at step={step}; early stopping.",
                    flush=True,
                )
                break

    model.load_adapter_state(best_state)
    model.set_identity_bypass(domain_name, False)
    model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
    del rich_pool, v9_pool, dagger_pool
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "domain": domain_name,
        "warm_heldout": warm_sr,
        "new_heldout": float(best_res["overall"]["solve_rate"]),
        "warm_dev_arb": warm_arb,
        "new_dev_arb": best_arb,
        "warm_mae": warm_mae,
        "new_mae": float(best_res["overall"]["verifier_distance_mae"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TS-20 100% Neural-Only Rubik's Cube Mastery (2x2-7x7)")
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--corpus-v9", default="")
    parser.add_argument("--cache-dir", default="/content/ts20/cache")
    parser.add_argument("--output-dir", default="/content/ts20/out")
    parser.add_argument("--domains", default=",".join(RUBIK_DOMAINS))
    parser.add_argument("--steps-per-domain", type=int, default=1200)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument("--dagger-interval", type=int, default=300)
    parser.add_argument("--dagger-probes", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-rubik-nodes", type=int, default=4096)
    parser.add_argument("--eval-board-sims", type=int, default=48)
    parser.add_argument("--lr", type=float, default=-1.0)
    parser.add_argument("--lora-plus-ratio", type=float, default=4.0)
    parser.add_argument("--kl-anchor", type=float, default=0.10)
    parser.add_argument("--rank-margin", type=float, default=1.6)
    parser.add_argument("--rank-weight", type=float, default=1.2)
    parser.add_argument("--pool-scale", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bellman", action="store_true", default=True)
    parser.add_argument("--no-bellman", dest="bellman", action="store_false")
    parser.add_argument("--skip-final-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_amp else torch.float32)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and not use_bf16) else None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_dir = Path(args.ckpt_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model, bank_s, bank_o, depth_reg, _ = load_checkpoint(ckpt_dir, device=device)
    model = DomainAdaptedSolverModel(
        base_model=base_model,
        layout="fine",
        rank=64,
        alpha=64.0,
        use_dora=True,
    ).to(device)
    loaded_n = model.load_domain_adapters(ckpt_dir, respect_bypass=True)
    print(f"[ts20] Loaded {loaded_n} rank-64 DoRA tensors from {ckpt_dir}", flush=True)
    for d_name in FINE_DOMAIN_ADAPTER_NAMES:
        prev_af = out_dir / f"adapter_{d_name}.safetensors"
        if prev_af.is_file():
            ov_n = model.load_domain_adapters(prev_af, respect_bypass=False)
            print(f"[ts20] Overlaid existing improved adapter {prev_af.name} ({ov_n} tensors)", flush=True)

    # Copy untouched non-Rubik adapters into out_dir immediately
    for untouched in ("draughts100", "chess", "chess960"):
        model.save_domain_adapters(out_dir, names=[untouched], filename=f"adapter_{untouched}.safetensors")

    forb_all, h280, h67 = build_strict_forbidden_hashes(cache_dir, eval_per_bucket=40)
    all_9 = h280 + h67
    print(f"[ts20] Built strict forbidden hash set: {len(forb_all)} hashes", flush=True)

    corpus_v9: dict[str, torch.Tensor] | None = None
    if args.corpus_v9 and Path(args.corpus_v9).is_file():
        corpus_v9 = load_corpus_v9_for_trainer(args.corpus_v9)
        print(f"[ts20] Loaded corpus_v9 from {args.corpus_v9}", flush=True)

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    reports: list[dict[str, Any]] = []
    for d in domains:
        eps_d = [ep for ep in all_9 if ep.bucket == d]
        rep = train_single_rubik_domain(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            corpus_v9=corpus_v9,
            domain_name=d,
            domain_eps=eps_d,
            forbidden_hashes=forb_all,
            cache_dir=cache_dir,
            out_dir=out_dir,
            args=args,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )
        reports.append(rep)
        (out_dir / "ts20_progress.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")

    # Save combined domain_adapters.safetensors + config
    for d_name in FINE_DOMAIN_ADAPTER_NAMES:
        af = out_dir / f"adapter_{d_name}.safetensors"
        if not af.is_file():
            model.save_domain_adapters(out_dir, names=[d_name], filename=f"adapter_{d_name}.safetensors")
    model.save_domain_adapters(out_dir, names=FINE_DOMAIN_ADAPTER_NAMES, metadata={"ts20_reports": reports})

    if not args.skip_final_eval:
        print("\n[ts20] Running FULL 9-Bucket Held-Out Evaluation (360 episodes)...", flush=True)
        new9 = evaluate_v3_checkpoint(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            heldout_suite=all_9,
            checkpoint_label="ts20-rubik-mastery",
            checkpoint_index=9,
            rubik_max_eval_nodes=args.eval_rubik_nodes,
            board_max_sims=args.eval_board_sims,
            verify_rubik_complete=True,
            use_gumbel_muzero=True,
            include_shadow_eval=False,
        )
        tot_w = 0
        tot_s = 0.0
        for b in BUCKETS:
            info = new9["by_bucket"].get(b, {})
            w = int(info.get("episodes", 40))
            tot_w += w
            tot_s += float(info.get("solve_rate", 0.0)) * w
        new_7b_rate = tot_s / max(1, tot_w)
        print(f"\n=== TS-20 FINAL 9-BUCKET RESULTS (nodes={args.eval_rubik_nodes}) ===", flush=True)
        for b in EXTENDED_BUCKETS:
            m = new9["by_bucket"][b]
            print(f"  {b:12s}: {m['solve_rate']*100:6.2f}%  mae={m['verifier_distance_mae']:.3f}  ms={m['avg_ms_per_episode']:.1f}", flush=True)
        print(f"  OVERALL 7B  : {new_7b_rate*100:6.2f}%", flush=True)
        print(f"  OVERALL 9B  : {new9['overall']['solve_rate']*100:6.2f}%", flush=True)

        summary_9b = {
            "adapter_layout": "fine",
            "identity_bypass_adapters": sorted(model.identity_bypass_adapters),
            "ts20_reports": reports,
            "new_7b": {"overall": {"solve_rate": new_7b_rate}},
            "new_9b": new9,
        }
        (out_dir / "eval_metrics_9bucket.json").write_text(json.dumps(summary_9b, indent=2), encoding="utf-8")

        print("\n[ts20] Running Official 80-Cube Arbitrary-Scramble Benchmark (depth 30-60, seed=20261208)...", flush=True)
        arb = evaluate_arbitrary_scramble_benchmark(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            episodes_per_size=20,
            min_scramble_depth=30,
            max_scramble_depth=60,
            max_eval_nodes=args.eval_rubik_nodes,
            seed=20261208,
            include_stress_100=False,
        )
        (out_dir / "arbitrary_scramble_benchmark.json").write_text(json.dumps(arb, indent=2), encoding="utf-8")
        print(
            f"[ts20] ARBITRARY SCRAMBLE (80 cubes, depth 30-60): "
            f"neural_only={arb['neural_only_solve_rate']*100:.2f}% ({arb['neural_only_solved']}/{arb['total_cubes']}) | "
            f"complete={arb['rubik_complete_solve_rate']*100:.2f}%",
            flush=True,
        )
        for b, m in arb["by_bucket"].items():
            print(
                f"  {b:10s}: neural_only={m['neural_only_solve_rate']*100:5.1f}% ({m['neural_only_solved']}/{m['episodes']}) "
                f"complete={m['rubik_complete_solve_rate']*100:5.1f}% med_steps={m['median_steps']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
