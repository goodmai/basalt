from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from corpus_v3 import (
    BUCKETS,
    EXTENDED_BUCKETS,
    MAX_LEGAL_PACK,
    build_fixed_eval_suite,
    build_or_load_heldout_280,
    build_or_load_rubik_6x6_7x7_heldout,
)
from corpus_v6_state_model import (
    V6_ALT_WIDTH,
    compute_canonical_state_hash,
    pack_v6_policy_targets,
)
from corpus_v8 import extract_v8_forbidden_hashes, load_corpus_v8_for_trainer
from domain_adapters import (
    ADAPTER_TO_BUCKETS,
    BUCKET_TO_ADAPTER,
    DOMAIN_ADAPTER_NAMES,
    DomainAdaptedSolverModel,
)
from envs_unified import (
    ACTION_COUNT,
    GOAL_LENGTH,
    OBS_LENGTH,
    RubikEnv,
    _build_rubik_tables,
    generate_chess_puzzle,
    generate_draughts100_puzzle,
    solve_draughts100_qsearch,
)
from eval_metrics_10 import evaluate_draughts100_hard_shadow, evaluate_v3_checkpoint
from rubik2x2_bfs_oracle import build_or_load_2x2_bfs_table, query_canonical_coord_with_rotation, sample_2x2_stratified_coords
from rubik_complete_solver import _normalize_unified_moves, commuting_first_moves, solve_rubik_3x3_complete
from solver_model import l2_normalize, load_checkpoint, nnue_interpolated_target_and_loss, rms_norm0
from train_solver_v3 import (
    _build_legal_mask_and_policy_targets,
    _compute_rubik_bellman_targets,
    _make_adamw,
    _masked_mean,
    build_lr_lambda,
)

DEFAULT_DOMAIN_LRS: dict[str, float] = {
    "rubik_2x2": 2.0e-4,
    "rubik_3x3_5x5": 2.0e-4,
    "rubik_6x6_7x7": 4.0e-4,
    "draughts100": 1.0e-4,
    "chess_and_960": 1.2e-4,
}


def _pack_rubik67_legal(legal: list[int], alts: list[int]) -> np.ndarray:
    arr = np.full((MAX_LEGAL_PACK,), -1, dtype=np.int16)
    seen: set[int] = set()
    ordered: list[int] = []
    for a in alts + legal:
        ia = int(a)
        if ia >= 0 and ia not in seen:
            seen.add(ia)
            ordered.append(ia)
        if len(ordered) >= MAX_LEGAL_PACK:
            break
    if ordered:
        arr[: len(ordered)] = np.asarray(ordered, dtype=np.int16)
    return arr


@lru_cache(maxsize=4)
def _get_rubik67_gpu_tables(device_str: str) -> dict[int, dict[str, torch.Tensor]]:
    dev = torch.device(device_str)
    tables: dict[int, dict[str, torch.Tensor]] = {}
    for sz in (6, 7):
        moves, solved_stickers, valid_actions = _build_rubik_tables(sz)
        perms = torch.tensor([moves[a] for a in valid_actions], dtype=torch.long, device=dev)
        solved_t = torch.tensor(solved_stickers, dtype=torch.long, device=dev)
        tables[sz] = {
            "perms": perms,
            "solved": solved_t,
            "n_stickers": torch.tensor(len(solved_stickers), dtype=torch.long, device=dev),
        }
    return tables


@torch.no_grad()
def _compute_rubik67_bellman_targets(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    obs_t: torch.Tensor,
    goal_t: torch.Tensor,
    dom_ids: torch.Tensor,
    t_dwin: torch.Tensor,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_rows: int = 16,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, int]:
    device = obs_t.device
    eff_dwin = t_dwin.clone()
    rows = torch.nonzero((dom_ids == 7) | (dom_ids == 8), as_tuple=False).squeeze(-1)
    if rows.numel() == 0:
        return eff_dwin, 0
    if rows.numel() > max_rows:
        perm = torch.randperm(rows.numel(), device=device)[:max_rows]
        rows = rows[perm]

    tables = _get_rubik67_gpu_tables(str(device))
    model.eval()
    meta_cpu = torch.stack([rows, dom_ids[rows]], dim=-1).detach().cpu().tolist()
    by_sz: dict[int, list[int]] = {}
    for r_i, d_i in meta_cpu:
        sz = 6 if int(d_i) == 7 else 7
        by_sz.setdefault(sz, []).append(int(r_i))
    if not by_sz:
        return eff_dwin, 0

    sel_goals = goal_t[rows]
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        h_goal_b = model.phase1.goal_encoder.encode_goal_tokens(sel_goals)
        z0_goal_b = rms_norm0(torch.mean(h_goal_b, dim=1))
        zs_sel = model.project_goal_to_condition_space(z0_goal_b)

    row_to_pos = {int(r): idx for idx, r in enumerate(rows.detach().cpu().tolist())}
    obs_len = int(obs_t.shape[1])
    child_obs_chunks: list[torch.Tensor] = []
    child_zs_chunks: list[torch.Tensor] = []
    group_meta: list[tuple[torch.Tensor, int, torch.Tensor, int]] = []
    tot_rows = 0

    for sz, row_list in by_sz.items():
        tbl = tables[sz]
        perms = tbl["perms"]
        solved_t = tbl["solved"]
        n_stk = int(solved_t.shape[0])
        n_pairs = n_stk // 2
        k_acts = int(perms.shape[0])
        m = len(row_list)
        tot_rows += m

        idx_t = torch.tensor(row_list, dtype=torch.long, device=device)
        pos_t = torch.tensor([row_to_pos[r] for r in row_list], dtype=torch.long, device=device)

        packed = obs_t[idx_t, 2 : 2 + n_pairs].long() - 8
        s0 = (packed // 6) + 1
        s1 = (packed % 6) + 1
        st_unpacked = torch.stack([s0, s1], dim=-1).reshape(m, n_stk)
        next_stk = st_unpacked.unsqueeze(1).expand(m, k_acts, n_stk).gather(
            2, perms.unsqueeze(0).expand(m, k_acts, n_stk)
        )
        child_solved = (next_stk == solved_t.view(1, 1, n_stk)).all(dim=-1)

        next_pairs = next_stk.reshape(m, k_acts, n_pairs, 2)
        next_toks = 8 + (next_pairs[:, :, :, 0] - 1) * 6 + (next_pairs[:, :, :, 1] - 1)

        child_obs = torch.zeros((m * k_acts, obs_len), dtype=torch.long, device=device)
        child_obs[:, 0] = obs_t[idx_t, 0].repeat_interleave(k_acts)
        child_obs[:, 1] = obs_t[idx_t, 1].repeat_interleave(k_acts)
        child_obs[:, 2 : 2 + n_pairs] = next_toks.reshape(m * k_acts, n_pairs)

        child_obs_chunks.append(child_obs)
        child_zs_chunks.append(zs_sel[pos_t].repeat_interleave(k_acts, dim=0))
        group_meta.append((idx_t, k_acts, child_solved, m))

    all_c_obs = torch.cat(child_obs_chunks, dim=0)
    all_c_zs = torch.cat(child_zs_chunks, dim=0)
    total_c = int(all_c_obs.shape[0])
    all_d = torch.empty((total_c,), dtype=torch.float32, device=device)
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        for off in range(0, total_c, max(64, int(chunk_size))):
            c_o = all_c_obs[off : off + chunk_size]
            c_z = all_c_zs[off : off + chunk_size]
            z_ch = model.phase1.ema_cond_encoder(c_o)
            z_t_c, z_t_s, delta_c = model.phase1.cross_synth(z_ch, c_z.unsqueeze(1))
            _, d_c, _ = model.verifier(z_t_c, z_t_s, delta_c)
            all_d[off : off + chunk_size] = d_c.float()

    cursor = 0
    for idx_t, k_acts, child_solved, m in group_meta:
        span = m * k_acts
        d_mat = torch.where(child_solved, torch.zeros_like(all_d[cursor : cursor + span].reshape(m, k_acts)), all_d[cursor : cursor + span].reshape(m, k_acts))
        cursor += span
        best_next = torch.clamp(1.0 + d_mat.min(dim=-1).values, min=1.0, max=32.0)
        cur_val = eff_dwin[idx_t]
        eff_dwin[idx_t] = 0.55 * cur_val + 0.45 * torch.minimum(best_next, cur_val + 1.0)
    return eff_dwin, tot_rows


def _build_rubik67_dataset(
    n_samples: int,
    forbidden_hashes: set[int],
    seed: int = 20261206,
    max_depth: int = 12,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    rng = random.Random(seed)
    n = max(16, int(n_samples))
    obs = np.zeros((n, OBS_LENGTH), dtype=np.uint8)
    hs = np.zeros((n, OBS_LENGTH), dtype=np.uint8)
    goal = np.zeros((n, GOAL_LENGTH), dtype=np.uint8)
    legal = np.full((n, MAX_LEGAL_PACK), -1, dtype=np.int16)
    alts = np.full((n, V6_ALT_WIDTH), -1, dtype=np.int16)
    alt_p = np.zeros((n, V6_ALT_WIDTH), dtype=np.float32)
    val = np.zeros((n,), dtype=np.float32)
    dist = np.zeros((n,), dtype=np.float32)
    has_hs = np.ones((n,), dtype=bool)
    dom = np.zeros((n,), dtype=np.int64)

    i = 0
    while i < n:
        sz = 6 if (i % 2 == 0) else 7
        d = rng.randint(1, max(2, max_depth))
        env, inv_sol = RubikEnv.scramble(sz, d, rng)
        sol = _normalize_unified_moves(inv_sol, sz) or inv_sol
        o_arr = np.asarray(env.encode_obs(), dtype=np.uint8)
        if forbidden_hashes and compute_canonical_state_hash(o_arr) in forbidden_hashes:
            continue
        comm = commuting_first_moves(sol, size=sz) or [sol[0]]
        if comm[0] != sol[0]:
            comm = [sol[0]] + [a for a in comm if a != sol[0]]
        scored = [(a, 1.0) for a in comm[:V6_ALT_WIDTH]]
        a_pk, p_pk = pack_v6_policy_targets(scored, already_probs=True)
        fut = env.clone()
        for step_a in sol[: min(8, max(1, len(sol) // 2))]:
            fut.step(step_a)
        rem = min(32.0, float(len(sol)))

        obs[i] = o_arr
        hs[i] = np.asarray(fut.encode_obs(), dtype=np.uint8)
        goal[i] = np.asarray(env.encode_goal(solver_to_move=True), dtype=np.uint8)
        legal[i] = _pack_rubik67_legal(env.legal_actions(), comm)
        alts[i] = a_pk
        alt_p[i] = p_pk.astype(np.float32)
        val[i] = float(max(-1.0, 1.0 - 2.0 * rem / 24.0))
        dist[i] = rem
        has_hs[i] = not fut.is_solved
        dom[i] = 7 if sz == 6 else 8
        i += 1

    return {
        "obs": torch.from_numpy(obs).long().to(device),
        "hs": torch.from_numpy(hs).long().to(device),
        "goal": torch.from_numpy(goal).long().to(device),
        "legal": torch.from_numpy(legal).long().to(device),
        "alts": torch.from_numpy(alts).long().to(device),
        "alt_p": torch.from_numpy(alt_p).float().to(device),
        "val": torch.from_numpy(val).float().to(device),
        "dist": torch.from_numpy(dist).float().to(device),
        "is_2p": torch.zeros((n,), dtype=torch.float32, device=device),
        "is_tac": torch.zeros((n,), dtype=torch.float32, device=device),
        "has_hs": torch.from_numpy(has_hs).bool().to(device),
        "has_dist": torch.ones((n,), dtype=torch.float32, device=device),
        "dom": torch.from_numpy(dom).long().to(device),
    }


def _extract_domain_corpus_tensors(
    corpus: dict[str, torch.Tensor],
    domain_name: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    dom_raw = corpus["p2_dom"].long()
    if domain_name == "rubik_2x2":
        mask = dom_raw == 0
    elif domain_name == "rubik_3x3_5x5":
        mask = (dom_raw >= 1) & (dom_raw <= 3)
    elif domain_name == "draughts100":
        mask = dom_raw == 6
    elif domain_name == "chess_and_960":
        mask = (dom_raw == 4) | (dom_raw == 5)
    else:
        raise ValueError(f"Unsupported corpus extraction domain: {domain_name}")

    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        raise ValueError(f"No rows found in corpus for domain '{domain_name}'")

    key_map = (
        ("p2_obs", "obs", torch.long),
        ("p2_hs", "hs", torch.long),
        ("p2_goal", "goal", torch.long),
        ("p2_legal", "legal", torch.long),
        ("p2_alts", "alts", torch.long),
        ("p2_alt_p", "alt_p", torch.float32),
        ("p2_val", "val", torch.float32),
        ("p2_dist", "dist", torch.float32),
        ("p2_2p", "is_2p", torch.float32),
        ("p2_tac", "is_tac", torch.float32),
        ("p2_has_hs", "has_hs", torch.bool),
        ("p2_has_dist", "has_dist", torch.float32),
        ("p2_dom", "dom", torch.long),
        ("p2_cp_eval", "cp_eval", torch.float32),
        ("p2_wdl_z", "wdl_z", torch.float32),
        ("p2_is_quiet", "is_quiet", torch.bool),
        ("p2_is_endgame_mlh", "is_endgame_mlh", torch.bool),
        ("p2_is_opponent_child", "is_opponent_child", torch.bool),
    )
    out: dict[str, torch.Tensor] = {}
    for src, dst, dt in key_map:
        if src in corpus:
            out[dst] = corpus[src][idx].to(device=device, dtype=dt)
    return out


def _items_to_batch_tensors(items: list[dict[str, Any]], max_alts: int, device: torch.device) -> dict[str, torch.Tensor]:
    n = len(items)
    obs = np.zeros((n, OBS_LENGTH), dtype=np.int64)
    hs = np.zeros((n, OBS_LENGTH), dtype=np.int64)
    goal = np.zeros((n, GOAL_LENGTH), dtype=np.int64)
    legal = np.full((n, MAX_LEGAL_PACK), -1, dtype=np.int64)
    alts = np.full((n, max_alts), -1, dtype=np.int64)
    alt_p = np.zeros((n, max_alts), dtype=np.float32)
    val = np.zeros((n,), dtype=np.float32)
    dist = np.zeros((n,), dtype=np.float32)
    is_2p = np.zeros((n,), dtype=np.float32)
    is_tac = np.zeros((n,), dtype=np.float32)
    has_hs = np.zeros((n,), dtype=bool)
    has_dist = np.ones((n,), dtype=np.float32)
    dom = np.zeros((n,), dtype=np.int64)
    is_opp = np.zeros((n,), dtype=bool)

    for i, it in enumerate(items):
        obs[i] = it["obs"][:OBS_LENGTH]
        hs[i] = it["hs"][:OBS_LENGTH]
        goal[i] = it["goal"][:GOAL_LENGTH]
        leg = it["legal"][:MAX_LEGAL_PACK]
        if leg:
            legal[i, : len(leg)] = leg
        pa = it.get("prob_alts") or [(a, 1.0 / max(1, len(it["alts"]))) for a in it["alts"][:max_alts]]
        for j, (act_id, prob_v) in enumerate(pa[:max_alts]):
            alts[i, j] = int(act_id)
            alt_p[i, j] = float(prob_v)
        val[i] = float(it["val"])
        dist[i] = float(it["dist"])
        is_2p[i] = 1.0 if it["is_2p"] else 0.0
        is_tac[i] = 1.0 if it["is_tac"] else 0.0
        has_hs[i] = bool(it.get("has_hs", True))
        has_dist[i] = 1.0 if it.get("has_dist", True) else 0.0
        dom[i] = int(it["domain_id"])
        is_opp[i] = bool(it.get("is_opponent_child", False))

    return {
        "obs": torch.from_numpy(obs).to(device),
        "hs": torch.from_numpy(hs).to(device),
        "goal": torch.from_numpy(goal).to(device),
        "legal": torch.from_numpy(legal).to(device),
        "alts": torch.from_numpy(alts).to(device),
        "alt_p": torch.from_numpy(alt_p).to(device),
        "val": torch.from_numpy(val).to(device),
        "dist": torch.from_numpy(dist).to(device),
        "is_2p": torch.from_numpy(is_2p).to(device),
        "is_tac": torch.from_numpy(is_tac).to(device),
        "has_hs": torch.from_numpy(has_hs).to(device),
        "has_dist": torch.from_numpy(has_dist).to(device),
        "dom": torch.from_numpy(dom).to(device),
        "cp_eval": torch.zeros((n,), dtype=torch.float32, device=device),
        "wdl_z": torch.clamp((torch.from_numpy(val).to(device) + 1.0) * 0.5, 0.0, 1.0),
        "is_quiet": torch.zeros((n,), dtype=torch.bool, device=device),
        "is_endgame_mlh": torch.zeros((n,), dtype=torch.bool, device=device),
        "is_opponent_child": torch.from_numpy(is_opp).to(device),
    }


def _is_forbidden_obs(obs_list: list[int], forbidden_hashes: set[int]) -> bool:
    if not forbidden_hashes:
        return False
    return compute_canonical_state_hash(np.asarray(obs_list, dtype=np.uint8)) in forbidden_hashes


def _generate_domain_online_batch(
    domain_name: str,
    count: int,
    rng: random.Random,
    cache_dir: Path,
    forbidden_hashes: set[int],
    max_alts: int,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    items: list[dict[str, Any]] = []
    if domain_name == "rubik_2x2":
        dist_tbl = build_or_load_2x2_bfs_table(cache_dir)
        attempts = 0
        while len(items) < count and attempts < 4:
            attempts += 1
            for coord, g in sample_2x2_stratified_coords(count, rng, cache_dir=cache_dir, frontier_focus=True):
                if len(items) >= count:
                    break
                info = query_canonical_coord_with_rotation(coord, g, dist_tbl)
                env = RubikEnv(size=2, stickers=info["stickers"])
                obs_v = env.encode_obs()
                if _is_forbidden_obs(obs_v, forbidden_hashes):
                    continue
                opt = info["optimal_moves"]
                if not opt:
                    continue
                p_uni = 1.0 / float(min(max_alts, len(opt)))
                fut = env.clone()
                for a in opt[: min(8, max(1, len(opt) // 2))]:
                    fut.step(a)
                rem = float(info["dist"])
                items.append(
                    {
                        "obs": obs_v,
                        "hs": fut.encode_obs() if not fut.is_solved else ([0] * OBS_LENGTH),
                        "goal": env.encode_goal(),
                        "legal": env.legal_actions(),
                        "alts": opt[:max_alts],
                        "prob_alts": [(a, p_uni) for a in opt[:max_alts]],
                        "has_hs": not fut.is_solved,
                        "val": max(-1.0, 1.0 - 2.0 * rem / 14.0),
                        "dist": rem,
                        "is_2p": False,
                        "is_tac": False,
                        "domain_id": 0,
                        "has_dist": True,
                    }
                )
    elif domain_name == "rubik_3x3_5x5":
        attempts = 0
        idx = 0
        while len(items) < count and attempts < count * 4:
            attempts += 1
            sz = (3, 4, 5)[idx % 3]
            idx += 1
            d_hi = 18 if sz == 3 else 15
            env, inv_sol = RubikEnv.scramble(sz, rng.randint(4, d_hi), rng)
            obs_v = env.encode_obs()
            if _is_forbidden_obs(obs_v, forbidden_hashes):
                continue
            sol = _normalize_unified_moves(inv_sol, sz) or inv_sol
            if sz == 3 and len(sol) >= 9:
                k_sol = solve_rubik_3x3_complete(env.stickers, target_length=21)
                if k_sol and len(k_sol) < len(sol):
                    sol = k_sol
            if not sol:
                continue
            alts = commuting_first_moves(sol, size=sz) or [sol[0]]
            if alts[0] != sol[0]:
                alts = [sol[0]] + [a for a in alts if a != sol[0]]
            p_uni = 1.0 / float(min(max_alts, len(alts)))
            fut = env.clone()
            for a in sol[: min(8, max(1, len(sol) // 2))]:
                fut.step(a)
            rem = min(32.0, float(len(sol)))
            items.append(
                {
                    "obs": obs_v,
                    "hs": fut.encode_obs() if not fut.is_solved else ([0] * OBS_LENGTH),
                    "goal": env.encode_goal(),
                    "legal": env.legal_actions(),
                    "alts": alts[:max_alts],
                    "prob_alts": [(a, p_uni) for a in alts[:max_alts]],
                    "has_hs": not fut.is_solved,
                    "val": max(-1.0, 1.0 - 2.0 * rem / 24.0),
                    "dist": rem,
                    "is_2p": False,
                    "is_tac": False,
                    "domain_id": sz - 2,
                    "has_dist": True,
                }
            )
    elif domain_name == "draughts100":
        attempts = 0
        while len(items) < count and attempts < count * 4:
            attempts += 1
            env, act, val_v, dist_v = generate_draughts100_puzzle(8, 18, rng, search_depth=3)
            obs_v = env.encode_obs()
            if _is_forbidden_obs(obs_v, forbidden_hashes):
                continue
            act_qs, val_qs = solve_draughts100_qsearch(env, depth=4, max_q_depth=6)
            if act_qs is not None:
                act = act_qs
                val_v = 1.0 if val_qs > 500.0 else float(max(-1.0, min(1.0, val_qs / 6.0)))
            fut = env.clone()
            fut.step(act)
            items.append(
                {
                    "obs": obs_v,
                    "hs": fut.encode_obs() if fut.outcome == "ongoing" else ([0] * OBS_LENGTH),
                    "goal": env.encode_goal(solver_to_move=True),
                    "legal": env.legal_actions(),
                    "alts": [act],
                    "prob_alts": [(act, 1.0)],
                    "has_hs": fut.outcome == "ongoing",
                    "val": float(max(-1.0, min(1.0, val_v))),
                    "dist": float(min(32.0, dist_v)),
                    "is_2p": True,
                    "is_tac": env.is_tactical(act),
                    "domain_id": 6,
                    "has_dist": True,
                }
            )
    elif domain_name == "rubik_6x6_7x7":
        return _build_rubik67_dataset(
            count, forbidden_hashes=forbidden_hashes, seed=rng.randint(1, 2_000_000_000), device=device
        )

    return _items_to_batch_tensors(items, max_alts=max_alts, device=device) if items else None


def _sample_domain_batch(
    data: dict[str, torch.Tensor],
    batch_size: int,
    rng_np: np.random.Generator,
    online_batch: dict[str, torch.Tensor] | None = None,
    online_frac: float = 0.0,
) -> dict[str, torch.Tensor]:
    n_tot = int(data["obs"].shape[0])
    n_on = 0
    if online_batch is not None and online_frac > 0.0 and int(online_batch["obs"].shape[0]) >= 8:
        n_on = min(int(online_batch["obs"].shape[0]), max(1, int(round(batch_size * online_frac))))
    n_corp = batch_size - n_on
    idx = torch.from_numpy(rng_np.integers(0, n_tot, size=n_corp)).to(data["obs"].device)
    batch = {k: v[idx] for k, v in data.items()}
    if n_on > 0 and online_batch is not None:
        o_idx = torch.from_numpy(rng_np.integers(0, int(online_batch["obs"].shape[0]), size=n_on)).to(
            online_batch["obs"].device
        )
        for k in list(batch.keys()):
            if k in online_batch:
                batch[k] = torch.cat([batch[k], online_batch[k][o_idx]], dim=0)
            else:
                tail_shape = (n_on, *batch[k].shape[1:])
                if k == "wdl_z":
                    pad = torch.full(tail_shape, 0.5, dtype=batch[k].dtype, device=batch[k].device)
                else:
                    pad = torch.zeros(tail_shape, dtype=batch[k].dtype, device=batch[k].device)
                batch[k] = torch.cat([batch[k], pad], dim=0)
    return batch


def _domain_adapter_step(
    model: DomainAdaptedSolverModel,
    domain_name: str,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    amp_dtype: torch.dtype,
    use_amp: bool,
    bank_s: Any,
    bank_o: Any,
    batch: dict[str, torch.Tensor],
    kl_anchor: float = 0.15,
    bellman_now: bool = False,
    ema_decay: float = 0.99,
) -> dict[str, float]:
    obs_t = batch["obs"]
    hs_t = batch["hs"]
    goal_t = batch["goal"]
    legal_pk = batch["legal"]
    alts_pk = batch["alts"]
    alt_p = batch["alt_p"]
    t_val = batch["val"]
    t_dwin = torch.clamp(batch["dist"], min=0.0, max=32.0)
    is_2p = batch["is_2p"]
    is_tac = batch["is_tac"]
    dom_ids = batch["dom"]
    b = obs_t.shape[0]
    device = obs_t.device

    model.set_active_domain(domain_name)
    if bellman_now:
        if domain_name in ("rubik_2x2", "rubik_3x3_5x5"):
            has_d = batch["has_dist"] if "has_dist" in batch else torch.ones((b,), dtype=torch.float32, device=device)
            t_dwin_eff, eff_has_dist, _ = _compute_rubik_bellman_targets(
                bellman_model=model.base_model,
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
        elif domain_name == "rubik_6x6_7x7":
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

    t_dloss = torch.where(t_val > 0, torch.clamp(32.0 - t_dwin_eff, min=1.0), torch.clamp(t_dwin_eff, min=1.0))
    legal_mask, pi_targets = _build_legal_mask_and_policy_targets(legal_pk, alts_pk, alt_p)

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

    is_chess_row = (dom_ids == 4) | (dom_ids == 5)
    is_opp_child = batch["is_opponent_child"].bool() if "is_opponent_child" in batch else torch.zeros((b,), dtype=torch.bool, device=device)
    quiet_chess = is_chess_row & batch["is_quiet"].bool() & (~is_opp_child) if "is_quiet" in batch else torch.zeros((b,), dtype=torch.bool, device=device)
    pi_shield = torch.where(quiet_chess, torch.full((b,), 0.10, device=device), torch.ones((b,), device=device))
    val_shield = torch.where(quiet_chess, torch.full((b,), 0.15, device=device), torch.ones((b,), device=device))

    mse_val = (out["value"].float() - t_val) ** 2
    if domain_name == "chess_and_960" and "cp_eval" in batch and "wdl_z" in batch and "is_quiet" in batch:
        is_nnue = is_chess_row & (batch["is_quiet"].bool() | batch.get("is_endgame_mlh", torch.zeros_like(quiet_chess)).bool()) & (~is_opp_child)
        _, power_l, bce_l = nnue_interpolated_target_and_loss(
            pred_win_prob=0.5 * (out["value"].float() + 1.0),
            cp_eval=batch["cp_eval"].float(),
            wdl_z=batch["wdl_z"].float(),
            lam=0.80,
            cp_scale=410.0,
            gamma=2.5,
        )
        val_per_sample = torch.where(is_nnue, 0.35 * (6.0 * power_l + 0.15 * bce_l) + 0.65 * mse_val, mse_val)
    else:
        val_per_sample = mse_val
    v_loss = (val_per_sample * val_shield).mean()

    w_err = F.huber_loss(out["d_win"].float(), t_dwin_eff, reduction="none", delta=1.0)
    w_w = torch.where(t_dwin_eff <= 12.0, torch.full_like(t_dwin_eff, 1.5), torch.full_like(t_dwin_eff, 0.7))
    l_err = F.huber_loss(out["d_loss"].float(), t_dloss, reduction="none", delta=1.0)
    if eff_has_dist is not None:
        w_loss = _masked_mean(w_err * w_w, eff_has_dist)
        l_loss = _masked_mean(l_err, is_2p * eff_has_dist)
    else:
        w_loss = (w_err * w_w).mean()
        l_loss = _masked_mean(l_err, is_2p)
    d_loss = w_loss + l_loss
    dist_w = 0.50 if domain_name.startswith("rubik") else 0.12

    safe_logits = torch.where(legal_mask, masked_logits.float(), torch.full_like(masked_logits, -1e9, dtype=torch.float32))
    log_probs = F.log_softmax(safe_logits, dim=-1)
    pi_per_sample = -(pi_targets * torch.where(legal_mask, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
    pi_loss = (pi_per_sample * pi_shield).mean()

    sub_cos = 1.0 - (l2_normalize(out["updated_subgoal"]) * l2_normalize(z_future)).sum(dim=-1)
    sub_loss = _masked_mean(sub_cos, sub_loss_mask)

    tac_prob = torch.clamp(out["router"]["clean_scores"][:, : model.router.tactical_count].sum(dim=-1).float(), min=1e-5, max=1.0 - 1e-5)
    route_aux = -(is_tac * torch.log(tac_prob) + (1.0 - is_tac) * torch.log(1.0 - tac_prob)).mean()

    anc_loss = torch.zeros((), dtype=torch.float32, device=device)
    if float(kl_anchor) > 0.0:
        with model.active_domain(None):
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    az_c = model.phase1.cond_encoder(obs_t)
                    ah_g = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
                    az0_g = rms_norm0(torch.mean(ah_g, dim=1))
                    az_sub = torch.where(
                        hs_active.unsqueeze(-1),
                        model.phase1.ema_cond_encoder(hs_t),
                        model.project_goal_to_condition_space(az0_g),
                    )
                    aout = model.forward_step(
                        z_cond=az_c, z_sub=az_sub, z0_goal=az0_g, motivation=mot, bank_s=bank_s, bank_o=bank_o, subgoal_active=True
                    )
                    a_logits, _ = model.decode_policy(aout["operator_vector"], legal_mask)
                    a_safe = torch.where(legal_mask, a_logits.float(), torch.full_like(a_logits, -1e9, dtype=torch.float32))
                    a_probs = torch.where(legal_mask, F.softmax(a_safe, dim=-1), torch.zeros_like(a_safe))
                    a_val = aout["value"].float()
        a_lp = torch.where(legal_mask & (a_probs > 0), torch.log(torch.clamp(a_probs, min=1e-7)), torch.zeros_like(a_probs))
        kl_anc = torch.clamp((a_probs * (a_lp - torch.where(legal_mask, log_probs, torch.zeros_like(log_probs)))).sum(dim=-1), min=0.0, max=5.0)
        v_anc = (out["value"].float() - a_val) ** 2
        anc_loss = float(kl_anchor) * (kl_anc + 0.5 * v_anc).mean()

    total = v_loss + dist_w * d_loss + 2.5 * pi_loss + 0.3 * sub_loss + 0.05 * route_aux + anc_loss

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
        "val": float(v_loss.item()),
        "dist": float(d_loss.item()),
        "anc": float(anc_loss.item()),
    }


def _score_tuple(domain_name: str, eval_res: dict[str, Any]) -> tuple[float, float, float]:
    ov = eval_res["overall"]
    solve_r = round(float(ov["solve_rate"]), 6)
    mae = round(float(ov.get("verifier_distance_mae", 9.99)), 4)
    d100_h = float(eval_res.get("shadow_metrics", {}).get("draughts100_hard", {}).get("non_loss_rate", 0.0))
    if domain_name == "draughts100":
        return (solve_r, round(d100_h, 6), -mae)
    return (solve_r, -mae, 0.0)


def _eval_domain_subset(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    subset_eps: list[Any],
    domain_name: str,
    active_name: str | None,
    label: str,
    idx: int,
    rubik_nodes: int,
    board_sims: int,
) -> dict[str, Any]:
    with model.active_domain(active_name):
        eval_model: Any = model.base_model if active_name is None else model
        return evaluate_v3_checkpoint(
            model=eval_model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            heldout_suite=subset_eps,
            checkpoint_label=label,
            checkpoint_index=idx,
            rubik_max_eval_nodes=rubik_nodes,
            board_max_sims=board_sims,
            verify_rubik_complete=False,
            use_gumbel_muzero=True,
            include_shadow_eval=(domain_name == "draughts100"),
            shadow_episodes=24,
        )


def train_domain_adapter(
    model: DomainAdaptedSolverModel,
    bank_s: Any,
    bank_o: Any,
    depth_reg: Any,
    corpus: dict[str, torch.Tensor] | None,
    domain_name: str,
    domain_eps: list[Any],
    cache_dir: Path,
    out_dir: Path,
    forbidden67_hashes: set[int],
    args: argparse.Namespace,
    lr: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
) -> dict[str, Any]:
    rng = random.Random(args.seed + sum(ord(c) for c in domain_name))
    rng_np = np.random.default_rng(args.seed + len(domain_name) * 97)
    t0 = time.perf_counter()

    old_res = _eval_domain_subset(
        model, bank_s, bank_o, depth_reg, domain_eps, domain_name, None, f"old-{domain_name}", 0, args.eval_rubik_nodes, args.eval_board_sims
    )
    old_ov = old_res["overall"]
    best_rank = _score_tuple(domain_name, old_res)
    best_res = old_res
    promoted = False
    print(
        f"[domain:{domain_name}] BASELINE (<root> active=None) solve={old_ov['solve_rate']*100:.2f}% "
        + " ".join(
            f"{b}={old_res['by_bucket'][b]['solve_rate']*100:.1f}%"
            for b in ADAPTER_TO_BUCKETS[domain_name]
            if b in old_res["by_bucket"]
        ),
        flush=True,
    )

    if int(args.steps_per_domain) <= 0:
        best_state = copy.deepcopy(model.export_adapter_state(domain_name))
        model.load_adapter_state(best_state)
        model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
        return {
            "domain": domain_name,
            "promoted": False,
            "old_overall": old_ov["solve_rate"],
            "new_overall": best_res["overall"]["solve_rate"],
            "old_by_bucket": {b: old_res["by_bucket"][b]["solve_rate"] for b in ADAPTER_TO_BUCKETS[domain_name] if b in old_res["by_bucket"]},
            "new_by_bucket": {b: best_res["by_bucket"][b]["solve_rate"] for b in ADAPTER_TO_BUCKETS[domain_name] if b in best_res["by_bucket"]},
        }

    if domain_name == "rubik_6x6_7x7":
        data = _build_rubik67_dataset(
            args.rubik67_samples,
            forbidden_hashes=forbidden67_hashes,
            seed=args.seed + 6701,
            max_depth=args.rubik67_max_depth,
            device=device,
        )
        kl_anc = 0.0
    else:
        assert corpus is not None
        data = _extract_domain_corpus_tensors(corpus, domain_name, device=device)
        kl_anc = float(args.kl_anchor)

    groups = model.trainable_parameter_groups_for(domain_name, lr=lr, lora_plus_ratio=args.lora_plus_ratio)
    opt = _make_adamw(groups, device=device, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=build_lr_lambda("cosine", max(1, int(args.steps_per_domain))))
    shadow = model.extract_adapter_shadow(domain_name)
    best_state = copy.deepcopy(model.export_adapter_state(domain_name))

    on_frac = 0.35 if domain_name == "rubik_2x2" else (0.30 if domain_name in ("rubik_3x3_5x5", "rubik_6x6_7x7") else (0.10 if domain_name == "draughts100" else 0.0))
    on_count = min(24, max(8, args.batch_size // 16)) if domain_name == "draughts100" else min(96, max(16, args.batch_size // 4))
    on_refresh = 128 if domain_name == "draughts100" else 64
    online_batch = (
        _generate_domain_online_batch(
            domain_name, on_count, rng, cache_dir, forbidden67_hashes, int(data["alts"].shape[1]), device
        )
        if on_frac > 0.0
        else None
    )

    eval_idx = 0
    for step in range(1, args.steps_per_domain + 1):
        if on_frac > 0.0 and step % on_refresh == 0:
            online_batch = _generate_domain_online_batch(
                domain_name, on_count, rng, cache_dir, forbidden67_hashes, int(data["alts"].shape[1]), device
            )
        batch = _sample_domain_batch(data, args.batch_size, rng_np, online_batch=online_batch, online_frac=on_frac)
        rep = _domain_adapter_step(
            model=model,
            domain_name=domain_name,
            optimizer=opt,
            scaler=scaler,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            bank_s=bank_s,
            bank_o=bank_o,
            batch=batch,
            kl_anchor=kl_anc,
            bellman_now=((step - 1) % 4 == 0),
            ema_decay=0.985,
        )
        sched.step()
        cur_p = dict(model._adapter_named_params(domain_name, include_ema=True))
        for k, sh_t in shadow.items():
            if k in cur_p:
                sh_t.mul_(0.99).add_(cur_p[k].detach().float(), alpha=0.01)

        if step % 100 == 0:
            print(
                f"[domain:{domain_name} step {step:4d}/{args.steps_per_domain}] lr={sched.get_last_lr()[0]:.2e} "
                f"tot={rep['total']:.3f} pi={rep['pi']:.3f} val={rep['val']:.3f} dist={rep['dist']:.3f} anc={rep['anc']:.3f} "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_interval == 0 or step == args.steps_per_domain:
            eval_idx += 1
            raw_res = _eval_domain_subset(
                model, bank_s, bank_o, depth_reg, domain_eps, domain_name, domain_name, f"{domain_name}-s{step}", eval_idx, args.eval_rubik_nodes, args.eval_board_sims
            )
            chosen_res = raw_res
            used_ema = False
            backup = model.swap_adapter_weights(domain_name, shadow)
            ema_res = _eval_domain_subset(
                model, bank_s, bank_o, depth_reg, domain_eps, domain_name, domain_name, f"{domain_name}-s{step}-ema", eval_idx, args.eval_rubik_nodes, args.eval_board_sims
            )
            if _score_tuple(domain_name, ema_res) >= _score_tuple(domain_name, raw_res):
                chosen_res = ema_res
                used_ema = True
            else:
                model.swap_adapter_weights(domain_name, backup)

            rank_now = _score_tuple(domain_name, chosen_res)
            b_str = " ".join(
                f"{b}={chosen_res['by_bucket'][b]['solve_rate']*100:.1f}%"
                for b in ADAPTER_TO_BUCKETS[domain_name]
                if b in chosen_res["by_bucket"]
            )
            tag = "PROMOTED" if rank_now > best_rank else "kept_best"
            print(
                f"[domain:{domain_name} step={step:4d}{' EMA' if used_ema else ''}] "
                f"solve={chosen_res['overall']['solve_rate']*100:.2f}% (OLD={old_ov['solve_rate']*100:.2f}%) | "
                f"{b_str} | mae={chosen_res['overall']['verifier_distance_mae']:.2f} [{tag}]",
                flush=True,
            )
            if rank_now > best_rank:
                best_rank = rank_now
                best_res = chosen_res
                promoted = True
                best_state = copy.deepcopy(model.export_adapter_state(domain_name))
                model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
            if used_ema:
                model.swap_adapter_weights(domain_name, backup)

    model.load_adapter_state(best_state)
    model.save_domain_adapters(out_dir, names=[domain_name], filename=f"adapter_{domain_name}.safetensors")
    return {
        "domain": domain_name,
        "promoted": promoted,
        "old_overall": old_ov["solve_rate"],
        "new_overall": best_res["overall"]["solve_rate"],
        "old_by_bucket": {b: old_res["by_bucket"][b]["solve_rate"] for b in ADAPTER_TO_BUCKETS[domain_name] if b in old_res["by_bucket"]},
        "new_by_bucket": {b: best_res["by_bucket"][b]["solve_rate"] for b in ADAPTER_TO_BUCKETS[domain_name] if b in best_res["by_bucket"]},
    }


def _parse_lr_overrides(raw: str) -> dict[str, float]:
    out = dict(DEFAULT_DOMAIN_LRS)
    if not raw.strip():
        return out
    parsed = json.loads(raw)
    for k, v in parsed.items():
        if k in DOMAIN_ADAPTER_NAMES:
            out[k] = float(v)
    return out


def run_domain_adapter_training(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_amp else torch.float32)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and not use_bf16) else None
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_p = Path(args.resume_from)
    base_model, bank_s, bank_o, depth_reg, _ = load_checkpoint(resume_p, device=device)
    model = DomainAdaptedSolverModel(
        base_model=base_model,
        adapter_names=DOMAIN_ADAPTER_NAMES,
        rank=args.rank,
        alpha=args.alpha,
        use_dora=bool(args.use_dora),
    ).to(device)
    if args.load_existing_adapters:
        for src in args.load_existing_adapters.split(","):
            src = src.strip()
            if src:
                loaded_n = model.load_domain_adapters(src)
                print(f"[domain] Pre-loaded {loaded_n} adapter tensors from {src}", flush=True)

    heldout_280 = build_or_load_heldout_280(cache_dir / "heldout_280.pkl", episodes_per_bucket=args.eval_per_bucket, seed=20261203)
    heldout_67 = build_or_load_rubik_6x6_7x7_heldout(
        cache_dir / "heldout_rubik_6x6_7x7.pkl", episodes_per_bucket=args.eval_per_bucket, seed=20261206
    )
    all_9bucket = heldout_280 + heldout_67
    forb_all = {compute_canonical_state_hash(ep.env.encode_obs()) for ep in all_9bucket}

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    for d in domains:
        if d not in DOMAIN_ADAPTER_NAMES:
            raise ValueError(f"Unknown domain '{d}' in --domains")

    need_corpus = any(d != "rubik_6x6_7x7" for d in domains)
    corpus: dict[str, torch.Tensor] | None = None
    if need_corpus:
        if args.corpus_v8 and Path(args.corpus_v8).is_file():
            corpus = load_corpus_v8_for_trainer(args.corpus_v8)
        else:
            from corpus_v7 import build_or_load_corpus_v7
            from corpus_v6_state_model import V6_DOMAINS
            tiny_q = {d: (8, 24) for d in V6_DOMAINS}
            obj, _ = build_or_load_corpus_v7(
                cache_dir / "tiny_v7", profile="smoke", quotas=tiny_q, workers=1, auto_install_stockfish=False
            )
            p2 = obj["p2_policy_value"]
            corpus = {
                "p2_obs": p2["obs"],
                "p2_hs": p2["hs_obs"],
                "p2_goal": p2["obs"][:, :GOAL_LENGTH],
                "p2_legal": p2["legal_actions"],
                "p2_alts": p2["alt_actions"],
                "p2_alt_p": p2["alt_probs"],
                "p2_val": p2["value_target"],
                "p2_dist": p2["dist_to_goal"],
                "p2_2p": p2["is_two_player"],
                "p2_tac": p2["is_tactical"],
                "p2_has_hs": p2["has_hs"],
                "p2_dom": p2["domain_id"],
            }

    lr_map = _parse_lr_overrides(args.lr_map)
    reports: list[dict[str, Any]] = []
    for d in domains:
        buckets_d = set(ADAPTER_TO_BUCKETS[d])
        eps_d = [ep for ep in all_9bucket if ep.bucket in buckets_d]
        rep_d = train_domain_adapter(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            corpus=corpus,
            domain_name=d,
            domain_eps=eps_d,
            cache_dir=cache_dir,
            out_dir=out_dir,
            forbidden67_hashes=forb_all,
            args=args,
            lr=lr_map[d],
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
            device=device,
        )
        reports.append(rep_d)

    model.save_domain_adapters(out_dir, names=DOMAIN_ADAPTER_NAMES, metadata={"reports": reports})
    summary: dict[str, Any] = {"reports": reports}

    if not args.skip_final_9bucket_eval:
        with model.active_domain(None):
            old9 = evaluate_v3_checkpoint(
                model=model.base_model,
                bank_s=bank_s,
                bank_o=bank_o,
                depth_reg=depth_reg,
                heldout_suite=all_9bucket,
                checkpoint_label="old-root-9b",
                checkpoint_index=0,
                rubik_max_eval_nodes=args.eval_rubik_nodes,
                board_max_sims=args.eval_board_sims,
                verify_rubik_complete=False,
                use_gumbel_muzero=True,
                include_shadow_eval=False,
            )
        new9 = evaluate_v3_checkpoint(
            model=model,
            bank_s=bank_s,
            bank_o=bank_o,
            depth_reg=depth_reg,
            heldout_suite=all_9bucket,
            checkpoint_label="new-dora-9b",
            checkpoint_index=1,
            rubik_max_eval_nodes=args.eval_rubik_nodes,
            board_max_sims=args.eval_board_sims,
            verify_rubik_complete=False,
            use_gumbel_muzero=True,
            include_shadow_eval=False,
        )

        def _weighted_7b_rate(payload: dict[str, Any]) -> float:
            tot_w = 0
            tot_s = 0.0
            for b in BUCKETS:
                info = payload["by_bucket"].get(b)
                if info:
                    w = int(info.get("episodes", info.get("count", 1)))
                    tot_w += w
                    tot_s += float(info.get("solve_rate", 0.0)) * w
            return (tot_s / tot_w) if tot_w > 0 else 0.0

        old_7b_rate = _weighted_7b_rate(old9)
        new_7b_rate = _weighted_7b_rate(new9)
        print("\n=== OLD (<root>) vs NEW (Domain DoRA Adapters) 9-BUCKET TABLE ===", flush=True)
        for bname in EXTENDED_BUCKETS:
            ro = old9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
            rn = new9["by_bucket"].get(bname, {}).get("solve_rate", 0.0) * 100.0
            print(f"  {bname:12s}: OLD={ro:6.2f}%  NEW={rn:6.2f}%  delta={rn - ro:+6.2f}%", flush=True)
        print(
            f"  OVERALL 7B  : OLD={old_7b_rate*100:.2f}%  NEW={new_7b_rate*100:.2f}%  delta={(new_7b_rate-old_7b_rate)*100:+6.2f}%",
            flush=True,
        )
        print(
            f"  OVERALL 9B  : OLD={old9['overall']['solve_rate']*100:.2f}%  NEW={new9['overall']['solve_rate']*100:.2f}%  delta={(new9['overall']['solve_rate']-old9['overall']['solve_rate'])*100:+6.2f}%",
            flush=True,
        )
        summary["old_7b"] = {"overall": {"solve_rate": old_7b_rate}}
        summary["new_7b"] = {"overall": {"solve_rate": new_7b_rate}}
        summary["old_9b"] = old9
        summary["new_9b"] = new9

    (out_dir / "eval_metrics_9bucket.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.push_hf:
        from huggingface_hub import HfApi
        import os

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        pref = args.hf_prefix.strip("/")
        if not args.skip_final_9bucket_eval:
            for fname in ("domain_adapters.safetensors", "domain_adapters_config.json", "eval_metrics_9bucket.json"):
                fp = out_dir / fname
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{pref}/{fname}",
                        repo_id=args.hf_repo,
                        repo_type="model",
                        commit_message=f"Update {pref}/{fname}",
                    )
        for d in domains:
            af = out_dir / f"adapter_{d}.safetensors"
            if af.is_file():
                api.upload_file(
                    path_or_fileobj=str(af),
                    path_in_repo=f"{pref}/adapter_{d}.safetensors",
                    repo_id=args.hf_repo,
                    repo_type="model",
                    commit_message=f"Update {pref}/adapter_{d}.safetensors",
                )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-Routed Domain DoRA/LoRA Trainer over Frozen <root>")
    parser.add_argument("--resume-from", required=True)
    parser.add_argument("--corpus-v8", default="")
    parser.add_argument("--cache-dir", default="/content/ts17_cache")
    parser.add_argument("--output-dir", default="/content/ts17_domain_dora")
    parser.add_argument("--domains", default=",".join(DOMAIN_ADAPTER_NAMES))
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--alpha", type=float, default=24.0)
    parser.add_argument("--use-dora", action="store_true", default=True)
    parser.add_argument("--no-dora", dest="use_dora", action="store_false")
    parser.add_argument("--lora-plus-ratio", type=float, default=4.0)
    parser.add_argument("--steps-per-domain", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-per-bucket", type=int, default=40)
    parser.add_argument("--eval-rubik-nodes", type=int, default=512)
    parser.add_argument("--eval-board-sims", type=int, default=32)
    parser.add_argument("--kl-anchor", type=float, default=0.15)
    parser.add_argument("--lr-map", default="")
    parser.add_argument("--rubik67-samples", type=int, default=24_000)
    parser.add_argument("--rubik67-max-depth", type=int, default=12)
    parser.add_argument("--load-existing-adapters", default="")
    parser.add_argument("--skip-final-9bucket-eval", action="store_true")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--hf-repo", default="goodmai/basalt-ts-v3-solver")
    parser.add_argument("--hf-prefix", default="runs/v9_domain_dora")
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    run_domain_adapter_training(args)


if __name__ == "__main__":
    main()
