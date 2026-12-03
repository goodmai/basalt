from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from envs_unified import (
    ACTION_COUNT,
    EvalEpisodeSpec,
    generate_eval_suite,
    rubik_inverse_action,
    solve_chess,
    solve_draughts100,
)
from solver_model import (
    DepthRegulatorModule,
    OnlineSphericalEMeansBank,
    SolverSystemTwoModel,
    l2_normalize,
    rms_norm0,
)


@dataclass
class MotivationState:
    has_prev: bool = False
    prev_d_rem: float = 0.0
    prev_value: float = 0.0
    prev_high_cap_2p: bool = False
    best_d_rem: float = float("inf")
    best_value: float = float("-inf")
    stagnant_steps: int = 0
    rho_ema: float = 0.0
    subgoal_age: int = 0
    using_subgoal: bool = False

    def step(
        self,
        d_rem: float,
        value_now: float,
        is_two_player: bool,
        pruned_leaves: int,
        chosen_depth: int,
        novelty: float,
        d_cap: float = 32.0,
    ) -> tuple[float, float, float, bool]:
        high_cap_2p = is_two_player and (self.prev_high_cap_2p if self.has_prev else d_rem >= 0.9 * d_cap)
        rho = 0.0 if not self.has_prev else (10.0 * (value_now - self.prev_value) if high_cap_2p else (self.prev_d_rem - d_rem))
        self.rho_ema = 0.7 * self.rho_ema + 0.3 * rho if self.has_prev else 0.0
        b_prev = min(1.0, max(0.0, float(pruned_leaves) / float(max(1, chosen_depth))))
        focus = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 1.5 * self.rho_ema - 2.0 * b_prev))))
        curiosity = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 1.5 * novelty - 2.0))))

        shift = 0.0
        reset_goal = False
        if self.using_subgoal and (d_rem <= 1.0 or self.subgoal_age >= 6):
            self.using_subgoal = False
            self.best_d_rem = float("inf")
            self.best_value = float("-inf")
            self.stagnant_steps = 0
            self.subgoal_age = 0
            reset_goal = True
        else:
            if not self.has_prev:
                made_progress = True
                self.best_d_rem = d_rem
                self.best_value = value_now
            elif high_cap_2p:
                made_progress = value_now >= self.best_value + 0.02
                if made_progress:
                    self.best_value = value_now
            else:
                made_progress = d_rem <= self.best_d_rem - 0.25
                if made_progress:
                    self.best_d_rem = d_rem
            if made_progress:
                self.stagnant_steps = 0
                if self.using_subgoal:
                    self.subgoal_age += 1
            else:
                self.stagnant_steps += 1
                if self.stagnant_steps >= 3:
                    self.stagnant_steps = 0
                    self.using_subgoal = True
                    self.subgoal_age = 0
                    self.best_d_rem = d_rem
                    self.best_value = value_now
                    shift = 1.0
                elif self.using_subgoal:
                    self.subgoal_age += 1

        self.has_prev = True
        self.prev_d_rem = d_rem
        self.prev_value = value_now
        self.prev_high_cap_2p = is_two_player and d_rem >= 0.9 * d_cap
        return focus, curiosity, shift, reset_goal


@dataclass
class TreeNode:
    action: int
    parent_idx: int
    prior: float
    depth: int
    side_changed: bool
    state: Any
    state_hash: int
    z_latent: torch.Tensor | None = None
    children: list[int] = field(default_factory=list)
    visits: int = 0
    q_edge: float = 0.0
    value: float = 0.0
    d_win: float = 0.0
    d_loss: float = 0.0
    curiosity: float = 0.0
    status: str = "unexpanded"


def _terminal_value(outcome: str) -> float | None:
    if outcome == "solved":
        return 1.0
    if outcome == "side_to_move_lost":
        return -1.0
    if outcome == "draw":
        return 0.0
    return None


@torch.no_grad()
def run_search_move(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    state: Any,
    z_sub: torch.Tensor,
    z0_goal: torch.Tensor,
    focus: float,
    curiosity: float,
    shift: float,
    v_prune: float = -0.9,
    max_sims_cap: int = 8,
    prev_action: int | None = None,
) -> dict[str, Any]:
    device = z0_goal.device
    obs_t = torch.tensor([state.encode_obs()], dtype=torch.long, device=device)
    z_root = model.phase1.ema_cond_encoder(obs_t)
    mot = torch.tensor([[focus, curiosity, shift]], dtype=torch.float32, device=device)
    root_out = model.forward_step(
        z_cond=z_root,
        z_sub=z_sub,
        z0_goal=z0_goal,
        motivation=mot,
        bank_s=bank_s,
        bank_o=bank_o,
        subgoal_active=(shift > 0.5),
    )
    updated_sub = root_out["updated_subgoal"] if shift > 0.5 else z_sub

    legal = state.legal_actions()
    if not legal:
        return {"action": 0, "value": 0.0, "d_win": 0.0, "d_loss": 0.0, "updated_subgoal": updated_sub, "depth": 1, "psi": 0.5, "pruned": 0, "expansions": 0, "kl_gain": 0.0, "novelty": 0.0}

    lmask = torch.zeros(1, ACTION_COUNT, dtype=torch.bool, device=device)
    if (not state.is_two_player) and prev_action is not None and len(legal) > 1:
        inv_prev = rubik_inverse_action(prev_action)
        filtered_legal = [a for a in legal if a != inv_prev] or legal
    else:
        filtered_legal = legal
    lmask[0, filtered_legal] = True
    _, probs_t = model.decode_policy(root_out["operator_vector"], lmask)
    probs = probs_t[0].cpu().numpy()
    priors = {a: float(probs[a]) for a in filtered_legal}

    norm_ent = float(root_out["router"]["entropy"][0].item()) / max(1e-6, math.log(max(2, model.router.expert_count)))
    _, _, nov_t = bank_s.assign(root_out["delta"])
    novelty = float(nov_t[0].item())

    r_val = float(root_out["value"][0].item())
    r_dwin = float(root_out["d_win"][0].item())
    r_dloss = float(root_out["d_loss"][0].item())
    depth_info = depth_reg.evaluate_single(
        d_win=r_dwin,
        d_loss=r_dloss,
        is_two_player=bool(state.is_two_player),
        focus=focus,
        curiosity=curiosity,
        normalized_entropy=norm_ent,
    )
    chosen_depth = int(depth_info["selected_depth"])
    depth_psi = float(depth_info["psi"])
    sims = 0 if depth_info["selected_bin"] == 0 else min(max_sims_cap, chosen_depth)

    if sims <= 0:
        best_a = max(filtered_legal, key=lambda a: priors[a])
        return {
            "action": best_a,
            "value": r_val,
            "d_win": r_dwin,
            "d_loss": r_dloss,
            "updated_subgoal": updated_sub,
            "depth": chosen_depth,
            "psi": depth_psi,
            "pruned": 0,
            "expansions": 0,
            "kl_gain": 0.0,
            "novelty": novelty,
            "router_scores": root_out["router"]["clean_scores"][0].cpu().tolist(),
        }

    root_hash = hash(tuple(state.encode_obs()))
    nodes = [
        TreeNode(
            action=-1,
            parent_idx=-1,
            prior=1.0,
            depth=0,
            side_changed=True,
            state=state,
            state_hash=root_hash,
            z_latent=z_root,
            visits=1,
            value=r_val,
            d_win=r_dwin,
            d_loss=r_dloss,
            curiosity=curiosity,
        )
    ]

    def expand_node(parent_idx: int, node_priors: dict[int, float]) -> None:
        pnode = nodes[parent_idx]
        pnode.status = "expanded"
        acts = pnode.state.legal_actions()
        if not acts:
            pnode.status = "dead"
            return
        # Cap branching factor by top priors for fast simulation
        top_acts = sorted(acts, key=lambda a: node_priors.get(a, 0.0), reverse=True)[:8]
        children_idx: list[int] = []
        for act in top_acts:
            child_state = pnode.state.clone()
            out, changed = child_state.step(act)
            tv = _terminal_value(out)
            ch_hash = hash(tuple(child_state.encode_obs()))
            node = TreeNode(
                action=act,
                parent_idx=parent_idx,
                prior=node_priors.get(act, 1.0 / len(top_acts)),
                depth=pnode.depth + 1,
                side_changed=changed,
                state=child_state,
                state_hash=ch_hash,
                status="terminal" if tv is not None else "unexpanded",
                value=tv if tv is not None else 0.0,
            )
            children_idx.append(len(nodes))
            nodes.append(node)
        pnode.children = children_idx

    def backprop(path: list[int], leaf_val: float) -> None:
        running = leaf_val
        nodes[path[-1]].visits += 1
        for i in range(len(path) - 2, -1, -1):
            p_idx = path[i]
            c_idx = path[i + 1]
            nodes[p_idx].visits += 1
            sign = -1.0 if nodes[c_idx].side_changed else 1.0
            edge_v = sign * running
            cv = max(1, nodes[c_idx].visits)
            nodes[c_idx].q_edge += (edge_v - nodes[c_idx].q_edge) / float(cv)
            running = edge_v

    expand_node(0, priors)
    pruned = 0
    expansions = 0
    c_puct = 1.25 * (1.5 - max(0.0, min(1.0, focus)))
    c_fpu = 0.25
    beta_cur = 0.15

    for _ in range(sims):
        alive_root = [ci for ci in nodes[0].children if nodes[ci].status != "dead"]
        if not alive_root:
            break
        path = [0]
        cur = 0
        while nodes[cur].status == "expanded":
            cands = [ci for ci in nodes[cur].children if nodes[ci].status != "dead"]
            if not cands:
                break
            pnode = nodes[cur]
            sqrt_n = math.sqrt(max(1, pnode.visits))
            best_c = max(
                cands,
                key=lambda ci: (
                    (pnode.value - c_fpu if nodes[ci].visits == 0 else nodes[ci].q_edge)
                    + c_puct * nodes[ci].prior * sqrt_n / float(1 + nodes[ci].visits)
                    + beta_cur * (pnode.curiosity if nodes[ci].visits == 0 else nodes[ci].curiosity)
                ),
            )
            path.append(best_c)
            cur = best_c

        leaf = nodes[cur]
        if leaf.status == "terminal":
            backprop(path, leaf.value)
            continue
        if leaf.status == "dead":
            continue

        p_latent = nodes[leaf.parent_idx].z_latent
        act_t = torch.tensor([leaf.action], dtype=torch.long, device=device)
        u_hat = model.phase1.action_encoder.encode_single(p_latent, act_t)
        z_leaf = model.phase1.predictor.step(p_latent, u_hat)
        leaf.z_latent = z_leaf
        leaf_out = model.forward_step(
            z_cond=z_leaf,
            z_sub=updated_sub,
            z0_goal=z0_goal,
            motivation=mot,
            bank_s=bank_s,
            bank_o=bank_o,
            subgoal_active=False,
        )
        l_val = float(leaf_out["value"][0].item())
        l_dwin = float(leaf_out["d_win"][0].item())
        l_dloss = float(leaf_out["d_loss"][0].item())
        _, _, l_nov = bank_s.assign(leaf_out["delta"])
        leaf.value = l_val
        leaf.d_win = l_dwin
        leaf.d_loss = l_dloss
        leaf.curiosity = float(l_nov[0].item())
        expansions += 1

        sign = -1.0 if leaf.side_changed else 1.0
        parent_persp = sign * l_val
        if parent_persp < v_prune:
            leaf.status = "dead"
            leaf.visits += 1
            if leaf.parent_idx == 0:
                leaf.q_edge = parent_persp
            pruned += 1
            continue

        leaf_legal = leaf.state.legal_actions()
        leaf_priors: dict[int, float] = {}
        if leaf_legal:
            lm = torch.zeros(1, ACTION_COUNT, dtype=torch.bool, device=device)
            lm[0, leaf_legal] = True
            _, lp_t = model.decode_policy(leaf_out["operator_vector"], lm)
            lp = lp_t[0].cpu().numpy()
            leaf_priors = {a: float(lp[a]) for a in leaf_legal}
        expand_node(cur, leaf_priors)
        backprop(path, l_val)

    root_children = nodes[0].children
    alive = [ci for ci in root_children if nodes[ci].status != "dead"]
    pool = alive if alive else root_children
    if pool:
        best_child = max(
            pool,
            key=lambda ci: (nodes[ci].visits, nodes[ci].q_edge, nodes[ci].prior),
        )
        chosen_act = nodes[best_child].action
    else:
        chosen_act = max(legal, key=lambda a: priors[a])

    # KL(pi_search || pi_prior)
    total_visits = sum(max(0, nodes[ci].visits) for ci in root_children)
    kl_gain = 0.0
    if total_visits > 0:
        for ci in root_children:
            p_s = max(1e-8, float(nodes[ci].visits) / float(total_visits))
            p_0 = max(1e-8, priors.get(nodes[ci].action, 1e-8))
            kl_gain += p_s * math.log(p_s / p_0)

    return {
        "action": chosen_act,
        "value": r_val,
        "d_win": r_dwin,
        "d_loss": r_dloss,
        "updated_subgoal": updated_sub,
        "depth": chosen_depth,
        "psi": depth_psi,
        "pruned": pruned,
        "expansions": expansions,
        "kl_gain": max(0.0, kl_gain),
        "novelty": novelty,
        "router_scores": root_out["router"]["clean_scores"][0].cpu().tolist(),
    }


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    ax = np.asarray(xs, dtype=np.float64)
    ay = np.asarray(ys, dtype=np.float64)
    ax = ax - ax.mean()
    ay = ay - ay.mean()
    denom = math.sqrt(float((ax * ax).sum() * (ay * ay).sum()))
    if denom < 1e-9:
        return 0.0
    return float((ax * ay).sum() / denom)


@torch.no_grad()
def evaluate_checkpoint(
    model: SolverSystemTwoModel,
    bank_s: OnlineSphericalEMeansBank,
    bank_o: OnlineSphericalEMeansBank,
    depth_reg: DepthRegulatorModule,
    checkpoint_index: int,
    eval_episodes_per_env: int = 12,
    seed: int = 1000,
    trajectories_for_drift: list[Any] | None = None,
) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    rng = random.Random(seed + checkpoint_index * 97)

    # Evaluate on current tier + replay sample across earlier tiers
    episodes: list[EvalEpisodeSpec] = generate_eval_suite(
        tier=checkpoint_index, episodes_per_env=eval_episodes_per_env, rng=rng
    )
    replay_tiers: dict[int, list[EvalEpisodeSpec]] = {}
    if checkpoint_index > 1:
        replay_per_tier = max(2, eval_episodes_per_env // 3)
        for prev_t in range(1, checkpoint_index):
            sub_suite = generate_eval_suite(tier=prev_t, episodes_per_env=replay_per_tier, rng=rng)
            replay_tiers[prev_t] = sub_suite

    all_records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    tac_probs: list[float] = []
    struct_probs: list[float] = []
    shift_recoveries: list[float] = []

    for ep in episodes:
        ep_t0 = time.perf_counter()
        state = ep.env.clone()
        goal_t = torch.tensor([state.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
        h_goal = model.phase1.goal_encoder.encode_goal_tokens(goal_t)
        z0_goal = rms_norm0(torch.mean(h_goal, dim=1))
        z_sub = model.project_goal_to_condition_space(z0_goal)
        mot_state = MotivationState()

        steps = 0
        solver_turn = True
        pruned_total = 0
        expansions_total = 0
        kl_list: list[float] = []
        root_val = 0.0
        root_dwin = 0.0
        root_depth = 1
        root_psi = 0.5
        prev_pruned = 0
        prev_depth = 1
        prev_novelty = 0.0
        prev_action: int | None = None
        shift_triggered = False

        while state.outcome == "ongoing" and steps < ep.max_steps:
            if solver_turn:
                focus, cur, shift, reset_g = mot_state.step(
                    d_rem=ep.oracle_distance if steps == 0 else root_dwin,
                    value_now=root_val,
                    is_two_player=bool(state.is_two_player),
                    pruned_leaves=prev_pruned,
                    chosen_depth=prev_depth,
                    novelty=prev_novelty,
                )
                if reset_g:
                    z_sub = model.project_goal_to_condition_space(z0_goal)
                res = run_search_move(
                    model=model,
                    bank_s=bank_s,
                    bank_o=bank_o,
                    depth_reg=depth_reg,
                    state=state,
                    z_sub=z_sub,
                    z0_goal=z0_goal,
                    focus=focus,
                    curiosity=cur,
                    shift=shift,
                    prev_action=prev_action,
                )
                if steps == 0:
                    root_val = res["value"]
                    root_dwin = res["d_win"]
                    root_depth = res["depth"]
                    root_psi = res.get("psi", 0.5)
                    r_scores = res.get("router_scores")
                    if r_scores is not None:
                        tac_mass = float(sum(r_scores[: model.router.tactical_count]))
                        if ep.is_tactical:
                            tac_probs.append(tac_mass)
                        else:
                            struct_probs.append(tac_mass)
                if shift > 0.5:
                    shift_triggered = True
                z_sub = res["updated_subgoal"]
                prev_pruned = res["pruned"]
                prev_depth = res["depth"]
                prev_novelty = res["novelty"]
                pruned_total += res["pruned"]
                expansions_total += res["expansions"]
                if res["kl_gain"] > 0:
                    kl_list.append(res["kl_gain"])
                chosen_act = res["action"]
                prev_action = chosen_act
                _, changed = state.step(chosen_act)
                if changed:
                    solver_turn = False
                steps += 1
            else:
                # Deterministic shallow opponent defender
                if ep.env_name == "draughts100":
                    opp_act, _ = solve_draughts100(state, depth=1)
                else:
                    opp_act, _ = solve_chess(state, depth=1)
                if opp_act is None:
                    break
                _, changed = state.step(opp_act)
                if changed:
                    solver_turn = True

        ep_ms = (time.perf_counter() - ep_t0) * 1000.0
        if ep.env_name == "rubik":
            solved = state.outcome == "solved"
        else:
            solved = (state.outcome == "side_to_move_lost") and (not solver_turn)

        if shift_triggered:
            shift_recoveries.append(1.0 if solved else 0.0)

        opt_ratio = (
            min(1.0, float(ep.oracle_distance) / float(max(1, steps)))
            if solved
            else 0.0
        )
        all_records.append(
            {
                "env_name": ep.env_name,
                "difficulty": ep.difficulty,
                "solved": 1.0 if solved else 0.0,
                "ms": ep_ms,
                "steps": steps,
                "oracle_dist": ep.oracle_distance,
                "pred_dist": root_dwin,
                "oracle_val": ep.oracle_value,
                "pred_val": root_val,
                "depth": float(root_depth),
                "psi": float(root_psi),
                "opt_ratio": opt_ratio,
                "kl_gain": float(np.mean(kl_list)) if kl_list else 0.0,
                "pruned": pruned_total,
                "expansions": expansions_total,
            }
        )

    total_sec = max(1e-6, time.perf_counter() - t_start)

    # Latent tree drift ratio & subgoal shift recovery on trajectory probe
    drift_ratio = 0.0
    if trajectories_for_drift:
        drifts: list[float] = []
        for traj in trajectories_for_drift[:24]:
            if len(traj.actions) < 2:
                continue
            k_len = min(len(traj.actions), 6)
            obs_t = torch.tensor(traj.obs_seq[: k_len + 1], dtype=torch.long, device=device)
            z_bars = model.phase1.ema_cond_encoder(obs_t)
            z_roll = z_bars[0:1]
            for k in range(k_len):
                act_t = torch.tensor([traj.actions[k]], dtype=torch.long, device=device)
                u_hat = model.phase1.action_encoder.encode_single(z_roll, act_t)
                z_roll = model.phase1.predictor.step(z_roll, u_hat)
                target = z_bars[k + 1 : k + 2]
                num = float(torch.linalg.norm(z_roll - target).item())
                den = max(1e-8, float(torch.linalg.norm(target).item()))
                drifts.append(num / den)

            # Subgoal shift probe: test whether shift=1 moves subgoal closer to future latent z_bars[-1]
            goal_t = torch.tensor([traj.goal_tokens], dtype=torch.long, device=device)
            z0_g = rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(goal_t), dim=1))
            z_sub0 = model.project_goal_to_condition_space(z0_g)
            z_fut = z_bars[-1:]
            cos_before = float(F.cosine_similarity(z_sub0, z_fut).item())
            z_next_sub = model.subgoal_expert(z_bars[0:1], z_sub0, z_sub0)
            cos_after = float(F.cosine_similarity(z_next_sub, z_fut).item())
            shift_recoveries.append(1.0 if cos_after >= cos_before else 0.0)
        if drifts:
            drift_ratio = float(np.mean(drifts))

    def _agg(recs: list[dict[str, Any]]) -> dict[str, float]:
        if not recs:
            return {
                "solve_rate": 0.0,
                "avg_ms_per_episode": 0.0,
                "solutions_per_second": 0.0,
                "route_optimality_ratio": 0.0,
                "verifier_distance_mae": 0.0,
                "verifier_value_brier": 0.0,
                "search_policy_gain_kl": 0.0,
                "depth_difficulty_correlation": 0.0,
                "dead_branch_prune_yield": 0.0,
                "episodes": 0,
            }
        n = len(recs)
        n_solved = sum(int(r["solved"]) for r in recs)
        tot_ms = sum(r["ms"] for r in recs)
        solved_opts = [r["opt_ratio"] for r in recs if r["solved"] > 0.5]
        dist_errs = [abs(r["pred_dist"] - r["oracle_dist"]) for r in recs]
        briers = [
            (((r["pred_val"] + 1.0) * 0.5) - ((r["oracle_val"] + 1.0) * 0.5)) ** 2
            for r in recs
        ]
        kls = [r["kl_gain"] for r in recs if r["kl_gain"] > 0]
        tot_pruned = sum(r["pruned"] for r in recs)
        tot_exp = sum(r["expansions"] for r in recs)
        d_corr = _pearson_corr([r["depth"] for r in recs], [r["oracle_dist"] for r in recs])
        if d_corr == 0.0 and any("psi" in r for r in recs):
            d_corr = _pearson_corr([r.get("psi", 0.5) for r in recs], [r["oracle_dist"] for r in recs])
        return {
            "solve_rate": float(n_solved) / float(n),
            "avg_ms_per_episode": float(tot_ms) / float(n),
            "solutions_per_second": float(n_solved) / max(1e-6, tot_ms / 1000.0),
            "route_optimality_ratio": float(np.mean(solved_opts)) if solved_opts else 0.0,
            "verifier_distance_mae": float(np.mean(dist_errs)),
            "verifier_value_brier": float(np.mean(briers)),
            "search_policy_gain_kl": float(np.mean(kls)) if kls else 0.0,
            "depth_difficulty_correlation": d_corr,
            "dead_branch_prune_yield": float(tot_pruned) / float(max(1, tot_exp)),
            "episodes": n,
        }

    overall = _agg(all_records)
    overall["solutions_per_second"] = float(sum(int(r["solved"]) for r in all_records)) / total_sec
    overall["latent_tree_drift_ratio"] = drift_ratio
    overall["moe_family_specialization_gap"] = (
        (float(np.mean(tac_probs)) if tac_probs else 0.5)
        - (float(np.mean(struct_probs)) if struct_probs else 0.5)
    )
    overall["subgoal_shift_recovery_rate"] = (
        float(np.mean(shift_recoveries)) if shift_recoveries else 0.0
    )

    by_env: dict[str, Any] = {}
    for ename in ["rubik", "draughts100", "chess", "chess960"]:
        by_env[ename] = _agg([r for r in all_records if r["env_name"] == ename])

    # Cross-difficulty probe (Easy=tier 2, Medium=tier 6, Hard=tier 10) for consistent 12xDifficulty matrix
    diff_records: list[dict[str, Any]] = list(all_records)
    probe_tiers = [("easy", 2), ("medium", 6), ("hard", 10)]
    probe_per_env = max(2, eval_episodes_per_env // 3)
    for dlabel, ptier in probe_tiers:
        if ptier == checkpoint_index:
            continue
        p_suite = generate_eval_suite(tier=ptier, episodes_per_env=probe_per_env, rng=rng)
        for pep in p_suite:
            ep_t0 = time.perf_counter()
            st = pep.env.clone()
            gt = torch.tensor([st.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
            z0g = rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(gt), dim=1))
            zsub = model.project_goal_to_condition_space(z0g)
            s_turn = True
            p_steps = 0
            r_val, r_dwin, r_depth = 0.0, pep.oracle_distance, 1
            for _ in range(pep.max_steps):
                if st.outcome != "ongoing":
                    break
                if s_turn:
                    r = run_search_move(model, bank_s, bank_o, depth_reg, st, zsub, z0g, 0.5, 0.0, 0.0, max_sims_cap=8)
                    if p_steps == 0:
                        r_val, r_dwin, r_depth = r["value"], r["d_win"], r["depth"]
                    _, chg = st.step(r["action"])
                    if chg:
                        s_turn = False
                    p_steps += 1
                else:
                    oa, _ = solve_draughts100(st, depth=1) if pep.env_name == "draughts100" else solve_chess(st, depth=1)
                    if oa is None:
                        break
                    _, chg = st.step(oa)
                    if chg:
                        s_turn = True
            ep_ms = (time.perf_counter() - ep_t0) * 1000.0
            ok = (st.outcome == "solved") if pep.env_name == "rubik" else (st.outcome == "side_to_move_lost" and not s_turn)
            diff_records.append(
                {
                    "env_name": pep.env_name,
                    "difficulty": dlabel,
                    "solved": 1.0 if ok else 0.0,
                    "ms": ep_ms,
                    "steps": p_steps,
                    "oracle_dist": pep.oracle_distance,
                    "pred_dist": r_dwin,
                    "oracle_val": pep.oracle_value,
                    "pred_val": r_val,
                    "depth": float(r_depth),
                    "opt_ratio": min(1.0, float(pep.oracle_distance) / float(max(1, p_steps))) if ok else 0.0,
                    "kl_gain": 0.0,
                    "pruned": 0,
                    "expansions": 0,
                }
            )

    by_diff: dict[str, Any] = {}
    for dname in ["easy", "medium", "hard"]:
        sub = [r for r in diff_records if r["difficulty"] == dname]
        if sub:
            by_diff[dname] = _agg(sub)

    # Replay retention on earlier tiers (quick policy+search solve pass)
    tier_retention: dict[str, float] = {}
    for prev_t, prev_eps in replay_tiers.items():
        hits = 0
        for pep in prev_eps:
            st = pep.env.clone()
            gt = torch.tensor([st.encode_goal(solver_to_move=True)], dtype=torch.long, device=device)
            z0g = rms_norm0(torch.mean(model.phase1.goal_encoder.encode_goal_tokens(gt), dim=1))
            zsub = model.project_goal_to_condition_space(z0g)
            s_turn = True
            for _ in range(pep.max_steps):
                if st.outcome != "ongoing":
                    break
                if s_turn:
                    r = run_search_move(model, bank_s, bank_o, depth_reg, st, zsub, z0g, 0.5, 0.0, 0.0, max_sims_cap=8)
                    _, chg = st.step(r["action"])
                    if chg:
                        s_turn = False
                else:
                    oa, _ = solve_draughts100(st, depth=1) if pep.env_name == "draughts100" else solve_chess(st, depth=1)
                    if oa is None:
                        break
                    _, chg = st.step(oa)
                    if chg:
                        s_turn = True
            ok = (st.outcome == "solved") if pep.env_name == "rubik" else (st.outcome == "side_to_move_lost" and not s_turn)
            if ok:
                hits += 1
        tier_retention[f"tier_{prev_t:02d}"] = float(hits) / float(max(1, len(prev_eps)))
    tier_retention[f"tier_{checkpoint_index:02d}"] = overall["solve_rate"]

    return {
        "schema_version": 2,
        "checkpoint": f"ckpt-{checkpoint_index:02d}",
        "checkpoint_index": checkpoint_index,
        "overall": overall,
        "by_env": by_env,
        "by_difficulty": by_diff,
        "replay_retention": {"tier_solve_rates": tier_retention},
        "bank_health": {
            "bank_s_utilization": bank_s.utilization(),
            "bank_o_utilization": bank_o.utilization(),
            "router_load_bias": [float(x) for x in model.router.load_bias],
        },
    }


def save_eval_metrics(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p
