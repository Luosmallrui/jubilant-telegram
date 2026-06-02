"""
=========================================================================
FAIR 5-WAY COMPARISON WITH ResDR-Realloc
=========================================================================

Methods compared under the same data split / local epochs / optimizer / heads:
  1) FedAvg + MoE LoRA
  2) FedLEASE
  3) FedAvg + Single LoRA
  4) FedLEASE-ResDR-SVD        (grow-only dynamic rank + update-space SVD)
  5) FedLEASE-ResDR-Realloc    (floor + grow + shrink/reallocate + residual-SVD init)

Optional ablations via --include_ablation:
  - Realloc-UpdateSVD: previous update-space SVD projection.
  - Realloc-RandomInit: residual rank allocation, random new-rank init.
  - Realloc-FactorAvg: residual rank allocation, no special new-rank init.

Fairness convention:
  - Fixed-rank methods use --rank.
  - Dynamic-rank methods target average active rank == --rank.
  - Realloc only moves rank under a fixed active-rank budget: every shrink is
    paired with one grow, so total active rank is unchanged during reallocation.

Recommended run:
  python compare_5_methods_resdr_realloc.py \
    --num_rounds 50 \
    --local_epochs 3 \
    --samples_per_client 500 \
    --rank 8 \
    --rank_init 2 \
    --rank_floor 4 \
    --rank_max 16

=========================================================================
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from fair_comparison_resdr_factor_avg import (
    DomainHeads,
    FedLEASEModel,
    FedLEASEResidualModel,
    _aggregate_residual_score_states,
    _rank_gini,
    _sanitize_hf_endpoint_envs,
    aggregate_domain_heads,
    aggregate_fedlease,
    aggregate_fedlease_resdr_svd,
    evaluate,
    train_client,
)
from real_data_validate_optimized import (
    setup_datasets,
    tokenize_data_flat,
    tokenize_to_datasets,
)


# -------------------------------------------------------------------------
# Reproducibility / housekeeping
# -------------------------------------------------------------------------


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class SharedContext:
    device: str
    use_amp: bool
    base: nn.Module
    client_datasets: Dict[int, object]
    client_ids: List[int]
    client_domains_map: Dict[int, int]
    client_test_data: Dict[int, dict]
    domain_heads_config: Dict[int, int]
    client_clusters: Dict[int, int]
    num_clusters: int


# -------------------------------------------------------------------------
# FedAvg + MoE LoRA and FedAvg + Single LoRA with the same per-domain heads
# used by FedLEASE / ResDR.
# -------------------------------------------------------------------------


class FedAvgMoEModel(nn.Module):
    """Frozen RoBERTa + MoE LoRA trained by ordinary FedAvg."""

    def __init__(self, base_model, num_experts, rank=8, top_k=2, router_hidden=64, domain_heads_config=None):
        super().__init__()
        # Reuse FedLEASE's MoE layer implementation but do not call register_expert;
        # therefore all experts are trainable on each client.
        from fair_comparison_resdr_factor_avg import FedLEASEMoELayer

        self.base = base_model
        self.base.requires_grad_(False)
        self.num_experts = num_experts
        self.moe_layers = nn.ModuleList()

        for layer in self.base.encoder.layer:
            q_moe = FedLEASEMoELayer(
                layer.attention.self.query,
                num_experts,
                rank=rank,
                top_k=top_k,
                router_hidden=router_hidden,
            )
            v_moe = FedLEASEMoELayer(
                layer.attention.self.value,
                num_experts,
                rank=rank,
                top_k=top_k,
                router_hidden=router_hidden,
            )
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        self.domain_heads = DomainHeads(base_model.config.hidden_size, domain_heads_config)

    def forward(self, input_ids, attention_mask, domain_id=None, **kwargs):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        return self.domain_heads(pooled, domain_id)

    def get_trainable_params(self):
        params = []
        for moe in self.moe_layers:
            params.append(moe.A_weight)
            params.append(moe.B_weight)
            params.extend(moe.router.parameters())
        params.extend(self.domain_heads.parameters())
        return params

    def get_all_expert_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            for expert_idx in range(self.num_experts):
                states[f"layer_{i}_expert_{expert_idx}"] = moe.get_expert_states(expert_idx)
        return states

    def load_all_expert_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            for expert_idx in range(self.num_experts):
                key = f"layer_{i}_expert_{expert_idx}"
                if key in states:
                    moe.set_expert_states(expert_idx, states[key])

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {k: v.clone() for k, v in moe.router.state_dict().items()}
        return states

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.load_state_dict(states[key])


class LoRALinear(nn.Module):
    def __init__(self, original_linear, rank=8):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.rank = rank
        self.scale = 8.0 / max(float(rank), 1.0)
        self.A = nn.Linear(self.in_features, rank, bias=False)
        self.B = nn.Linear(rank, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.original(x) + self.B(self.A(x)) * self.scale


class FedAvgSingleLoRAModel(nn.Module):
    """Frozen RoBERTa + one LoRA adapter per query/value projection + per-domain heads."""

    def __init__(self, base_model, rank=8, domain_heads_config=None):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)
        self.lora_layers = nn.ModuleList()

        for layer in self.base.encoder.layer:
            q_lora = LoRALinear(layer.attention.self.query, rank=rank)
            v_lora = LoRALinear(layer.attention.self.value, rank=rank)
            layer.attention.self.query = q_lora
            layer.attention.self.value = v_lora
            self.lora_layers.extend([q_lora, v_lora])

        self.domain_heads = DomainHeads(base_model.config.hidden_size, domain_heads_config)

    def forward(self, input_ids, attention_mask, domain_id=None, **kwargs):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        return self.domain_heads(pooled, domain_id)

    def get_trainable_params(self):
        params = []
        for layer in self.lora_layers:
            params.extend(layer.A.parameters())
            params.extend(layer.B.parameters())
        params.extend(self.domain_heads.parameters())
        return params

    def get_lora_states(self):
        return {k: v.clone() for k, v in self.lora_layers.state_dict().items()}

    def load_lora_states(self, states):
        self.lora_layers.load_state_dict(states)


# -------------------------------------------------------------------------
# Aggregation helpers for the additional baselines.
# -------------------------------------------------------------------------


def aggregate_fedavg_moe(global_model, client_results, client_domains_map, device):
    """Simple FedAvg over all MoE experts, routers, and per-domain heads."""
    all_clients = list(client_results.keys())
    n = len(all_clients)
    if n == 0:
        return

    ref_expert = client_results[all_clients[0]]["expert_states"]
    avg_expert = {}
    for key in ref_expert:
        avg = {}
        for pn in ref_expert[key]:
            avg[pn] = sum(client_results[cid]["expert_states"][key][pn].to(device) for cid in all_clients) / n
        avg_expert[key] = avg
    global_model.load_all_expert_states(avg_expert)

    ref_router = client_results[all_clients[0]]["router_states"]
    avg_router = {}
    for key in ref_router:
        avg = {}
        for pn in ref_router[key]:
            avg[pn] = sum(client_results[cid]["router_states"][key][pn].to(device) for cid in all_clients) / n
        avg_router[key] = avg
    global_model.load_router_states(avg_router)

    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )


def aggregate_fedavg_single_lora(global_model, client_results, client_domains_map, device):
    """Simple FedAvg over single-LoRA adapters and per-domain heads."""
    all_clients = list(client_results.keys())
    n = len(all_clients)
    if n == 0:
        return

    ref_lora = client_results[all_clients[0]]["lora_states"]
    avg_lora = {}
    for key in ref_lora:
        avg_lora[key] = sum(client_results[cid]["lora_states"][key].to(device) for cid in all_clients) / n
    global_model.load_lora_states(avg_lora)

    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )


# -------------------------------------------------------------------------
# ResDR-Realloc
# -------------------------------------------------------------------------


def _clamp_rank_hparams(rank_init: int, rank_floor: int, rank_target: int, rank_max: int) -> Tuple[int, int, int, int]:
    rank_max = max(1, int(rank_max))
    rank_target = max(1, min(int(rank_target), rank_max))
    rank_init = max(1, min(int(rank_init), rank_target))
    rank_floor = max(1, min(int(rank_floor), rank_target))
    return rank_init, rank_floor, rank_target, rank_max


def _demand_from_score_state(
    st: Dict[str, float],
    active_rank: int,
    rank_floor: int,
    tau: float,
    usage_alpha: float,
    rank_gamma: float,
    eps: float = 1e-8,
) -> float:
    usage = max(float(st.get("usage", 0.0)), 0.0)
    residual = max(float(st.get("residual", 0.0)), 0.0)
    confidence = max(float(st.get("confidence", 0.0)), 0.0)
    rank_excess = max(int(active_rank) - int(rank_floor), 0)
    return float(
        confidence
        * np.log1p(residual / max(float(tau), eps))
        * ((usage + eps) ** float(usage_alpha))
        / (((rank_excess + 1.0) ** float(rank_gamma)) + eps)
    )


def _get_rank_stats(global_model) -> Dict[str, float]:
    ranks = []
    for moe in global_model.moe_layers:
        ranks.extend([int(x) for x in moe.active_rank.detach().cpu().tolist()])
    total = int(sum(ranks)) if ranks else 0
    return {
        "avg_active_rank": float(np.mean(ranks)) if ranks else 0.0,
        "min_active_rank": int(min(ranks)) if ranks else 0,
        "max_active_rank": int(max(ranks)) if ranks else 0,
        "rank_gini": _rank_gini(ranks),
        "total_active_rank": total,
    }


def _snapshot_active_ranks(global_model) -> Dict[Tuple[int, int], int]:
    ranks = {}
    for layer_idx, moe in enumerate(global_model.moe_layers):
        for expert_idx, rank in enumerate(moe.active_rank.detach().cpu().tolist()):
            ranks[(layer_idx, expert_idx)] = int(rank)
    return ranks


def _aggregate_resdr_factor_states_preserve_rank(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    device,
) -> None:
    """Average LoRA factors within each cluster while keeping server ranks."""
    for cluster_id in range(num_clusters):
        members = [cid for cid, c in client_clusters.items() if c == cluster_id]
        if not members:
            continue
        total_data = sum(client_results[cid]["data_size"] for cid in members)
        if total_data <= 0:
            continue
        weights = {cid: client_results[cid]["data_size"] / total_data for cid in members}
        ref_states = client_results[members[0]].get("expert_states", {})
        for key in ref_states:
            try:
                layer_idx = int(key.split("layer_")[1].split("_expert_")[0])
            except Exception:
                continue
            moe = global_model.moe_layers[layer_idx]
            avg_a = None
            avg_b = None
            for cid in members:
                state = client_results[cid]["expert_states"][key]
                w = weights[cid]
                a = state["A_weight"].to(device)
                b = state["B_weight"].to(device)
                avg_a = a * w if avg_a is None else avg_a + a * w
                avg_b = b * w if avg_b is None else avg_b + b * w
            if avg_a is not None and avg_b is not None:
                moe.A_weight.data[cluster_id].copy_(avg_a)
                moe.B_weight.data[cluster_id].copy_(avg_b)


def _apply_random_init_to_new_ranks(global_model, before_ranks: Dict[Tuple[int, int], int]) -> int:
    initialized = 0
    for layer_idx, moe in enumerate(global_model.moe_layers):
        for expert_idx in range(moe.num_experts):
            before = int(before_ranks.get((layer_idx, expert_idx), 0))
            after = int(moe.active_rank[expert_idx].item())
            if after <= before:
                continue
            nn.init.kaiming_uniform_(moe.A_weight.data[expert_idx, before:after])
            moe.B_weight.data[expert_idx, :, before:after].zero_()
            initialized += after - before
    return int(initialized)


def _apply_residual_svd_to_new_ranks(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    before_ranks: Dict[Tuple[int, int], int],
    device,
    init_scale=1.0,
) -> Dict[str, float]:
    initialized = 0
    missing = 0
    for cluster_id in range(num_clusters):
        members = [cid for cid, c in client_clusters.items() if c == cluster_id]
        if not members:
            continue
        total_data = sum(client_results[cid]["data_size"] for cid in members)
        if total_data <= 0:
            continue
        weights = {cid: client_results[cid]["data_size"] / total_data for cid in members}
        keys = set()
        for cid in members:
            keys.update(client_results[cid].get("residual_svd_states", {}).keys())

        for key in keys:
            try:
                layer_idx = int(key.split("layer_")[1].split("_expert_")[0])
            except Exception:
                continue
            moe = global_model.moe_layers[layer_idx]
            before = int(before_ranks.get((layer_idx, cluster_id), 0))
            after = int(moe.active_rank[cluster_id].item())
            add = after - before
            if add <= 0:
                continue

            residual_avg = None
            for cid in members:
                state = client_results[cid].get("residual_svd_states", {}).get(key)
                if state is None:
                    continue
                b = state["B_weight"].to(device).float()
                a = state["A_weight"].to(device).float()
                mat = b @ a
                w = weights[cid]
                residual_avg = mat * w if residual_avg is None else residual_avg + mat * w
            if residual_avg is None:
                missing += add
                continue

            k = min(add, residual_avg.size(0), residual_avg.size(1))
            try:
                u, s, vh = torch.linalg.svd(residual_avg.float(), full_matrices=False)
            except RuntimeError:
                u, s, vh = torch.linalg.svd(residual_avg.float().cpu(), full_matrices=False)
                u = u.to(device)
                s = s.to(device)
                vh = vh.to(device)

            s_root = torch.sqrt(torch.clamp(s[:k] * float(init_scale), min=1e-12))
            moe.B_weight.data[cluster_id, :, before:before + k].copy_(u[:, :k] * s_root.unsqueeze(0))
            moe.A_weight.data[cluster_id, before:before + k].copy_(s_root.unsqueeze(1) * vh[:k, :])
            initialized += k
            if k < add:
                missing += add - k

    return {
        "residual_svd_initialized": int(initialized),
        "residual_svd_missing": int(missing),
    }


def _grow_to_floor(global_model, num_clusters, rank_floor, max_grow_per_event) -> int:
    grown = 0
    for moe in global_model.moe_layers:
        for expert_idx in range(num_clusters):
            r = int(moe.active_rank[expert_idx].item())
            if r >= rank_floor:
                continue
            add = min(int(max_grow_per_event), int(rank_floor - r), int(moe.rank_max - r))
            if add > 0:
                grown += int(moe.grow_expert_rank(expert_idx, add))
    return int(grown)


def _build_demand_table(global_model, score_states, num_clusters, rank_floor, tau, usage_alpha, rank_gamma):
    rows = []
    for layer_idx, moe in enumerate(global_model.moe_layers):
        for expert_idx in range(num_clusters):
            r = int(moe.active_rank[expert_idx].item())
            key = f"layer_{layer_idx}_expert_{expert_idx}"
            st = score_states.get(key, {})
            demand = _demand_from_score_state(
                st,
                active_rank=r,
                rank_floor=rank_floor,
                tau=tau,
                usage_alpha=usage_alpha,
                rank_gamma=rank_gamma,
            )
            rows.append(
                {
                    "layer_idx": layer_idx,
                    "expert_idx": expert_idx,
                    "rank": r,
                    "demand": demand,
                    "key": key,
                }
            )
    return rows


def _grow_to_target_budget(
    global_model,
    score_states,
    num_clusters,
    rank_target,
    rank_floor,
    rank_max,
    max_grow_per_event,
    tau,
    usage_alpha,
    rank_gamma,
    force_target_rank_budget=True,
) -> int:
    """Grow ranks via global competitive budget allocation.

    Unlike the original per-layer uniform target, this implementation uses a
    single global rank budget across all layers/experts.  High-demand experts
    claim more of the budget while low-demand experts receive less — this
    naturally produces differentiated per-expert ranks instead of converging
    every expert to the same rank_target.
    """
    grown = 0

    num_layers = len(global_model.moe_layers)
    total_positions = num_layers * num_clusters
    global_target = int(total_positions * rank_target)
    global_current = int(_get_rank_stats(global_model)["total_active_rank"])
    global_budget = max(0, global_target - global_current)
    if global_budget <= 0:
        return 0

    rows = _build_demand_table(
        global_model, score_states, num_clusters, rank_floor,
        tau, usage_alpha, rank_gamma,
    )
    eligible = [r for r in rows if r["rank"] < rank_max]
    if not eligible:
        return 0

    total_demand = sum(r["demand"] for r in eligible)

    extra_budget_total = int(total_positions * (rank_target - rank_floor))

    for row in sorted(eligible, key=lambda x: x["demand"], reverse=True):
        if global_budget <= 0:
            break

        if total_demand > 0 and row["demand"] > 0:
            share = row["demand"] / total_demand
            individual_extra = int(round(share * extra_budget_total))
            individual_budget = int(rank_floor) + individual_extra
        elif force_target_rank_budget:
            individual_budget = int(rank_target)
        else:
            individual_budget = int(rank_floor)

        moe = global_model.moe_layers[row["layer_idx"]]
        old_r = int(moe.active_rank[row["expert_idx"]].item())
        target_r = max(int(rank_floor), min(int(rank_max), individual_budget))
        add = min(int(max_grow_per_event), max(0, target_r - old_r))

        rank_cap = int(global_budget)
        add = min(add, rank_cap)

        if add <= 0:
            continue
        actual = int(moe.grow_expert_rank(row["expert_idx"], add))
        global_budget -= actual
        grown += actual

    if not grown and force_target_rank_budget and global_budget > 0:
        for row in sorted(eligible, key=lambda x: x["demand"], reverse=True):
            if global_budget <= 0:
                break
            moe = global_model.moe_layers[row["layer_idx"]]
            old_r = int(moe.active_rank[row["expert_idx"]].item())
            add = min(int(max_grow_per_event), int(rank_max - old_r), int(global_budget))
            if add <= 0:
                continue
            actual = int(moe.grow_expert_rank(row["expert_idx"], add))
            global_budget -= actual
            grown += actual

    return int(grown)


def _reallocate_one_rank_pass(
    global_model,
    score_states,
    num_clusters,
    rank_floor,
    rank_max,
    tau,
    usage_alpha,
    rank_gamma,
    min_gain_ratio,
    eps=1e-8,
) -> bool:
    rows = _build_demand_table(
        global_model,
        score_states,
        num_clusters,
        rank_floor,
        tau,
        usage_alpha,
        rank_gamma,
    )
    receivers = [r for r in rows if r["rank"] < rank_max]
    donors = [r for r in rows if r["rank"] > rank_floor]
    if not receivers or not donors:
        return False

    # Donor surplus: low demand and many ranks above floor are most suitable.
    for row in donors:
        row["surplus"] = max(row["rank"] - rank_floor, 0) / (row["demand"] + eps)

    receivers.sort(key=lambda x: x["demand"], reverse=True)
    donors.sort(key=lambda x: x["surplus"], reverse=True)

    for rec in receivers:
        for donor in donors:
            if rec["layer_idx"] == donor["layer_idx"] and rec["expert_idx"] == donor["expert_idx"]:
                continue
            if rec["demand"] <= donor["demand"] * float(min_gain_ratio):
                continue

            donor_moe = global_model.moe_layers[donor["layer_idx"]]
            rec_moe = global_model.moe_layers[rec["layer_idx"]]
            donor_r = int(donor_moe.active_rank[donor["expert_idx"]].item())
            rec_r = int(rec_moe.active_rank[rec["expert_idx"]].item())
            if donor_r <= rank_floor or rec_r >= rank_max:
                continue

            donor_moe.set_active_rank(donor["expert_idx"], donor_r - 1)
            rec_moe.set_active_rank(rec["expert_idx"], rec_r + 1)
            return True

    return False


def _server_realloc_rank_update(
    global_model,
    score_states,
    num_clusters,
    rank_target,
    rank_floor,
    rank_max,
    rnd,
    grow_interval=2,
    grow_warmup_rounds=2,
    realloc_interval=3,
    realloc_warmup_rounds=10,
    max_grow_per_event=1,
    max_realloc_per_round=24,
    min_realloc_gain_ratio=1.2,
    demand_tau=1.0,
    demand_usage_alpha=1.0,
    demand_rank_gamma=1.0,
    force_target_rank_budget=True,
) -> Dict[str, float]:
    """Floor + residual-aware grow + fixed-budget reallocation."""
    before_total = _get_rank_stats(global_model)["total_active_rank"]
    floor_grown = 0
    demand_grown = 0
    moved = 0

    grow_event = rnd >= grow_warmup_rounds and grow_interval > 0 and ((rnd - grow_warmup_rounds) % grow_interval == 0)
    if grow_event:
        floor_grown = _grow_to_floor(
            global_model,
            num_clusters=num_clusters,
            rank_floor=rank_floor,
            max_grow_per_event=max_grow_per_event,
        )
        demand_grown = _grow_to_target_budget(
            global_model,
            score_states=score_states,
            num_clusters=num_clusters,
            rank_target=rank_target,
            rank_floor=rank_floor,
            rank_max=rank_max,
            max_grow_per_event=max_grow_per_event,
            tau=demand_tau,
            usage_alpha=demand_usage_alpha,
            rank_gamma=demand_rank_gamma,
            force_target_rank_budget=force_target_rank_budget,
        )

    realloc_event = (
        rnd >= realloc_warmup_rounds
        and realloc_interval > 0
        and ((rnd - realloc_warmup_rounds) % realloc_interval == 0)
    )
    total_before_realloc = _get_rank_stats(global_model)["total_active_rank"]
    if realloc_event:
        for _ in range(int(max_realloc_per_round)):
            ok = _reallocate_one_rank_pass(
                global_model,
                score_states=score_states,
                num_clusters=num_clusters,
                rank_floor=rank_floor,
                rank_max=rank_max,
                tau=demand_tau,
                usage_alpha=demand_usage_alpha,
                rank_gamma=demand_rank_gamma,
                min_gain_ratio=min_realloc_gain_ratio,
            )
            if not ok:
                break
            moved += 1

    total_after_realloc = _get_rank_stats(global_model)["total_active_rank"]
    if total_after_realloc != total_before_realloc:
        raise RuntimeError(
            f"Reallocation changed total active rank: before={total_before_realloc}, after={total_after_realloc}"
        )

    stats = _get_rank_stats(global_model)
    demands = _build_demand_table(
        global_model,
        score_states,
        num_clusters,
        rank_floor,
        demand_tau,
        demand_usage_alpha,
        demand_rank_gamma,
    )
    demand_values = [r["demand"] for r in demands]
    stats.update(
        {
            "grown": int(floor_grown + demand_grown),
            "floor_grown": int(floor_grown),
            "demand_grown": int(demand_grown),
            "reallocated": int(moved),
            "growth_event": bool(grow_event),
            "realloc_event": bool(realloc_event),
            "rank_budget_before": int(before_total),
            "rank_budget_after": int(stats["total_active_rank"]),
            "demand_mean": float(np.mean(demand_values)) if demand_values else 0.0,
            "demand_max": float(np.max(demand_values)) if demand_values else 0.0,
        }
    )
    return stats


def _svd_project_resdr_updates(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
    rank_max,
) -> Dict[str, float]:
    consensus_ranks = []
    for cluster_id in range(num_clusters):
        members = [cid for cid, c in client_clusters.items() if c == cluster_id]
        if not members:
            continue
        total_data = sum(client_results[cid]["data_size"] for cid in members)
        if total_data <= 0:
            continue
        weights = {cid: client_results[cid]["data_size"] / total_data for cid in members}
        ref_payload = client_results[members[0]]["update_states"]

        svd_states = {}
        for key in ref_payload:
            try:
                layer_idx = int(key.split("layer_")[1].split("_expert_")[0])
            except Exception:
                continue

            target_rank = int(global_model.moe_layers[layer_idx].active_rank[cluster_id].item())
            target_rank = max(0, min(int(rank_max), target_rank))
            if target_rank <= 0:
                continue

            delta_avg = None
            for cid in members:
                delta = client_results[cid]["update_states"][key]["delta_w"].to(device)
                w = weights[cid]
                delta_avg = delta * w if delta_avg is None else delta_avg + delta * w
            if delta_avg is None:
                continue

            max_possible = min(target_rank, delta_avg.size(0), delta_avg.size(1))
            mat = delta_avg.float()
            try:
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            except RuntimeError:
                u, s, vh = torch.linalg.svd(mat.cpu(), full_matrices=False)
                u = u.to(device)
                s = s.to(device)
                vh = vh.to(device)

            s_root = torch.sqrt(torch.clamp(s[:max_possible], min=1e-12))
            b_new = u[:, :max_possible] * s_root.unsqueeze(0)
            a_new = s_root.unsqueeze(1) * vh[:max_possible, :]

            svd_states[key] = {
                "A_weight": a_new,
                "B_weight": b_new,
                "rank": max_possible,
            }
            consensus_ranks.append(max_possible)

        global_model.load_cluster_from_svd(cluster_id, svd_states)

    # Router: average over all clients, same as ResDR-SVD.
    all_clients = list(client_results.keys())
    n = len(all_clients)
    avg_router = {}
    ref_router = client_results[all_clients[0]]["router_states"]
    for key in ref_router:
        avg = {}
        for pn in ref_router[key]:
            avg[pn] = sum(client_results[cid]["router_states"][key][pn].to(device) for cid in all_clients) / n
        avg_router[key] = avg
    global_model.load_router_states(avg_router)

    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )

    return {
        "avg_consensus_rank": float(np.mean(consensus_ranks)) if consensus_ranks else 0.0,
    }




def _all_ranks_at_least(global_model, rank_floor: int) -> bool:
    """Return True only when every layer/expert active rank has reached rank_floor."""
    for moe in global_model.moe_layers:
        if int(moe.active_rank.min().item()) < int(rank_floor):
            return False
    return True


def _server_floor_then_demand_grow_update(
    global_model,
    score_states,
    num_clusters,
    rank_target,
    rank_floor,
    rank_max,
    rnd,
    num_rounds,
    grow_interval=2,
    warmup_rounds=2,
    stop_rounds=2,
    max_grow_per_event=1,
    demand_tau=1.0,
    demand_usage_alpha=1.0,
    demand_rank_gamma=1.0,
    force_target_rank_budget=True,
):
    """
    Grow-only ResDR-SVD scheduler with two stages:
      Stage 1: all layer/expert LoRA ranks uniformly grow to rank_floor.
      Stage 2: only after all ranks reach rank_floor, residual/demand score
               chooses individual layer/expert positions to grow further.
    """
    stats_before = _get_rank_stats(global_model)
    grown = 0
    floor_grown = 0
    demand_grown = 0
    phase = "hold"

    can_grow = (
        rnd >= warmup_rounds
        and (stop_rounds <= 0 or rnd < num_rounds - stop_rounds)
        and grow_interval > 0
        and ((rnd - warmup_rounds) % grow_interval == 0)
    )

    if can_grow:
        target_global_total = int(len(global_model.moe_layers) * num_clusters * rank_target)
        current_global_total = int(_get_rank_stats(global_model)["total_active_rank"])

        if not _all_ranks_at_least(global_model, rank_floor):
            phase = "uniform_floor_grow"
            # Important: during this phase, do not do demand-based grow.
            # This guarantees every LoRA reaches rank_floor first.
            floor_grown = _grow_to_floor(
                global_model,
                num_clusters=num_clusters,
                rank_floor=rank_floor,
                max_grow_per_event=max_grow_per_event,
            )
            grown += floor_grown

        elif current_global_total < target_global_total:
            phase = "residual_demand_grow"
            demand_grown = _grow_to_target_budget(
                global_model,
                score_states=score_states,
                num_clusters=num_clusters,
                rank_target=rank_target,
                rank_floor=rank_floor,
                rank_max=rank_max,
                max_grow_per_event=max_grow_per_event,
                tau=demand_tau,
                usage_alpha=demand_usage_alpha,
                rank_gamma=demand_rank_gamma,
                force_target_rank_budget=force_target_rank_budget,
            )
            grown += demand_grown

        else:
            phase = "target_budget_reached"

    stats = _get_rank_stats(global_model)
    demands = _build_demand_table(
        global_model,
        score_states,
        num_clusters,
        rank_floor,
        demand_tau,
        demand_usage_alpha,
        demand_rank_gamma,
    )
    demand_values = [r["demand"] for r in demands]

    stats.update(
        {
            "grown": int(grown),
            "floor_grown": int(floor_grown),
            "demand_grown": int(demand_grown),
            "growth_event": bool(can_grow),
            "growth_phase": phase,
            "target_global_rank_budget": int(len(global_model.moe_layers) * num_clusters * rank_target),
            "rank_budget_before": int(stats_before["total_active_rank"]),
            "rank_budget_after": int(stats["total_active_rank"]),
            "demand_mean": float(np.mean(demand_values)) if demand_values else 0.0,
            "demand_max": float(np.max(demand_values)) if demand_values else 0.0,
        }
    )
    return stats


def aggregate_fedlease_resdr_svd_floor_then_grow(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
    rank_target,
    rank_floor,
    rank_max,
    rnd,
    num_rounds,
    grow_interval=2,
    warmup_rounds=2,
    stop_rounds=2,
    max_grow_per_event=1,
    demand_tau=1.0,
    demand_usage_alpha=1.0,
    demand_rank_gamma=1.0,
    force_target_rank_budget=True,
):
    """FedLEASE-ResDR-SVD: uniform floor grow first, then selective residual/demand grow."""
    score_states = _aggregate_residual_score_states(client_results, client_clusters, num_clusters)

    rank_stats = _server_floor_then_demand_grow_update(
        global_model,
        score_states=score_states,
        num_clusters=num_clusters,
        rank_target=rank_target,
        rank_floor=rank_floor,
        rank_max=rank_max,
        rnd=rnd,
        num_rounds=num_rounds,
        grow_interval=grow_interval,
        warmup_rounds=warmup_rounds,
        stop_rounds=stop_rounds,
        max_grow_per_event=max_grow_per_event,
        demand_tau=demand_tau,
        demand_usage_alpha=demand_usage_alpha,
        demand_rank_gamma=demand_rank_gamma,
        force_target_rank_budget=force_target_rank_budget,
    )

    svd_stats = _svd_project_resdr_updates(
        global_model,
        client_results=client_results,
        client_clusters=client_clusters,
        num_clusters=num_clusters,
        client_domains_map=client_domains_map,
        device=device,
        rank_max=rank_max,
    )

    rank_stats.update(svd_stats)
    rank_stats.update(
        {
            "score_mean": float(np.mean([v.get("score", 0.0) for v in score_states.values()])) if score_states else 0.0,
            "score_max": float(np.max([v.get("score", 0.0) for v in score_states.values()])) if score_states else 0.0,
        }
    )
    return rank_stats

def aggregate_fedlease_resdr_realloc(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
    rank_target,
    rank_floor,
    rank_max,
    rnd,
    grow_interval=2,
    grow_warmup_rounds=2,
    realloc_interval=3,
    realloc_warmup_rounds=10,
    max_grow_per_event=1,
    max_realloc_per_round=24,
    min_realloc_gain_ratio=1.2,
    demand_tau=1.0,
    demand_usage_alpha=1.0,
    demand_rank_gamma=1.0,
    force_target_rank_budget=True,
    aggregation_mode="update_svd",
):
    """Residual-aware dynamic rank with fixed-budget shrink/reallocate + SVD."""
    score_states = _aggregate_residual_score_states(client_results, client_clusters, num_clusters)
    before_ranks = _snapshot_active_ranks(global_model)
    rank_stats = _server_realloc_rank_update(
        global_model,
        score_states=score_states,
        num_clusters=num_clusters,
        rank_target=rank_target,
        rank_floor=rank_floor,
        rank_max=rank_max,
        rnd=rnd,
        grow_interval=grow_interval,
        grow_warmup_rounds=grow_warmup_rounds,
        realloc_interval=realloc_interval,
        realloc_warmup_rounds=realloc_warmup_rounds,
        max_grow_per_event=max_grow_per_event,
        max_realloc_per_round=max_realloc_per_round,
        min_realloc_gain_ratio=min_realloc_gain_ratio,
        demand_tau=demand_tau,
        demand_usage_alpha=demand_usage_alpha,
        demand_rank_gamma=demand_rank_gamma,
        force_target_rank_budget=force_target_rank_budget,
    )

    if aggregation_mode == "update_svd":
        agg_stats = _svd_project_resdr_updates(
            global_model,
            client_results=client_results,
            client_clusters=client_clusters,
            num_clusters=num_clusters,
            client_domains_map=client_domains_map,
            device=device,
            rank_max=rank_max,
        )
    else:
        _aggregate_resdr_factor_states_preserve_rank(
            global_model,
            client_results=client_results,
            client_clusters=client_clusters,
            num_clusters=num_clusters,
            device=device,
        )
        if aggregation_mode == "residual_svd":
            agg_stats = _apply_residual_svd_to_new_ranks(
                global_model,
                client_results=client_results,
                client_clusters=client_clusters,
                num_clusters=num_clusters,
                before_ranks=before_ranks,
                device=device,
                init_scale=getattr(global_model, "_residual_init_scale", 1.0),
            )
        elif aggregation_mode == "random_new":
            agg_stats = {
                "random_initialized": _apply_random_init_to_new_ranks(global_model, before_ranks)
            }
        elif aggregation_mode == "factor_avg":
            agg_stats = {}
        else:
            raise ValueError(f"Unknown aggregation_mode={aggregation_mode}")

        # Router/head aggregation is shared with update-space SVD.
        all_clients = list(client_results.keys())
        n = len(all_clients)
        avg_router = {}
        ref_router = client_results[all_clients[0]]["router_states"]
        for key in ref_router:
            avg = {}
            for pn in ref_router[key]:
                avg[pn] = sum(client_results[cid]["router_states"][key][pn].to(device) for cid in all_clients) / n
            avg_router[key] = avg
        global_model.load_router_states(avg_router)

        aggregate_domain_heads(
            global_model.domain_heads,
            {cid: r["head_states"] for cid, r in client_results.items()},
            client_domains_map,
            device,
        )

    rank_stats.update(agg_stats)
    rank_stats.update(
        {
            "score_mean": float(np.mean([v.get("score", 0.0) for v in score_states.values()])) if score_states else 0.0,
            "score_max": float(np.max([v.get("score", 0.0) for v in score_states.values()])) if score_states else 0.0,
            "aggregation_mode": aggregation_mode,
        }
    )
    return rank_stats


# -------------------------------------------------------------------------
# Shared setup and method runners.
# -------------------------------------------------------------------------


def build_context(args) -> SharedContext:
    set_all_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | BF16: {torch.cuda.is_bf16_supported()}")

    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(args.samples_per_client, args.seed)

    _sanitize_hf_endpoint_envs()

    from transformers import RobertaModel, RobertaTokenizer

    tokenizer = RobertaTokenizer.from_pretrained(args.model_name_or_path)
    print("Tokenizing...")
    client_datasets = tokenize_to_datasets(client_data_raw, tokenizer, args.max_length)
    tokenized_test = tokenize_data_flat(test_data_raw, tokenizer, args.max_length)

    client_ids = sorted(client_datasets.keys())
    client_domains_map = {cid: client_domains[cid] for cid in client_ids}
    client_test_data = {cid: tokenized_test[client_domains_map[cid]] for cid in client_ids}
    domain_heads_config = {d: t["num_labels"] for d, t in tasks.items()}

    domains = sorted(set(client_domains_map.values()))
    domain_to_cluster = {d: i for i, d in enumerate(domains)}
    client_clusters = {cid: domain_to_cluster[client_domains_map[cid]] for cid in client_ids}
    num_clusters = len(domain_to_cluster)

    print(f"Domain heads config: {domain_heads_config}")
    print(f"Client clusters (domain-based): {client_clusters}")
    print(f"Fair rank target: fixed-rank methods rank={args.rank}; dynamic methods target avg rank={args.rank}")

    base = RobertaModel.from_pretrained(args.model_name_or_path)
    return SharedContext(
        device=device,
        use_amp=use_amp,
        base=base,
        client_datasets=client_datasets,
        client_ids=client_ids,
        client_domains_map=client_domains_map,
        client_test_data=client_test_data,
        domain_heads_config=domain_heads_config,
        client_clusters=client_clusters,
        num_clusters=num_clusters,
    )


def evaluate_all_clients(global_model, ctx: SharedContext, register_by_cluster: bool = False):
    accs = {}
    for cid in ctx.client_ids:
        eval_model = copy.deepcopy(global_model)
        if register_by_cluster and hasattr(eval_model, "register_expert"):
            eval_model.register_expert(ctx.client_clusters[cid])
        accs[cid] = evaluate(
            eval_model,
            ctx.client_test_data[cid],
            ctx.device,
            ctx.client_domains_map[cid],
            ctx.use_amp,
        )
        del eval_model
        clear_cuda()
    return float(np.mean(list(accs.values()))), float(min(accs.values())), accs


def _record_round(results, avg_acc, worst_acc, accs, rank_stats=None):
    rec = {"global": float(avg_acc), "worst": float(worst_acc), "per_client": accs}
    if rank_stats is not None:
        rec["rank_stats"] = rank_stats
    results.append(rec)


def _summary(method_key, method_name, rounds, elapsed, rank_target=None):
    best = max(r["global"] for r in rounds)
    final = rounds[-1]["global"]
    worst = rounds[-1]["worst"]
    out = {
        "method": method_name,
        "best": float(best),
        "final": float(final),
        "worst_final": float(worst),
        "time": float(elapsed),
    }
    if rank_target is not None:
        out["rank_target"] = int(rank_target)
    if "rank_stats" in rounds[-1]:
        rs = rounds[-1]["rank_stats"]
        out.update(
            {
                "final_avg_active_rank": float(rs.get("avg_active_rank", 0.0)),
                "final_min_rank": int(rs.get("min_active_rank", 0)),
                "final_max_rank": int(rs.get("max_active_rank", 0)),
                "final_rank_gini": float(rs.get("rank_gini", 0.0)),
            }
        )
    return method_key, out


def run_fedavg_moe(ctx: SharedContext, args):
    print("\n" + "=" * 72)
    print(">>> [1] FedAvg + MoE LoRA")
    print("=" * 72)
    model = FedAvgMoEModel(
        copy.deepcopy(ctx.base),
        ctx.num_clusters,
        rank=args.rank,
        top_k=args.top_k,
        router_hidden=args.router_hidden,
        domain_heads_config=ctx.domain_heads_config,
    ).to(ctx.device)
    rounds = []
    t0 = time.time()
    for rnd in range(args.num_rounds):
        round_start = time.time()
        client_results = {}
        for cid in ctx.client_ids:
            local = copy.deepcopy(model)
            train_client(
                local,
                ctx.client_datasets[cid],
                args.lr,
                args.local_epochs,
                ctx.device,
                args.batch_size,
                ctx.client_domains_map[cid],
                ctx.use_amp,
            )
            client_results[cid] = {
                "expert_states": local.get_all_expert_states(),
                "router_states": local.get_router_states(),
                "head_states": local.domain_heads.get_states_by_domain(),
                "data_size": len(ctx.client_datasets[cid]),
            }
            del local
            clear_cuda()
        aggregate_fedavg_moe(model, client_results, ctx.client_domains_map, ctx.device)
        avg_acc, worst_acc, accs = evaluate_all_clients(model, ctx, register_by_cluster=False)
        _record_round(rounds, avg_acc, worst_acc, accs)
        if rnd % args.print_every == 0 or rnd == args.num_rounds - 1:
            print(f"  R{rnd:3d} | Avg={avg_acc:.4f} | Worst={worst_acc:.4f} | {time.time()-round_start:.1f}s")
        del client_results
        clear_cuda()
    elapsed = time.time() - t0
    del model
    clear_cuda()
    return {"rounds": rounds, "time": elapsed}


def run_fedlease(ctx: SharedContext, args):
    print("\n" + "=" * 72)
    print(">>> [2] FedLEASE")
    print("=" * 72)
    model = FedLEASEModel(
        copy.deepcopy(ctx.base),
        ctx.num_clusters,
        rank=args.rank,
        top_k=args.top_k,
        router_hidden=args.router_hidden,
        domain_heads_config=ctx.domain_heads_config,
    ).to(ctx.device)
    rounds = []
    t0 = time.time()
    for rnd in range(args.num_rounds):
        round_start = time.time()
        client_results = {}
        for cid in ctx.client_ids:
            local = copy.deepcopy(model)
            local.register_expert(ctx.client_clusters[cid])
            train_client(
                local,
                ctx.client_datasets[cid],
                args.lr,
                args.local_epochs,
                ctx.device,
                args.batch_size,
                ctx.client_domains_map[cid],
                ctx.use_amp,
            )
            client_results[cid] = {
                "expert_states": local.get_cluster_expert_states(ctx.client_clusters[cid]),
                "router_states": local.get_router_states(),
                "head_states": local.domain_heads.get_states_by_domain(),
                "data_size": len(ctx.client_datasets[cid]),
            }
            del local
            clear_cuda()
        aggregate_fedlease(model, client_results, ctx.client_clusters, ctx.num_clusters, ctx.client_domains_map, ctx.device)
        avg_acc, worst_acc, accs = evaluate_all_clients(model, ctx, register_by_cluster=True)
        _record_round(rounds, avg_acc, worst_acc, accs)
        if rnd % args.print_every == 0 or rnd == args.num_rounds - 1:
            print(f"  R{rnd:3d} | Avg={avg_acc:.4f} | Worst={worst_acc:.4f} | {time.time()-round_start:.1f}s")
        del client_results
        clear_cuda()
    elapsed = time.time() - t0
    del model
    clear_cuda()
    return {"rounds": rounds, "time": elapsed}


def run_fedavg_single_lora(ctx: SharedContext, args):
    print("\n" + "=" * 72)
    print(">>> [3] FedAvg + Single LoRA")
    print("=" * 72)
    model = FedAvgSingleLoRAModel(
        copy.deepcopy(ctx.base),
        rank=args.rank,
        domain_heads_config=ctx.domain_heads_config,
    ).to(ctx.device)
    rounds = []
    t0 = time.time()
    for rnd in range(args.num_rounds):
        round_start = time.time()
        client_results = {}
        for cid in ctx.client_ids:
            local = copy.deepcopy(model)
            train_client(
                local,
                ctx.client_datasets[cid],
                args.lr,
                args.local_epochs,
                ctx.device,
                args.batch_size,
                ctx.client_domains_map[cid],
                ctx.use_amp,
            )
            client_results[cid] = {
                "lora_states": local.get_lora_states(),
                "head_states": local.domain_heads.get_states_by_domain(),
                "data_size": len(ctx.client_datasets[cid]),
            }
            del local
            clear_cuda()
        aggregate_fedavg_single_lora(model, client_results, ctx.client_domains_map, ctx.device)
        avg_acc, worst_acc, accs = evaluate_all_clients(model, ctx, register_by_cluster=False)
        _record_round(rounds, avg_acc, worst_acc, accs)
        if rnd % args.print_every == 0 or rnd == args.num_rounds - 1:
            print(f"  R{rnd:3d} | Avg={avg_acc:.4f} | Worst={worst_acc:.4f} | {time.time()-round_start:.1f}s")
        del client_results
        clear_cuda()
    elapsed = time.time() - t0
    del model
    clear_cuda()
    return {"rounds": rounds, "time": elapsed}


def _run_resdr_common(ctx: SharedContext, args, method_name: str, realloc: bool = False, aggregation_mode: str = "update_svd"):
    print("\n" + "=" * 72)
    print(f">>> {method_name}")
    print("=" * 72)
    model = FedLEASEResidualModel(
        copy.deepcopy(ctx.base),
        ctx.num_clusters,
        rank_init=args.rank_init,
        rank_target=args.rank,
        rank_max=args.rank_max,
        top_k=args.top_k,
        router_hidden=args.router_hidden,
        residual_mode=args.residual_mode,
        domain_heads_config=ctx.domain_heads_config,
    ).to(ctx.device)
    model._residual_init_scale = float(args.residual_init_scale)
    rounds = []
    t0 = time.time()
    for rnd in range(args.num_rounds):
        round_start = time.time()
        client_results = {}
        for cid in ctx.client_ids:
            local = copy.deepcopy(model)
            local.register_expert(ctx.client_clusters[cid])
            train_client(
                local,
                ctx.client_datasets[cid],
                args.lr,
                args.local_epochs,
                ctx.device,
                args.batch_size,
                ctx.client_domains_map[cid],
                ctx.use_amp,
                res_beta=args.res_beta,
                res_min_count=args.res_min_count,
            )
            client_results[cid] = {
                "update_states": local.get_cluster_update_payload(ctx.client_clusters[cid]),
                "expert_states": local.get_cluster_expert_states(ctx.client_clusters[cid]),
                "score_states": local.get_residual_score_payload(
                    ctx.client_clusters[cid],
                    gamma=args.res_gamma,
                    min_count=args.res_min_count,
                ),
                "residual_svd_states": local.get_residual_svd_payload(ctx.client_clusters[cid]),
                "router_states": local.get_router_states(),
                "head_states": local.domain_heads.get_states_by_domain(),
                "data_size": len(ctx.client_datasets[cid]),
            }
            del local
            clear_cuda()

        if realloc:
            rank_stats = aggregate_fedlease_resdr_realloc(
                model,
                client_results,
                ctx.client_clusters,
                ctx.num_clusters,
                ctx.client_domains_map,
                ctx.device,
                rank_target=args.rank,
                rank_floor=args.rank_floor,
                rank_max=args.rank_max,
                rnd=rnd,
                grow_interval=args.grow_round_interval,
                grow_warmup_rounds=args.grow_warmup_rounds,
                realloc_interval=args.realloc_interval,
                realloc_warmup_rounds=args.realloc_warmup_rounds,
                max_grow_per_event=args.max_grow_per_event,
                max_realloc_per_round=args.max_realloc_per_round,
                min_realloc_gain_ratio=args.min_realloc_gain_ratio,
                demand_tau=args.demand_tau,
                demand_usage_alpha=args.demand_usage_alpha,
                demand_rank_gamma=args.demand_rank_gamma,
                force_target_rank_budget=not args.no_force_target_rank_budget,
                aggregation_mode=aggregation_mode,
            )
        else:
            rank_stats = aggregate_fedlease_resdr_svd_floor_then_grow(
                model,
                client_results,
                ctx.client_clusters,
                ctx.num_clusters,
                ctx.client_domains_map,
                ctx.device,
                rank_target=args.rank,
                rank_floor=args.rank_floor,
                rank_max=args.rank_max,
                rnd=rnd,
                num_rounds=args.num_rounds,
                grow_interval=args.grow_round_interval,
                warmup_rounds=args.grow_warmup_rounds,
                stop_rounds=args.grow_stop_rounds,
                max_grow_per_event=args.max_grow_per_event,
                demand_tau=args.demand_tau,
                demand_usage_alpha=args.demand_usage_alpha,
                demand_rank_gamma=args.demand_rank_gamma,
                force_target_rank_budget=not args.no_force_target_rank_budget,
            )

        avg_acc, worst_acc, accs = evaluate_all_clients(model, ctx, register_by_cluster=True)
        _record_round(rounds, avg_acc, worst_acc, accs, rank_stats=rank_stats)
        if rnd % args.print_every == 0 or rnd == args.num_rounds - 1:
            extra = (
                f"AvgRank={rank_stats.get('avg_active_rank', 0):.2f} | "
                f"Min/MaxR={rank_stats.get('min_active_rank', 0)}/{rank_stats.get('max_active_rank', 0)} | "
                f"Gini={rank_stats.get('rank_gini', 0):.2f} | "
                f"Phase={rank_stats.get('growth_phase', '-')} | "
            )
            if realloc:
                extra += f"Grown={rank_stats.get('grown', 0)} | Realloc={rank_stats.get('reallocated', 0)} | "
            else:
                extra += f"Grown={rank_stats.get('grown', 0)} | "
            print(f"  R{rnd:3d} | Avg={avg_acc:.4f} | Worst={worst_acc:.4f} | {extra}{time.time()-round_start:.1f}s")
        del client_results
        clear_cuda()
    elapsed = time.time() - t0
    del model
    clear_cuda()
    return {"rounds": rounds, "time": elapsed}


def run_resdr_svd(ctx: SharedContext, args):
    return _run_resdr_common(ctx, args, "[4] FedLEASE-ResDR-SVD (grow-only + SVD)", realloc=False)


def run_resdr_realloc(ctx: SharedContext, args):
    return _run_resdr_common(
        ctx,
        args,
        "[5] FedLEASE-ResDR-Realloc (residual allocation + residual-SVD init)",
        realloc=True,
        aggregation_mode="residual_svd",
    )


def run_resdr_realloc_update_svd(ctx: SharedContext, args):
    return _run_resdr_common(
        ctx,
        args,
        "[A1] FedLEASE-ResDR-Realloc-UpdateSVD",
        realloc=True,
        aggregation_mode="update_svd",
    )


def run_resdr_realloc_random(ctx: SharedContext, args):
    return _run_resdr_common(
        ctx,
        args,
        "[A2] FedLEASE-ResDR-Realloc-RandomInit",
        realloc=True,
        aggregation_mode="random_new",
    )


def run_resdr_realloc_factor_avg(ctx: SharedContext, args):
    return _run_resdr_common(
        ctx,
        args,
        "[A3] FedLEASE-ResDR-Realloc-FactorAvg",
        realloc=True,
        aggregation_mode="factor_avg",
    )


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------


def main(args):
    rank_init, rank_floor, rank_target, rank_max = _clamp_rank_hparams(
        args.rank_init,
        args.rank_floor,
        args.rank,
        args.rank_max,
    )
    args.rank_init = rank_init
    args.rank_floor = rank_floor
    args.rank = rank_target
    args.rank_max = rank_max

    if args.rank_floor > args.rank:
        raise SystemExit("--rank_floor must be <= --rank after clamping")
    if args.rank > args.rank_max:
        raise SystemExit("--rank must be <= --rank_max")
    if args.realloc_warmup_rounds < args.grow_warmup_rounds:
        print("[WARN] realloc_warmup_rounds is earlier than grow_warmup_rounds; realloc may start before ranks stabilize.")

    print(f"Config: {vars(args)}")
    ctx = build_context(args)

    results = {}
    summaries = {}

    method_plan = [
        ("fedavg_moe", "FedAvg + MoE LoRA", run_fedavg_moe),
        ("fedlease", "FedLEASE", run_fedlease),
        ("fedavg_single_lora", "FedAvg + Single LoRA", run_fedavg_single_lora),
        ("fedlease_resdr_svd", "FedLEASE-ResDR-SVD", run_resdr_svd),
        ("fedlease_resdr_realloc", "FedLEASE-ResDR-Realloc-ResidualSVD", run_resdr_realloc),
    ]

    if args.include_ablation or args.only_method in {
        "fedlease_resdr_realloc_update_svd",
        "fedlease_resdr_realloc_random",
        "fedlease_resdr_realloc_factor_avg",
    }:
        method_plan.extend(
            [
                ("fedlease_resdr_realloc_update_svd", "Ablation: Realloc-UpdateSVD", run_resdr_realloc_update_svd),
                ("fedlease_resdr_realloc_random", "Ablation: Realloc-RandomInit", run_resdr_realloc_random),
                ("fedlease_resdr_realloc_factor_avg", "Ablation: Realloc-FactorAvg", run_resdr_realloc_factor_avg),
            ]
        )

    if args.only_method != "all":
        method_plan = [m for m in method_plan if m[0] == args.only_method]
        if not method_plan:
            raise SystemExit(f"Unknown --only_method: {args.only_method}")


    for key, name, fn in method_plan:
        set_all_seeds(args.seed)
        out = fn(ctx, args)
        results[key] = out
        _, summary = _summary(key, name, out["rounds"], out["time"], rank_target=args.rank)
        summaries[key] = summary

    print("\n" + "=" * 88)
    print("FAIR 5-WAY COMPARISON SUMMARY")
    print("=" * 88)
    print(f"  {'Method':<30} {'Best':>7} {'Final':>7} {'Worst':>7} {'AvgR':>6} {'MinR':>5} {'MaxR':>5} {'Gini':>6} {'Time':>8}")
    print(f"  {'-'*30} {'-'*7} {'-'*7} {'-'*7} {'-'*6} {'-'*5} {'-'*5} {'-'*6} {'-'*8}")
    for key, name, _ in method_plan:
        s = summaries[key]
        avg_r = s.get("final_avg_active_rank", float(args.rank))
        min_r = s.get("final_min_rank", args.rank)
        max_r = s.get("final_max_rank", args.rank)
        gini = s.get("final_rank_gini", 0.0)
        print(
            f"  {name:<30} {s['best']:>7.4f} {s['final']:>7.4f} {s['worst_final']:>7.4f} "
            f"{avg_r:>6.2f} {min_r:>5} {max_r:>5} {gini:>6.2f} {s['time']:>7.0f}s"
        )

    if "fedlease_resdr_realloc" in summaries and "fedlease_resdr_svd" in summaries:
        realloc_best = summaries["fedlease_resdr_realloc"]["best"]
        svd_best = summaries["fedlease_resdr_svd"]["best"]
        print(f"\n  ResDR-Realloc vs ResDR-SVD (Best): {(realloc_best - svd_best) * 100:+.2f}%")
    if "fedlease_resdr_realloc" in summaries and "fedlease" in summaries:
        realloc_best = summaries["fedlease_resdr_realloc"]["best"]
        fedlease_best = summaries["fedlease"]["best"]
        print(f"  ResDR-Realloc vs FedLEASE  (Best): {(realloc_best - fedlease_best) * 100:+.2f}%")

    payload = {
        "config": vars(args),
        "fairness": {
            "fixed_rank_methods_rank": args.rank,
            "dynamic_methods_target_avg_rank": args.rank,
            "rank_floor": args.rank_floor,
            "rank_max": args.rank_max,
            "realloc_preserves_total_active_rank": True,
        },
        "client_clusters": ctx.client_clusters,
        "summaries": summaries,
        "results": results,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.output_dir, f"fair_compare_5_methods_resdr_realloc_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only_method",
        type=str,
        default="all",
        choices=[
            "all",
            "fedavg_moe",
            "fedlease",
            "fedavg_single_lora",
            "fedlease_resdr_svd",
            "fedlease_resdr_realloc",
            "fedlease_resdr_realloc_update_svd",
            "fedlease_resdr_realloc_random",
            "fedlease_resdr_realloc_factor_avg",
        ],
        help="Run only one method, or all methods by default",
    )
    parser.add_argument("--include_ablation", action="store_true", help="Also run Realloc aggregation/init ablations")
    parser.add_argument("--num_rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=3)
    parser.add_argument("--samples_per_client", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8, help="Fixed rank for baselines and target average active rank for dynamic methods")
    parser.add_argument("--rank_init", type=int, default=2)
    parser.add_argument("--rank_floor", type=int, default=4)
    parser.add_argument("--rank_max", type=int, default=16)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--router_hidden", type=int, default=64)
    parser.add_argument("--res_beta", type=float, default=0.9)
    parser.add_argument("--res_gamma", type=float, default=1.2)
    parser.add_argument("--res_min_count", type=float, default=32.0)
    parser.add_argument("--residual_mode", type=str, default="frob", choices=["frob", "spectral"])
    parser.add_argument("--grow_round_interval", type=int, default=2)
    parser.add_argument("--grow_warmup_rounds", type=int, default=2)
    parser.add_argument("--grow_stop_rounds", type=int, default=2)
    parser.add_argument("--max_grow_per_event", type=int, default=1)
    parser.add_argument("--realloc_interval", type=int, default=3)
    parser.add_argument("--realloc_warmup_rounds", type=int, default=10)
    parser.add_argument("--max_realloc_per_round", type=int, default=24)
    parser.add_argument("--min_realloc_gain_ratio", type=float, default=1.2)
    parser.add_argument("--demand_tau", type=float, default=1.0)
    parser.add_argument("--demand_usage_alpha", type=float, default=1.0)
    parser.add_argument("--demand_rank_gamma", type=float, default=1.0)
    parser.add_argument("--residual_init_scale", type=float, default=1.0, help="Scale applied to residual-SVD initialized new ranks")
    parser.add_argument("--no_force_target_rank_budget", action="store_true", help="Disable fallback uniform fills when demand scores are zero")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--model_name_or_path", type=str, default="roberta-large")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print_every", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--log_file", type=str, default="./log_fair_5_methods")
    args = parser.parse_args()

    if args.log_file:
        log_dir = os.path.dirname(args.log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)

        class Logger:
            def __init__(self, filename):
                self.terminal = sys.stdout
                self.log = open(filename, "w", encoding="utf-8")

            def write(self, message):
                self.terminal.write(message)
                self.log.write(message)
                self.log.flush()

            def flush(self):
                self.terminal.flush()
                self.log.flush()

            def isatty(self):
                return self.terminal.isatty()

            def __getattr__(self, attr):
                return getattr(self.terminal, attr)

        sys.stdout = Logger(args.log_file)
        sys.stderr = sys.stdout
        print(f"Logging to {args.log_file}")

    main(args)
