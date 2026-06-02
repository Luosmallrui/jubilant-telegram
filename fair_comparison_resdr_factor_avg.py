"""
==========================================================================
FAIR COMPARISON: FedLEASE vs FedLEASE-AR-SVD vs FedLEASE-ResDR-SVD vs FedLEASE-ResDR-FA
==========================================================================

Methods compared:
  1) FedLEASE (cluster-assigned fixed-rank LoRA)
  2) FedLEASE-AR-SVD (adaptive rank + update-space aggregation + truncated SVD)
  3) FedLEASE-ResDR-SVD (residual-aware dynamic rank + update-space SVD)
  4) FedLEASE-ResDR-FA (residual-aware dynamic rank + LoRA factor averaging, no SVD)

All methods share:
  - Frozen RoBERTa-base backbone
  - Per-domain classifier heads
  - Same data split, optimizer, local epochs, and evaluation protocol

Run:
  python fair_comparison.py --num_rounds 50

==========================================================================
"""

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from real_data_validate_optimized import (
    _get_amp_ctx,
    _needs_grad_scaler,
    dynamic_collate_fn,
    setup_datasets,
    tokenize_data_flat,
    tokenize_to_datasets,
)


def _sanitize_hf_endpoint_envs():
    """Normalize malformed HF endpoint env vars (e.g., Chinese punctuation)."""
    keys = [
        "HF_ENDPOINT",
        "HUGGINGFACE_HUB_ENDPOINT",
        "HF_INFERENCE_ENDPOINT",
    ]

    for key in keys:
        raw = os.environ.get(key)
        if not raw:
            continue

        cleaned = raw.strip()
        cleaned = cleaned.replace("、", "")
        cleaned = cleaned.replace("，", "")
        cleaned = cleaned.replace("；", "")
        cleaned = cleaned.replace(" ", "")
        cleaned = cleaned.replace("\t", "")
        cleaned = cleaned.replace("\r", "")
        cleaned = cleaned.replace("\n", "")
        cleaned = cleaned.replace(",/", "/")
        cleaned = cleaned.replace(";/", "/")
        cleaned = cleaned.rstrip(",;")

        parsed = urlparse(cleaned)
        if parsed.scheme and parsed.netloc:
            if cleaned != raw:
                print(f"[HF ENV] normalized {key}: {raw!r} -> {cleaned!r}")
                os.environ[key] = cleaned
            continue

        print(f"[HF ENV] ignored malformed {key}: {raw!r}")
        os.environ.pop(key, None)


class DomainHeads(nn.Module):
    """Per-domain classifier heads shared by all methods in this file."""

    def __init__(self, hidden_size, domain_heads_config):
        super().__init__()
        self.heads = nn.ModuleDict(
            {str(d): nn.Linear(hidden_size, nl) for d, nl in domain_heads_config.items()}
        )

    def forward(self, pooled, domain_id):
        return self.heads[str(domain_id)](pooled)

    def get_states_by_domain(self):
        return {
            d: {k: v.clone() for k, v in head.state_dict().items()}
            for d, head in self.heads.items()
        }


def aggregate_domain_heads(global_heads, client_head_states, client_domains, device):
    """Average each domain head only across clients in that domain."""
    domain_groups = {}
    for client_id, domain_id in client_domains.items():
        d_str = str(domain_id)
        domain_groups.setdefault(d_str, []).append(client_id)

    for d_str, members in domain_groups.items():
        states_list = [
            client_head_states[cid][d_str]
            for cid in members
            if d_str in client_head_states[cid]
        ]
        if not states_list:
            continue

        avg = {}
        for pn in states_list[0]:
            avg[pn] = sum(s[pn].to(device) for s in states_list) / len(states_list)
        global_heads.heads[d_str].load_state_dict(avg)


class FedLEASEMoELayer(nn.Module):
    """FedLEASE MoE LoRA layer with client-assigned expert training."""

    def __init__(self, original_linear, num_experts, rank=8, top_k=2, router_hidden=64):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.num_experts = num_experts
        self.rank = rank
        self.top_k = top_k
        self.scale = 8.0 / rank

        self.A_weight = nn.Parameter(torch.empty(num_experts, rank, self.in_features))
        self.B_weight = nn.Parameter(torch.empty(num_experts, self.out_features, rank))
        for m in range(num_experts):
            nn.init.kaiming_uniform_(self.A_weight.data[m])
        nn.init.zeros_(self.B_weight.data)

        self.router = nn.Sequential(
            nn.Linear(self.in_features, router_hidden),
            nn.GELU(),
            nn.Linear(router_hidden, num_experts),
        )

        self.assigned_expert = 0
        self._hooks = []

    def register_expert(self, cluster_id):
        self.assigned_expert = cluster_id
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        def make_hook(assigned):
            def hook(grad):
                mask = torch.zeros_like(grad)
                mask[assigned] = 1.0
                return grad * mask

            return hook

        self._hooks.append(self.A_weight.register_hook(make_hook(cluster_id)))
        self._hooks.append(self.B_weight.register_hook(make_hook(cluster_id)))

    def forward(self, x):
        base_out = self.original(x)

        has_seq = x.dim() == 3
        if has_seq:
            bsz, seq_len, dim = x.shape
            route_input = x.mean(dim=1)
        else:
            bsz = x.shape[0]
            seq_len = 1
            dim = x.shape[-1]
            route_input = x

        logits = self.router(route_input)
        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, min(self.top_k, self.num_experts), dim=-1)
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-8)

        if has_seq:
            x_flat = x.reshape(bsz * seq_len, dim)
        else:
            x_flat = x

        hidden = torch.einsum("mrd,nd->mnr", self.A_weight, x_flat)
        expert_outs = torch.einsum("mor,mnr->mno", self.B_weight, hidden) * self.scale

        if has_seq:
            expert_outs = expert_outs.view(self.num_experts, bsz, seq_len, self.out_features)
            expert_outs = expert_outs.permute(1, 0, 2, 3)
            idx_exp = topk_idx[:, :, None, None].expand(-1, -1, seq_len, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None, None]
        else:
            expert_outs = expert_outs.permute(1, 0, 2)
            idx_exp = topk_idx[:, :, None].expand(-1, -1, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None]

        moe_out = (selected * w).sum(dim=1)
        return base_out + moe_out

    def get_expert_states(self, expert_idx):
        return {
            "A_weight": self.A_weight.data[expert_idx].clone(),
            "B_weight": self.B_weight.data[expert_idx].clone(),
        }

    def set_expert_states(self, expert_idx, state):
        self.A_weight.data[expert_idx].copy_(state["A_weight"])
        self.B_weight.data[expert_idx].copy_(state["B_weight"])


class FedLEASEModel(nn.Module):
    """FedLEASE model with per-domain heads."""

    def __init__(
        self,
        base_model,
        num_experts,
        rank=8,
        top_k=2,
        router_hidden=64,
        domain_heads_config=None,
    ):
        super().__init__()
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

        hidden_size = base_model.config.hidden_size
        self.domain_heads = DomainHeads(hidden_size, domain_heads_config)

    def register_expert(self, cluster_id):
        for moe in self.moe_layers:
            moe.register_expert(cluster_id)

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

    def get_cluster_expert_states(self, cluster_id):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_expert_{cluster_id}"] = moe.get_expert_states(cluster_id)
        return states

    def load_expert_states_for_cluster(self, cluster_id, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            if key in states:
                moe.set_expert_states(cluster_id, states[key])

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {
                k: v.clone() for k, v in moe.router.state_dict().items()
            }
        return states

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.load_state_dict(states[key])


class FedLEASEAdaptiveMoELayer(nn.Module):
    """Adaptive-rank MoE LoRA layer with learnable gates."""

    def __init__(
        self,
        original_linear,
        num_experts,
        rank_max=16,
        top_k=2,
        router_hidden=64,
        gate_temp=1.0,
        gate_threshold=0.5,
    ):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.num_experts = num_experts
        self.rank_max = rank_max
        self.top_k = top_k
        self.scale = 8.0 / rank_max
        self.gate_temp = gate_temp
        self.gate_threshold = gate_threshold

        self.A_weight = nn.Parameter(torch.empty(num_experts, rank_max, self.in_features))
        self.B_weight = nn.Parameter(torch.empty(num_experts, self.out_features, rank_max))
        self.gate_logit = nn.Parameter(torch.zeros(num_experts, rank_max))

        for m in range(num_experts):
            nn.init.kaiming_uniform_(self.A_weight.data[m])
        nn.init.zeros_(self.B_weight.data)

        self.router = nn.Sequential(
            nn.Linear(self.in_features, router_hidden),
            nn.GELU(),
            nn.Linear(router_hidden, num_experts),
        )

        self.assigned_expert = 0
        self._hooks = []

    def _gates(self):
        temp = max(self.gate_temp, 1e-4)
        return torch.sigmoid(self.gate_logit / temp)

    def register_expert(self, cluster_id):
        self.assigned_expert = cluster_id
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        def make_hook(assigned):
            def hook(grad):
                mask = torch.zeros_like(grad)
                mask[assigned] = 1.0
                return grad * mask

            return hook

        self._hooks.append(self.A_weight.register_hook(make_hook(cluster_id)))
        self._hooks.append(self.B_weight.register_hook(make_hook(cluster_id)))
        self._hooks.append(self.gate_logit.register_hook(make_hook(cluster_id)))

    def forward(self, x):
        base_out = self.original(x)

        has_seq = x.dim() == 3
        if has_seq:
            bsz, seq_len, dim = x.shape
            route_input = x.mean(dim=1)
        else:
            bsz = x.shape[0]
            seq_len = 1
            dim = x.shape[-1]
            route_input = x

        logits = self.router(route_input)
        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, min(self.top_k, self.num_experts), dim=-1)
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-8)

        if has_seq:
            x_flat = x.reshape(bsz * seq_len, dim)
        else:
            x_flat = x

        gate = self._gates()
        hidden = torch.einsum("mrd,nd->mnr", self.A_weight, x_flat)
        hidden = hidden * gate[:, None, :]
        expert_outs = torch.einsum("mor,mnr->mno", self.B_weight, hidden) * self.scale

        if has_seq:
            expert_outs = expert_outs.view(self.num_experts, bsz, seq_len, self.out_features)
            expert_outs = expert_outs.permute(1, 0, 2, 3)
            idx_exp = topk_idx[:, :, None, None].expand(-1, -1, seq_len, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None, None]
        else:
            expert_outs = expert_outs.permute(1, 0, 2)
            idx_exp = topk_idx[:, :, None].expand(-1, -1, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None]

        moe_out = (selected * w).sum(dim=1)
        return base_out + moe_out

    def get_expert_delta(self, expert_idx):
        gate = self._gates()[expert_idx]
        a = self.A_weight.data[expert_idx]
        b = self.B_weight.data[expert_idx]
        delta = (b * gate[None, :]) @ a
        delta = delta * self.scale
        eff_rank = int((gate > self.gate_threshold).sum().item())
        return delta.clone(), eff_rank


class FedLEASEAdaptiveModel(nn.Module):
    """FedLEASE-AR-SVD model with per-domain heads."""

    def __init__(
        self,
        base_model,
        num_experts,
        rank_max=16,
        top_k=2,
        router_hidden=64,
        gate_temp=1.0,
        gate_threshold=0.5,
        domain_heads_config=None,
    ):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)
        self.num_experts = num_experts
        self.rank_max = rank_max
        self.moe_layers = nn.ModuleList()

        for layer in self.base.encoder.layer:
            q_moe = FedLEASEAdaptiveMoELayer(
                layer.attention.self.query,
                num_experts,
                rank_max=rank_max,
                top_k=top_k,
                router_hidden=router_hidden,
                gate_temp=gate_temp,
                gate_threshold=gate_threshold,
            )
            v_moe = FedLEASEAdaptiveMoELayer(
                layer.attention.self.value,
                num_experts,
                rank_max=rank_max,
                top_k=top_k,
                router_hidden=router_hidden,
                gate_temp=gate_temp,
                gate_threshold=gate_threshold,
            )
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        hidden_size = base_model.config.hidden_size
        self.domain_heads = DomainHeads(hidden_size, domain_heads_config)

    def register_expert(self, cluster_id):
        for moe in self.moe_layers:
            moe.register_expert(cluster_id)

    def forward(self, input_ids, attention_mask, domain_id=None, **kwargs):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        return self.domain_heads(pooled, domain_id)

    def get_trainable_params(self):
        params = []
        for moe in self.moe_layers:
            params.append(moe.A_weight)
            params.append(moe.B_weight)
            params.append(moe.gate_logit)
            params.extend(moe.router.parameters())
        params.extend(self.domain_heads.parameters())
        return params

    def get_gate_penalty(self):
        dev = self.domain_heads.heads[next(iter(self.domain_heads.heads))].weight.device
        loss = torch.tensor(0.0, device=dev)
        for moe in self.moe_layers:
            loss = loss + torch.sigmoid(moe.gate_logit).mean()
        return loss / max(len(self.moe_layers), 1)

    def get_cluster_update_payload(self, cluster_id):
        payload = {}
        for i, moe in enumerate(self.moe_layers):
            delta_w, eff_rank = moe.get_expert_delta(cluster_id)
            payload[f"layer_{i}_expert_{cluster_id}"] = {
                "delta_w": delta_w,
                "eff_rank": eff_rank,
            }
        return payload

    def load_cluster_from_svd(self, cluster_id, states, on_logit=6.0, off_logit=-6.0):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            if key not in states:
                continue

            st = states[key]
            rank = int(st["rank"])
            rank = max(0, min(rank, moe.rank_max))

            moe.A_weight.data[cluster_id].zero_()
            moe.B_weight.data[cluster_id].zero_()
            if rank > 0:
                moe.A_weight.data[cluster_id, :rank].copy_(st["A_weight"])
                moe.B_weight.data[cluster_id, :, :rank].copy_(st["B_weight"])

            moe.gate_logit.data[cluster_id].fill_(off_logit)
            if rank > 0:
                moe.gate_logit.data[cluster_id, :rank].fill_(on_logit)

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {
                k: v.clone() for k, v in moe.router.state_dict().items()
            }
        return states

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.load_state_dict(states[key])


# ============================================================
# FedLEASE-ResDR-SVD: residual-aware dynamic rank growth
# ============================================================


def _safe_orth(mat, eps=1e-6):
    """Return an orthonormal basis for the column space of mat."""
    if mat.numel() == 0:
        return mat.new_zeros((mat.size(0), 0))
    mat = mat.float()
    if torch.linalg.norm(mat).item() < eps:
        return mat.new_zeros((mat.size(0), 0))
    try:
        u, s, _ = torch.linalg.svd(mat, full_matrices=False)
    except RuntimeError:
        u, s, _ = torch.linalg.svd(mat.cpu(), full_matrices=False)
        u = u.to(mat.device)
        s = s.to(mat.device)
    keep = s > eps
    if keep.sum().item() == 0:
        return mat.new_zeros((mat.size(0), 0))
    return u[:, keep]


def _rank_gini(values):
    """Gini coefficient for a 1-D list/array of active ranks."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or np.allclose(arr.sum(), 0.0):
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


class FedLEASEResidualMoELayer(nn.Module):
    """
    FedLEASE MoE LoRA layer with hard active ranks and residual-aware rank scoring.

    It pre-allocates rank_max dimensions, starts from rank_init active dimensions, and
    estimates whether the frozen-weight gradient lies outside the current LoRA tangent
    space: R = (I - P_B) G (I - P_A). The server uses the resulting score for per-layer
    greedy rank growth.
    """

    def __init__(
        self,
        original_linear,
        num_experts,
        rank_init=2,
        rank_target=8,
        rank_max=16,
        top_k=2,
        router_hidden=64,
        residual_mode="frob",
    ):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.num_experts = num_experts
        self.rank_init = max(1, min(int(rank_init), int(rank_max)))
        self.rank_target = max(1, int(rank_target))
        self.rank_max = max(self.rank_init, int(rank_max))
        self.top_k = top_k
        self.scale = 8.0 / max(float(self.rank_target), 1.0)
        self.residual_mode = residual_mode

        self.A_weight = nn.Parameter(torch.empty(num_experts, self.rank_max, self.in_features))
        self.B_weight = nn.Parameter(torch.empty(num_experts, self.out_features, self.rank_max))
        for m in range(num_experts):
            nn.init.kaiming_uniform_(self.A_weight.data[m])
        nn.init.zeros_(self.B_weight.data)

        self.router = nn.Sequential(
            nn.Linear(self.in_features, router_hidden),
            nn.GELU(),
            nn.Linear(router_hidden, num_experts),
        )

        self.register_buffer(
            "active_rank",
            torch.full((num_experts,), self.rank_init, dtype=torch.long),
        )
        mask = torch.zeros(num_experts, self.rank_max)
        mask[:, : self.rank_init] = 1.0
        self.register_buffer("rank_mask", mask)

        self.register_buffer("usage_ema", torch.zeros(num_experts))
        self.register_buffer("residual_ema", torch.zeros(num_experts))
        self.register_buffer("count_ema", torch.zeros(num_experts))
        self.register_buffer("score_ema", torch.zeros(num_experts))
        self._residual_svd_payload = {}
        self._residual_svd_score = {}

        self.assigned_expert = 0
        self._hooks = []

    def set_active_rank(self, expert_idx, rank):
        rank = int(max(0, min(rank, self.rank_max)))
        self.active_rank[expert_idx] = rank
        self.rank_mask[expert_idx].zero_()
        if rank > 0:
            self.rank_mask[expert_idx, :rank] = 1.0

    def grow_expert_rank(self, expert_idx, n_new):
        old_rank = int(self.active_rank[expert_idx].item())
        new_rank = min(self.rank_max, old_rank + int(n_new))
        self.set_active_rank(expert_idx, new_rank)
        return new_rank - old_rank

    def register_expert(self, cluster_id):
        self.assigned_expert = int(cluster_id)
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        def hook_A(grad):
            mask = torch.zeros_like(grad)
            rmask = self.rank_mask[self.assigned_expert].to(grad.device, grad.dtype).view(-1, 1)
            mask[self.assigned_expert] = rmask
            return grad * mask

        def hook_B(grad):
            mask = torch.zeros_like(grad)
            rmask = self.rank_mask[self.assigned_expert].to(grad.device, grad.dtype).view(1, -1)
            mask[self.assigned_expert] = rmask
            return grad * mask

        self._hooks.append(self.A_weight.register_hook(hook_A))
        self._hooks.append(self.B_weight.register_hook(hook_B))

    def clear_residual_cache(self):
        for name in [
            "_cache_x_flat",
            "_cache_grad_out",
            "_cache_topk_idx",
            "_cache_topk_w",
            "_cache_has_seq",
            "_cache_seq_len",
            "_cache_bsz",
        ]:
            if hasattr(self, name):
                delattr(self, name)

    def forward(self, x):
        base_out = self.original(x)

        has_seq = x.dim() == 3
        if has_seq:
            bsz, seq_len, dim = x.shape
            route_input = x.mean(dim=1)
        else:
            bsz = x.shape[0]
            seq_len = 1
            dim = x.shape[-1]
            route_input = x

        logits = self.router(route_input)
        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, min(self.top_k, self.num_experts), dim=-1)
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-8)

        if has_seq:
            x_flat = x.reshape(bsz * seq_len, dim)
        else:
            x_flat = x

        # Compute only the currently active rank range instead of all rank_max dimensions.
        # This preserves the per-expert rank_mask semantics while avoiding wasted FLOPs
        # when rank_init/rank_floor are smaller than rank_max.
        r_eff = int(self.active_rank.max().item()) if self.active_rank.numel() > 0 else self.rank_max
        r_eff = max(1, min(r_eff, self.rank_max))
        A_eff = self.A_weight[:, :r_eff, :]
        B_eff = self.B_weight[:, :, :r_eff]
        rank_mask = self.rank_mask[:, :r_eff].to(dtype=x_flat.dtype, device=x_flat.device)
        hidden = torch.einsum("mrd,nd->mnr", A_eff, x_flat)
        hidden = hidden * rank_mask[:, None, :]
        expert_outs = torch.einsum("mor,mnr->mno", B_eff, hidden) * self.scale

        if has_seq:
            expert_outs = expert_outs.view(self.num_experts, bsz, seq_len, self.out_features)
            expert_outs = expert_outs.permute(1, 0, 2, 3)
            idx_exp = topk_idx[:, :, None, None].expand(-1, -1, seq_len, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None, None]
        else:
            expert_outs = expert_outs.permute(1, 0, 2)
            idx_exp = topk_idx[:, :, None].expand(-1, -1, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None]

        moe_out = (selected * w).sum(dim=1)
        out = base_out + moe_out

        if self.training and out.requires_grad:
            self._cache_x_flat = x_flat.detach()
            self._cache_topk_idx = topk_idx.detach()
            self._cache_topk_w = topk_w.detach()
            self._cache_has_seq = bool(has_seq)
            self._cache_seq_len = int(seq_len)
            self._cache_bsz = int(bsz)

            def save_grad(grad):
                self._cache_grad_out = grad.detach()

            out.register_hook(save_grad)

        return out

    def _estimate_residual_score(self, G, A, B, eps=1e-8):
        U_A = _safe_orth(A.t())
        U_B = _safe_orth(B)

        R = G.float()
        if U_B.numel() > 0:
            R = R - U_B @ (U_B.t() @ R)
        if U_A.numel() > 0:
            R = R - (R @ U_A) @ U_A.t()

        gnorm = torch.linalg.norm(G.float(), ord="fro")
        if self.residual_mode == "spectral":
            # One-step spectral proxy. Full SVD is expensive but acceptable for debug-sized runs.
            try:
                sval = torch.linalg.svdvals(R)[0]
            except RuntimeError:
                sval = torch.linalg.svdvals(R.cpu())[0].to(R.device)
            residual = sval
        else:
            residual = torch.linalg.norm(R, ord="fro")

        residual_ratio = residual / (gnorm + eps)
        # Use both absolute gradient scale and outside-subspace ratio.
        return (residual_ratio * torch.log1p(gnorm)).detach()

    def update_residual_stats(self, beta=0.9, min_count=32.0, grad_scale=1.0, eps=1e-8):
        m = int(self.assigned_expert)
        if not (
            hasattr(self, "_cache_x_flat")
            and hasattr(self, "_cache_grad_out")
            and hasattr(self, "_cache_topk_idx")
            and hasattr(self, "_cache_topk_w")
        ):
            self.clear_residual_cache()
            return

        try:
            x = self._cache_x_flat.float()
            grad_out = self._cache_grad_out
            if grad_scale and grad_scale != 1.0:
                grad_out = grad_out / float(grad_scale)

            if grad_out.dim() == 3:
                grad_out = grad_out.reshape(-1, grad_out.size(-1))
            else:
                grad_out = grad_out.reshape(-1, grad_out.size(-1))
            grad_out = grad_out.float()

            topk_idx = self._cache_topk_idx
            topk_w = self._cache_topk_w
            selected = (topk_idx == m).float()
            w = (topk_w.float() * selected).sum(dim=1)  # [B]

            if self._cache_has_seq:
                w_flat = w[:, None].expand(-1, self._cache_seq_len).reshape(-1, 1)
            else:
                w_flat = w.reshape(-1, 1)

            active_tokens = float((w_flat > 0).sum().item())
            usage = float(w.mean().item())
            if active_tokens < min_count or usage <= 0:
                # Still update usage slowly, because routing frequency is useful even if residual is skipped.
                self.usage_ema[m] = beta * self.usage_ema[m] + (1.0 - beta) * usage
                return

            if grad_scale and float(grad_scale) != 1.0:
                grad_out = grad_out / float(grad_scale)

            d_eff = grad_out * w_flat.to(grad_out.device, grad_out.dtype)
            G = (d_eff.t() @ x.to(d_eff.device)) / max(1.0, float(x.size(0)))

            r = int(self.active_rank[m].item())
            A = self.A_weight[m, :r].detach().float()
            B = self.B_weight[m, :, :r].detach().float()
            U_A = _safe_orth(A.t())
            U_B = _safe_orth(B)
            R = G.float()
            if U_B.numel() > 0:
                R = R - U_B @ (U_B.t() @ R)
            if U_A.numel() > 0:
                R = R - (R @ U_A) @ U_A.t()

            gnorm = torch.linalg.norm(G.float(), ord="fro")
            if self.residual_mode == "spectral":
                try:
                    sval = torch.linalg.svdvals(R)[0]
                except RuntimeError:
                    sval = torch.linalg.svdvals(R.cpu())[0].to(R.device)
                residual = sval
            else:
                residual = torch.linalg.norm(R, ord="fro")
            residual_score = ((residual / (gnorm + eps)) * torch.log1p(gnorm)).detach()
            residual_val = float(residual_score.item())

            best_dir_score = self._residual_svd_score.get(m, float("-inf"))
            if residual_val > best_dir_score and torch.isfinite(R).all() and torch.linalg.norm(R).item() > eps:
                try:
                    u, s, vh = torch.linalg.svd(R.float(), full_matrices=False)
                except RuntimeError:
                    u, s, vh = torch.linalg.svd(R.float().cpu(), full_matrices=False)
                    u = u.to(R.device)
                    s = s.to(R.device)
                    vh = vh.to(R.device)
                s0 = torch.sqrt(torch.clamp(s[:1], min=1e-12))
                self._residual_svd_payload[m] = {
                    "A_weight": (s0.unsqueeze(1) * vh[:1, :]).detach().cpu(),
                    "B_weight": (-u[:, :1] * s0.unsqueeze(0)).detach().cpu(),
                    "sigma": s[:1].detach().cpu(),
                }
                self._residual_svd_score[m] = residual_val

            confidence = active_tokens / (active_tokens + float(min_count))
            score_val = usage * residual_val * confidence / ((r + 1.0) ** 1.0)

            dev = self.usage_ema.device
            self.usage_ema[m] = beta * self.usage_ema[m] + (1.0 - beta) * torch.tensor(usage, device=dev)
            self.residual_ema[m] = beta * self.residual_ema[m] + (1.0 - beta) * torch.tensor(residual_val, device=dev)
            self.count_ema[m] = beta * self.count_ema[m] + (1.0 - beta) * torch.tensor(active_tokens, device=dev)
            self.score_ema[m] = beta * self.score_ema[m] + (1.0 - beta) * torch.tensor(score_val, device=dev)
        finally:
            self.clear_residual_cache()

    def get_expert_delta(self, expert_idx):
        r = int(self.active_rank[expert_idx].item())
        r = max(0, min(r, self.rank_max))
        if r == 0:
            delta = torch.zeros(self.out_features, self.in_features, device=self.A_weight.device)
            return delta, 0
        a = self.A_weight.data[expert_idx, :r]
        b = self.B_weight.data[expert_idx, :, :r]
        delta = (b @ a) * self.scale
        return delta.clone(), r

    def get_expert_states(self, expert_idx):
        """Return full LoRA factor state for ResDR factor-averaging aggregation."""
        return {
            "A_weight": self.A_weight.data[expert_idx].clone(),
            "B_weight": self.B_weight.data[expert_idx].clone(),
            "active_rank": self.active_rank[expert_idx].clone(),
            "rank_mask": self.rank_mask[expert_idx].clone(),
        }

    def set_expert_states(self, expert_idx, state):
        """Load full LoRA factor state and keep the server-controlled active rank."""
        self.A_weight.data[expert_idx].copy_(state["A_weight"])
        self.B_weight.data[expert_idx].copy_(state["B_weight"])

        if "active_rank" in state:
            rank = state["active_rank"]
            if torch.is_tensor(rank):
                rank = int(rank.item())
            self.set_active_rank(expert_idx, rank)
        elif "rank_mask" in state:
            rank = int(torch.as_tensor(state["rank_mask"]).sum().item())
            self.set_active_rank(expert_idx, rank)

    def load_expert_from_svd(self, expert_idx, state):
        rank = int(state["rank"])
        rank = max(0, min(rank, self.rank_max))
        self.A_weight.data[expert_idx].zero_()
        self.B_weight.data[expert_idx].zero_()
        if rank > 0:
            self.A_weight.data[expert_idx, :rank].copy_(state["A_weight"])
            self.B_weight.data[expert_idx, :, :rank].copy_(state["B_weight"])
        self.set_active_rank(expert_idx, rank)

    def get_score_state(self, expert_idx, gamma=1.2, min_count=32.0):
        r = int(self.active_rank[expert_idx].item())
        usage = float(self.usage_ema[expert_idx].item())
        residual = float(self.residual_ema[expert_idx].item())
        count = float(self.count_ema[expert_idx].item())
        confidence = count / (count + float(min_count)) if count > 0 else 0.0
        score = usage * residual * confidence / ((r + 1.0) ** float(gamma))
        return {
            "usage": usage,
            "residual": residual,
            "confidence": confidence,
            "score": score,
            "active_rank": r,
            "count": count,
        }

    def get_residual_svd_state(self, expert_idx):
        state = self._residual_svd_payload.get(int(expert_idx))
        if not state:
            return None
        return {
            "A_weight": state["A_weight"].clone(),
            "B_weight": state["B_weight"].clone(),
            "sigma": state["sigma"].clone(),
        }

    def reset_residual_svd_payload(self):
        self._residual_svd_payload.clear()
        self._residual_svd_score.clear()


class FedLEASEResidualModel(nn.Module):
    """FedLEASE-ResDR-SVD model with residual-aware dynamic rank growth."""

    def __init__(
        self,
        base_model,
        num_experts,
        rank_init=2,
        rank_target=8,
        rank_max=16,
        top_k=2,
        router_hidden=64,
        residual_mode="frob",
        domain_heads_config=None,
    ):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)
        self.num_experts = num_experts
        self.rank_init = rank_init
        self.rank_target = rank_target
        self.rank_max = rank_max
        self.moe_layers = nn.ModuleList()

        for layer in self.base.encoder.layer:
            q_moe = FedLEASEResidualMoELayer(
                layer.attention.self.query,
                num_experts,
                rank_init=rank_init,
                rank_target=rank_target,
                rank_max=rank_max,
                top_k=top_k,
                router_hidden=router_hidden,
                residual_mode=residual_mode,
            )
            v_moe = FedLEASEResidualMoELayer(
                layer.attention.self.value,
                num_experts,
                rank_init=rank_init,
                rank_target=rank_target,
                rank_max=rank_max,
                top_k=top_k,
                router_hidden=router_hidden,
                residual_mode=residual_mode,
            )
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        hidden_size = base_model.config.hidden_size
        self.domain_heads = DomainHeads(hidden_size, domain_heads_config)

    def register_expert(self, cluster_id):
        for moe in self.moe_layers:
            moe.register_expert(cluster_id)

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

    def update_residual_stats(self, beta=0.9, min_count=32.0, grad_scale=1.0):
        for moe in self.moe_layers:
            moe.update_residual_stats(beta=beta, min_count=min_count, grad_scale=grad_scale)

    def get_cluster_update_payload(self, cluster_id):
        payload = {}
        for i, moe in enumerate(self.moe_layers):
            delta_w, eff_rank = moe.get_expert_delta(cluster_id)
            payload[f"layer_{i}_expert_{cluster_id}"] = {
                "delta_w": delta_w,
                "eff_rank": eff_rank,
            }
        return payload

    def get_cluster_expert_states(self, cluster_id):
        """Return full ResDR LoRA factors for no-SVD factor averaging."""
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_expert_{cluster_id}"] = moe.get_expert_states(cluster_id)
        return states

    def load_expert_states_for_cluster(self, cluster_id, states):
        """Load full ResDR LoRA factors for one cluster/expert."""
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            if key in states:
                moe.set_expert_states(cluster_id, states[key])

    def get_residual_score_payload(self, cluster_id, gamma=1.2, min_count=32.0):
        payload = {}
        for i, moe in enumerate(self.moe_layers):
            payload[f"layer_{i}_expert_{cluster_id}"] = moe.get_score_state(
                cluster_id, gamma=gamma, min_count=min_count
            )
        return payload

    def get_residual_svd_payload(self, cluster_id):
        payload = {}
        for i, moe in enumerate(self.moe_layers):
            state = moe.get_residual_svd_state(cluster_id)
            if state is not None:
                payload[f"layer_{i}_expert_{cluster_id}"] = state
        return payload

    def reset_residual_svd_payload(self):
        for moe in self.moe_layers:
            moe.reset_residual_svd_payload()

    def load_cluster_from_svd(self, cluster_id, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            if key in states:
                moe.load_expert_from_svd(cluster_id, states[key])

    def get_active_rank_stats(self):
        ranks = []
        for moe in self.moe_layers:
            ranks.extend([int(x) for x in moe.active_rank.detach().cpu().tolist()])
        return {
            "avg_active_rank": float(np.mean(ranks)) if ranks else 0.0,
            "min_active_rank": int(min(ranks)) if ranks else 0,
            "max_active_rank": int(max(ranks)) if ranks else 0,
            "rank_gini": _rank_gini(ranks),
        }

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {
                k: v.clone() for k, v in moe.router.state_dict().items()
            }
        return states

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.load_state_dict(states[key])


def train_client(
    model,
    dataset,
    lr,
    epochs,
    device,
    batch_size,
    domain_id,
    use_amp=True,
    lambda_gate=0.0,
    res_beta=0.9,
    res_min_count=32.0,
):
    """Local training for FedLEASE-style methods."""
    model.train()
    model.to(device)
    if hasattr(model, "reset_residual_svd_payload"):
        model.reset_residual_svd_payload()

    use_scaler = _needs_grad_scaler(use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=dynamic_collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    for _ in range(epochs):
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _get_amp_ctx(device, use_amp):
                logits = model(input_ids, attn_mask, domain_id=domain_id)
                loss = criterion(logits, labels)
                if lambda_gate > 0 and hasattr(model, "get_gate_penalty"):
                    loss = loss + lambda_gate * model.get_gate_penalty()

            if scaler:
                grad_scale = float(scaler.get_scale())
                scaler.scale(loss).backward()
                if hasattr(model, "update_residual_stats"):
                    model.update_residual_stats(
                        beta=res_beta,
                        min_count=res_min_count,
                        grad_scale=grad_scale,
                    )
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if hasattr(model, "update_residual_stats"):
                    model.update_residual_stats(
                        beta=res_beta,
                        min_count=res_min_count,
                        grad_scale=1.0,
                    )
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()


def evaluate(model, data, device, domain_id, use_amp=True):
    model.eval()
    model.to(device)

    input_ids = data["input_ids"].to(device)
    attn_mask = data["attention_mask"].to(device)
    labels = data["labels"].to(device)

    with torch.no_grad():
        with _get_amp_ctx(device, use_amp):
            logits = model(input_ids, attn_mask, domain_id=domain_id)
        pred = logits.argmax(-1)
        acc = (pred == labels).float().mean().item()
    return acc


def aggregate_fedlease(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
):
    """FedLEASE baseline aggregation: average factor states within each cluster."""
    for cluster_id in range(num_clusters):
        members = [cid for cid, c in client_clusters.items() if c == cluster_id]
        if not members:
            continue

        states_list = [client_results[cid]["expert_states"] for cid in members]
        avg_states = {}
        for key in states_list[0]:
            avg = {}
            for pn in states_list[0][key]:
                avg[pn] = sum(s[key][pn].to(device) for s in states_list) / len(states_list)
            avg_states[key] = avg
        global_model.load_expert_states_for_cluster(cluster_id, avg_states)

    # Keep router aggregation identical for both compared methods.
    all_clients = list(client_results.keys())
    n = len(all_clients)
    avg_router = {}
    ref_router = client_results[all_clients[0]]["router_states"]
    for key in ref_router:
        avg = {}
        for pn in ref_router[key]:
            avg[pn] = (
                sum(client_results[cid]["router_states"][key][pn].to(device) for cid in all_clients)
                / n
            )
        avg_router[key] = avg
    global_model.load_router_states(avg_router)

    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )


def aggregate_fedlease_ar_svd(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
    rank_max,
    min_consensus_rank=1,
    on_logit=6.0,
    off_logit=-6.0,
):
    """Update-space aggregation + truncated SVD projection back to LoRA."""
    consensus_ranks = []
    eff_ranks = []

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
            delta_avg = None
            weighted_eff_rank = 0.0

            for cid in members:
                payload = client_results[cid]["update_states"][key]
                w = weights[cid]
                delta = payload["delta_w"].to(device)
                delta_avg = delta * w if delta_avg is None else delta_avg + delta * w
                weighted_eff_rank += w * float(payload["eff_rank"])

            if delta_avg is None:
                continue

            max_possible = min(rank_max, delta_avg.size(0), delta_avg.size(1))
            r_cons = int(round(weighted_eff_rank))
            r_cons = max(min_consensus_rank, min(r_cons, max_possible))

            mat = delta_avg.float()
            try:
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            except RuntimeError:
                u, s, vh = torch.linalg.svd(mat.cpu(), full_matrices=False)
                u = u.to(device)
                s = s.to(device)
                vh = vh.to(device)

            s_root = torch.sqrt(torch.clamp(s[:r_cons], min=1e-12))
            b_new = u[:, :r_cons] * s_root.unsqueeze(0)
            a_new = s_root.unsqueeze(1) * vh[:r_cons, :]

            svd_states[key] = {
                "A_weight": a_new,
                "B_weight": b_new,
                "rank": r_cons,
            }
            consensus_ranks.append(r_cons)
            eff_ranks.append(weighted_eff_rank)

        global_model.load_cluster_from_svd(
            cluster_id,
            svd_states,
            on_logit=on_logit,
            off_logit=off_logit,
        )

    all_clients = list(client_results.keys())
    n = len(all_clients)
    avg_router = {}
    ref_router = client_results[all_clients[0]]["router_states"]
    for key in ref_router:
        avg = {}
        for pn in ref_router[key]:
            avg[pn] = (
                sum(client_results[cid]["router_states"][key][pn].to(device) for cid in all_clients)
                / n
            )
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
        "avg_client_eff_rank": float(np.mean(eff_ranks)) if eff_ranks else 0.0,
    }



def _aggregate_residual_score_states(
    client_results,
    client_clusters,
    num_clusters,
):
    """Data-size weighted average of residual score payloads within each cluster."""
    score_states = {}
    for cluster_id in range(num_clusters):
        members = [cid for cid, c in client_clusters.items() if c == cluster_id]
        if not members:
            continue
        total_data = sum(client_results[cid].get("data_size", 1) for cid in members)
        if total_data <= 0:
            continue
        weights = {cid: client_results[cid].get("data_size", 1) / total_data for cid in members}
        ref_scores = client_results[members[0]].get("score_states", {})
        for key in ref_scores:
            merged = {
                "usage": 0.0,
                "residual": 0.0,
                "confidence": 0.0,
                "score": 0.0,
                "active_rank": 0.0,
                "count": 0.0,
            }
            for cid in members:
                st = client_results[cid].get("score_states", {}).get(key, {})
                w = weights[cid]
                for name in merged:
                    merged[name] += w * float(st.get(name, 0.0))
            score_states[key] = merged
    return score_states


def _server_grow_residual_ranks(
    global_model,
    score_states,
    num_clusters,
    rank_target,
    rank_max,
    rnd,
    num_rounds,
    grow_interval=2,
    warmup_rounds=2,
    stop_rounds=2,
    max_grow_per_event=1,
):
    """Per-layer greedy rank growth using residual-aware scores."""
    stats_before = global_model.get_active_rank_stats()
    if rnd < warmup_rounds:
        return {**stats_before, "grown": 0, "growth_event": False}
    if stop_rounds > 0 and rnd >= num_rounds - stop_rounds:
        return {**stats_before, "grown": 0, "growth_event": False}
    if grow_interval <= 0 or (rnd - warmup_rounds) % grow_interval != 0:
        return {**stats_before, "grown": 0, "growth_event": False}

    grown = 0
    layer_grown = []
    for layer_idx, moe in enumerate(global_model.moe_layers):
        target_total = int(num_clusters * rank_target)
        current_total = int(moe.active_rank.sum().item())
        budget_left = max(0, target_total - current_total)
        if budget_left <= 0:
            layer_grown.append(0)
            continue

        # A conservative per-layer quota: at most one pass over experts per event.
        Q = min(num_clusters * max_grow_per_event, budget_left)
        candidates = []
        for expert_idx in range(num_clusters):
            r = int(moe.active_rank[expert_idx].item())
            if r >= rank_max:
                continue
            key = f"layer_{layer_idx}_expert_{expert_idx}"
            st = score_states.get(key, {})
            score = float(st.get("score", 0.0))
            candidates.append((score, expert_idx, st))

        candidates.sort(reverse=True, key=lambda x: x[0])
        layer_count = 0
        for score, expert_idx, _ in candidates:
            if Q <= 0:
                break
            if score <= 0:
                continue
            r = int(moe.active_rank[expert_idx].item())
            n_new = min(int(max_grow_per_event), int(rank_max - r), int(Q))
            if n_new <= 0:
                continue
            added = moe.grow_expert_rank(expert_idx, n_new)
            Q -= added
            grown += added
            layer_count += added
        layer_grown.append(layer_count)

    stats_after = global_model.get_active_rank_stats()
    return {
        **stats_after,
        "grown": int(grown),
        "growth_event": True,
        "layer_grown_mean": float(np.mean(layer_grown)) if layer_grown else 0.0,
    }


def _aggregate_router_states(global_model, client_results, device):
    """Average router parameters across all participating clients."""
    all_clients = list(client_results.keys())
    if not all_clients:
        return
    n = len(all_clients)
    avg_router = {}
    ref_router = client_results[all_clients[0]]["router_states"]
    for key in ref_router:
        avg = {}
        for pn in ref_router[key]:
            avg[pn] = (
                sum(client_results[cid]["router_states"][key][pn].to(device) for cid in all_clients)
                / n
            )
        avg_router[key] = avg
    global_model.load_router_states(avg_router)


def aggregate_fedlease_resdr_factor_avg(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
    rank_target,
    rank_max,
    rnd,
    num_rounds,
    grow_interval=2,
    warmup_rounds=2,
    stop_rounds=2,
    gamma=1.2,
    max_grow_per_event=1,
):
    """Residual-aware dynamic rank growth + LoRA factor averaging (no update-space SVD)."""
    del gamma  # Scores are computed client-side using this value; retained for logging/API symmetry.

    score_states = _aggregate_residual_score_states(client_results, client_clusters, num_clusters)
    rank_stats = _server_grow_residual_ranks(
        global_model,
        score_states,
        num_clusters,
        rank_target=rank_target,
        rank_max=rank_max,
        rnd=rnd,
        num_rounds=num_rounds,
        grow_interval=grow_interval,
        warmup_rounds=warmup_rounds,
        stop_rounds=stop_rounds,
        max_grow_per_event=max_grow_per_event,
    )

    active_ranks = []
    for cluster_id in range(num_clusters):
        members = [cid for cid, c in client_clusters.items() if c == cluster_id]
        if not members:
            continue
        total_data = sum(client_results[cid]["data_size"] for cid in members)
        if total_data <= 0:
            continue
        weights = {cid: client_results[cid]["data_size"] / total_data for cid in members}
        ref_states = client_results[members[0]]["expert_states"]

        avg_states = {}
        for key in ref_states:
            try:
                layer_idx = int(key.split("layer_")[1].split("_expert_")[0])
            except Exception:
                continue

            avg = {}
            for pn in ["A_weight", "B_weight"]:
                avg[pn] = sum(
                    weights[cid] * client_results[cid]["expert_states"][key][pn].to(device)
                    for cid in members
                )

            # The rank is a server-side structure decision, not a value to average.
            current_rank = int(global_model.moe_layers[layer_idx].active_rank[cluster_id].item())
            current_rank = max(0, min(int(rank_max), current_rank))
            rank_mask = torch.zeros(rank_max, device=device)
            if current_rank > 0:
                rank_mask[:current_rank] = 1.0
            avg["active_rank"] = torch.tensor(current_rank, device=device, dtype=torch.long)
            avg["rank_mask"] = rank_mask
            avg_states[key] = avg
            active_ranks.append(current_rank)

        global_model.load_expert_states_for_cluster(cluster_id, avg_states)

    _aggregate_router_states(global_model, client_results, device)

    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )

    rank_stats.update(
        {
            "avg_factor_rank": float(np.mean(active_ranks)) if active_ranks else 0.0,
            "score_mean": float(np.mean([v.get("score", 0.0) for v in score_states.values()]))
            if score_states
            else 0.0,
            "score_max": float(np.max([v.get("score", 0.0) for v in score_states.values()]))
            if score_states
            else 0.0,
        }
    )
    return rank_stats


def aggregate_fedlease_resdr_svd(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
    rank_target,
    rank_max,
    rnd,
    num_rounds,
    grow_interval=2,
    warmup_rounds=2,
    stop_rounds=2,
    gamma=1.2,
    max_grow_per_event=1,
):
    """Residual-aware dynamic rank growth + update-space SVD aggregation."""
    del gamma  # Scores are computed client-side using this value; retained for logging/API symmetry.

    score_states = _aggregate_residual_score_states(client_results, client_clusters, num_clusters)
    rank_stats = _server_grow_residual_ranks(
        global_model,
        score_states,
        num_clusters,
        rank_target=rank_target,
        rank_max=rank_max,
        rnd=rnd,
        num_rounds=num_rounds,
        grow_interval=grow_interval,
        warmup_rounds=warmup_rounds,
        stop_rounds=stop_rounds,
        max_grow_per_event=max_grow_per_event,
    )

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

    all_clients = list(client_results.keys())
    n = len(all_clients)
    avg_router = {}
    ref_router = client_results[all_clients[0]]["router_states"]
    for key in ref_router:
        avg = {}
        for pn in ref_router[key]:
            avg[pn] = (
                sum(client_results[cid]["router_states"][key][pn].to(device) for cid in all_clients)
                / n
            )
        avg_router[key] = avg
    global_model.load_router_states(avg_router)

    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )

    rank_stats.update(
        {
            "avg_consensus_rank": float(np.mean(consensus_ranks)) if consensus_ranks else 0.0,
            "score_mean": float(np.mean([v.get("score", 0.0) for v in score_states.values()]))
            if score_states
            else 0.0,
            "score_max": float(np.max([v.get("score", 0.0) for v in score_states.values()]))
            if score_states
            else 0.0,
        }
    )
    return rank_stats



# ============================================================
# Hybrid ResDR: rank floor + residual-aware post-floor growth
# ============================================================

def _hybrid_score_from_state(
    st,
    active_rank,
    rank_floor,
    usage_alpha=0.5,
    gamma=0.5,
    residual_tau=1.0,
    eps=1e-12,
):
    """Estimate marginal value of adding one rank after the rank-floor phase.

    First-principles interpretation:
      residual   -> local unmet capacity demand;
      confidence -> reliability of that residual statistic;
      usage      -> soft impact/coverage term, deliberately sub-linear;
      rank term  -> weak post-floor diminishing-return penalty.
    """
    usage = max(float(st.get("usage", 0.0)), 0.0)
    residual = max(float(st.get("residual", 0.0)), 0.0)
    confidence = max(float(st.get("confidence", 0.0)), 0.0)

    residual_term = np.log1p(residual / max(float(residual_tau), eps))
    usage_term = (usage + eps) ** float(usage_alpha)
    # Only penalize growth beyond the guaranteed floor. This differs from the
    # old full score, which penalized even the basic-capacity stage.
    post_floor_rank = max(0.0, float(active_rank) - float(rank_floor))
    penalty = (post_floor_rank + 1.0) ** float(gamma)
    return float(confidence * residual_term * usage_term / max(penalty, eps))


def _server_grow_hybrid_residual_ranks(
    global_model,
    score_states,
    num_clusters,
    rank_target,
    rank_max,
    rank_floor,
    rnd,
    num_rounds,
    grow_interval=2,
    warmup_rounds=2,
    stop_rounds=2,
    max_grow_per_event=1,
    usage_alpha=0.5,
    gamma=0.5,
    residual_tau=1.0,
):
    """Two-stage growth.

    Stage 1: floor gate. Grow the lowest-rank experts first until every layer/expert
    reaches rank_floor. This encodes the observation that uniform_growth gave the
    strongest worst-client result in the ablation.

    Stage 2: residual-aware growth. Allocate the remaining budget using
    confidence * log1p(residual/tau) * usage^alpha / post-floor-rank^gamma.
    """
    stats_before = global_model.get_active_rank_stats()
    if rnd < warmup_rounds:
        return {**stats_before, "grown": 0, "growth_event": False, "growth_strategy": "hybrid_floor_residual"}
    if stop_rounds > 0 and rnd >= num_rounds - stop_rounds:
        return {**stats_before, "grown": 0, "growth_event": False, "growth_strategy": "hybrid_floor_residual"}
    if grow_interval <= 0 or (rnd - warmup_rounds) % grow_interval != 0:
        return {**stats_before, "grown": 0, "growth_event": False, "growth_strategy": "hybrid_floor_residual"}

    rank_floor = int(max(0, min(rank_floor, rank_target, rank_max)))
    grown = 0
    layer_grown = []
    floor_grown = 0
    score_grown = 0

    for layer_idx, moe in enumerate(global_model.moe_layers):
        target_total = int(num_clusters * rank_target)
        current_total = int(moe.active_rank.sum().item())
        budget_left = max(0, target_total - current_total)
        if budget_left <= 0:
            layer_grown.append(0)
            continue

        Q = min(num_clusters * int(max_grow_per_event), budget_left)
        layer_count = 0

        # Stage 1: floor-priority uniform growth. Lower ranks first.
        floor_candidates = []
        for expert_idx in range(num_clusters):
            r = int(moe.active_rank[expert_idx].item())
            if r < rank_floor and r < rank_max:
                floor_candidates.append((r, expert_idx))
        floor_candidates.sort(key=lambda x: (x[0], x[1]))

        for _, expert_idx in floor_candidates:
            if Q <= 0:
                break
            r = int(moe.active_rank[expert_idx].item())
            n_new = min(int(max_grow_per_event), int(rank_floor - r), int(rank_max - r), int(Q))
            if n_new <= 0:
                continue
            added = moe.grow_expert_rank(expert_idx, n_new)
            Q -= added
            grown += added
            floor_grown += added
            layer_count += added

        # Stage 2: residual-aware post-floor growth with weak rank penalty.
        if Q > 0:
            candidates = []
            for expert_idx in range(num_clusters):
                r = int(moe.active_rank[expert_idx].item())
                if r >= rank_max:
                    continue
                key = f"layer_{layer_idx}_expert_{expert_idx}"
                st = score_states.get(key, {})
                score = _hybrid_score_from_state(
                    st,
                    active_rank=r,
                    rank_floor=rank_floor,
                    usage_alpha=usage_alpha,
                    gamma=gamma,
                    residual_tau=residual_tau,
                )
                candidates.append((score, expert_idx, st))
            candidates.sort(reverse=True, key=lambda x: x[0])

            for score, expert_idx, _ in candidates:
                if Q <= 0:
                    break
                if score <= 0:
                    continue
                r = int(moe.active_rank[expert_idx].item())
                n_new = min(int(max_grow_per_event), int(rank_max - r), int(Q))
                if n_new <= 0:
                    continue
                added = moe.grow_expert_rank(expert_idx, n_new)
                Q -= added
                grown += added
                score_grown += added
                layer_count += added

        layer_grown.append(layer_count)

    stats_after = global_model.get_active_rank_stats()
    return {
        **stats_after,
        "grown": int(grown),
        "floor_grown": int(floor_grown),
        "score_grown": int(score_grown),
        "growth_event": True,
        "growth_strategy": "hybrid_floor_residual",
        "rank_floor": int(rank_floor),
        "layer_grown_mean": float(np.mean(layer_grown)) if layer_grown else 0.0,
    }


def aggregate_fedlease_resdr_hybrid_svd(
    global_model,
    client_results,
    client_clusters,
    num_clusters,
    client_domains_map,
    device,
    rank_target,
    rank_max,
    rank_floor,
    rnd,
    num_rounds,
    grow_interval=2,
    warmup_rounds=2,
    stop_rounds=2,
    max_grow_per_event=1,
    usage_alpha=0.5,
    gamma=0.5,
    residual_tau=1.0,
):
    """Hybrid ResDR rank growth + update-space SVD aggregation."""
    score_states = _aggregate_residual_score_states(client_results, client_clusters, num_clusters)
    rank_stats = _server_grow_hybrid_residual_ranks(
        global_model,
        score_states,
        num_clusters=num_clusters,
        rank_target=rank_target,
        rank_max=rank_max,
        rank_floor=rank_floor,
        rnd=rnd,
        num_rounds=num_rounds,
        grow_interval=grow_interval,
        warmup_rounds=warmup_rounds,
        stop_rounds=stop_rounds,
        max_grow_per_event=max_grow_per_event,
        usage_alpha=usage_alpha,
        gamma=gamma,
        residual_tau=residual_tau,
    )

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

            r_cons = min(target_rank, delta_avg.size(0), delta_avg.size(1))
            mat = delta_avg.float()
            try:
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            except RuntimeError:
                u, s, vh = torch.linalg.svd(mat.cpu(), full_matrices=False)
                u = u.to(device)
                s = s.to(device)
                vh = vh.to(device)

            s_root = torch.sqrt(torch.clamp(s[:r_cons], min=1e-12))
            b_new = u[:, :r_cons] * s_root.unsqueeze(0)
            a_new = s_root.unsqueeze(1) * vh[:r_cons, :]
            svd_states[key] = {"A_weight": a_new, "B_weight": b_new, "rank": r_cons}
            consensus_ranks.append(r_cons)

        global_model.load_cluster_from_svd(cluster_id, svd_states)

    _aggregate_router_states(global_model, client_results, device)
    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )

    # Report the final hybrid score distribution after server aggregation.
    hybrid_scores = []
    for key, st in score_states.items():
        try:
            layer_idx = int(key.split("layer_")[1].split("_expert_")[0])
            expert_idx = int(key.split("_expert_")[1])
            r = int(global_model.moe_layers[layer_idx].active_rank[expert_idx].item())
        except Exception:
            r = int(st.get("active_rank", 0))
        hybrid_scores.append(
            _hybrid_score_from_state(
                st,
                active_rank=r,
                rank_floor=rank_floor,
                usage_alpha=usage_alpha,
                gamma=gamma,
                residual_tau=residual_tau,
            )
        )

    rank_stats.update(
        {
            "avg_consensus_rank": float(np.mean(consensus_ranks)) if consensus_ranks else 0.0,
            "score_mean": float(np.mean(hybrid_scores)) if hybrid_scores else 0.0,
            "score_max": float(np.max(hybrid_scores)) if hybrid_scores else 0.0,
        }
    )
    return rank_stats


def _evaluate_clients_inplace(model, client_ids, client_clusters, client_domains_map, client_test_data, device, use_amp):
    """Evaluate without per-client deepcopy. register_expert only changes gradient hooks."""
    accs = {}
    for cid in client_ids:
        if hasattr(model, "register_expert"):
            model.register_expert(client_clusters[cid])
        accs[cid] = evaluate(model, client_test_data[cid], device, client_domains_map[cid], use_amp)
    return accs


def _domain_summary(accs, client_domains_map):
    domain_vals = {}
    for cid, acc in accs.items():
        d = int(client_domains_map[cid])
        domain_vals.setdefault(d, []).append(float(acc))
    return {d: float(np.mean(vals)) for d, vals in sorted(domain_vals.items())}


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"BF16: {torch.cuda.is_bf16_supported()}")

    use_amp = device == "cuda"
    print(f"Config: {vars(args)}")

    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(
        args.samples_per_client,
        args.seed,
    )
    print("Dataset tasks:")
    for d, t in sorted(tasks.items()):
        print(f"  domain {d}: {t.get('dataset', '')}/{t['name']} num_labels={t['num_labels']}")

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
    print(f"Hybrid score: confidence * log1p(residual/{args.residual_tau}) * "
          f"(usage+eps)^{args.res_usage_alpha} / (post_floor_rank+1)^{args.res_gamma}")
    print(f"Hybrid floor: rank_floor={args.rank_floor}, rank_init={args.rank_init}, target_avg_rank={args.rank}")

    base = RobertaModel.from_pretrained(args.model_name_or_path)

    # ------------------------------------------------------
    # Method 1: FedLEASE baseline
    # ------------------------------------------------------
    print("\n" + "=" * 60)
    print(">>> [1] FedLEASE (fixed-rank LoRA factor averaging)")
    print("=" * 60)

    global_lease = FedLEASEModel(
        copy.deepcopy(base),
        num_clusters,
        rank=args.rank,
        top_k=args.top_k,
        router_hidden=args.router_hidden,
        domain_heads_config=domain_heads_config,
    ).to(device)

    results_lease = []
    t0 = time.time()

    for rnd in range(args.num_rounds):
        round_start = time.time()
        client_results = {}

        for cid in client_ids:
            local = copy.deepcopy(global_lease)
            local.register_expert(client_clusters[cid])

            train_client(
                local,
                client_datasets[cid],
                args.lr,
                args.local_epochs,
                device,
                args.batch_size,
                client_domains_map[cid],
                use_amp,
                lambda_gate=0.0,
            )

            client_results[cid] = {
                "expert_states": local.get_cluster_expert_states(client_clusters[cid]),
                "router_states": local.get_router_states(),
                "head_states": local.domain_heads.get_states_by_domain(),
                "data_size": len(client_datasets[cid]),
            }

            del local
            if device == "cuda":
                torch.cuda.empty_cache()

        aggregate_fedlease(
            global_lease,
            client_results,
            client_clusters,
            num_clusters,
            client_domains_map,
            device,
        )

        accs = _evaluate_clients_inplace(global_lease, client_ids, client_clusters, client_domains_map, client_test_data, device, use_amp)
        avg_acc = float(np.mean(list(accs.values())))
        worst_acc = float(min(accs.values()))
        results_lease.append({"global": avg_acc, "worst": worst_acc, "per_client": accs, "per_domain": _domain_summary(accs, client_domains_map)})

        if rnd % args.print_every == 0 or rnd == args.num_rounds - 1:
            print(
                f"  R{rnd:3d} | Avg: {avg_acc:.4f} | Worst: {worst_acc:.4f} "
                f"| {time.time() - round_start:.1f}s"
            )

        del client_results
        if device == "cuda":
            torch.cuda.empty_cache()

    lease_time = time.time() - t0
    lease_best = max(r["global"] for r in results_lease)
    print(
        f"  [FedLEASE] Best: {lease_best:.4f} | Final: {results_lease[-1]['global']:.4f} | "
        f"Worst: {results_lease[-1]['worst']:.4f} | Time: {lease_time:.0f}s"
    )

    # ------------------------------------------------------
    # Method 2: Hybrid ResDR-SVD
    # ------------------------------------------------------
    print("\n" + "=" * 60)
    print(">>> [2] FedLEASE-Hybrid-ResDR-SVD (rank floor + residual-aware post-floor growth)")
    print("=" * 60)

    global_hybrid = FedLEASEResidualModel(
        copy.deepcopy(base),
        num_clusters,
        rank_init=args.rank_init,
        rank_target=args.rank,
        rank_max=args.rank_max,
        top_k=args.top_k,
        router_hidden=args.router_hidden,
        residual_mode=args.residual_mode,
        domain_heads_config=domain_heads_config,
    ).to(device)

    results_hybrid = []
    t0 = time.time()

    for rnd in range(args.num_rounds):
        round_start = time.time()
        client_results = {}

        for cid in client_ids:
            local = copy.deepcopy(global_hybrid)
            local.register_expert(client_clusters[cid])

            train_client(
                local,
                client_datasets[cid],
                args.lr,
                args.local_epochs,
                device,
                args.batch_size,
                client_domains_map[cid],
                use_amp,
                lambda_gate=0.0,
                res_beta=args.res_beta,
                res_min_count=args.res_min_count,
            )

            client_results[cid] = {
                "update_states": local.get_cluster_update_payload(client_clusters[cid]),
                "score_states": local.get_residual_score_payload(
                    client_clusters[cid],
                    gamma=0.0,  # ignore legacy score; hybrid recomputes from raw usage/residual/confidence
                    min_count=args.res_min_count,
                ),
                "router_states": local.get_router_states(),
                "head_states": local.domain_heads.get_states_by_domain(),
                "data_size": len(client_datasets[cid]),
            }

            del local
            if device == "cuda":
                torch.cuda.empty_cache()

        rank_stats = aggregate_fedlease_resdr_hybrid_svd(
            global_hybrid,
            client_results,
            client_clusters,
            num_clusters,
            client_domains_map,
            device,
            rank_target=args.rank,
            rank_max=args.rank_max,
            rank_floor=args.rank_floor,
            rnd=rnd,
            num_rounds=args.num_rounds,
            grow_interval=args.grow_round_interval,
            warmup_rounds=args.grow_warmup_rounds,
            stop_rounds=args.grow_stop_rounds,
            max_grow_per_event=args.max_grow_per_event,
            usage_alpha=args.res_usage_alpha,
            gamma=args.res_gamma,
            residual_tau=args.residual_tau,
        )

        accs = _evaluate_clients_inplace(global_hybrid, client_ids, client_clusters, client_domains_map, client_test_data, device, use_amp)
        avg_acc = float(np.mean(list(accs.values())))
        worst_acc = float(min(accs.values()))
        results_hybrid.append(
            {
                "global": avg_acc,
                "worst": worst_acc,
                "per_client": accs,
                "per_domain": _domain_summary(accs, client_domains_map),
                "rank_stats": rank_stats,
            }
        )

        if rnd % args.print_every == 0 or rnd == args.num_rounds - 1:
            print(
                f"  R{rnd:3d} | Avg: {avg_acc:.4f} | Worst: {worst_acc:.4f} | "
                f"AvgRank: {rank_stats['avg_active_rank']:.2f} | "
                f"Min/MaxR: {rank_stats['min_active_rank']}/{rank_stats['max_active_rank']} | "
                f"Gini: {rank_stats['rank_gini']:.2f} | "
                f"Grown: {rank_stats['grown']} | Floor/Score: {rank_stats.get('floor_grown', 0)}/{rank_stats.get('score_grown', 0)} | "
                f"ScoreMax: {rank_stats['score_max']:.2e} | "
                f"{time.time() - round_start:.1f}s"
            )

        del client_results
        if device == "cuda":
            torch.cuda.empty_cache()

    hybrid_time = time.time() - t0
    hybrid_best = max(r["global"] for r in results_hybrid)
    print(
        f"  [Hybrid-ResDR-SVD] Best: {hybrid_best:.4f} | "
        f"Final: {results_hybrid[-1]['global']:.4f} | "
        f"Worst: {results_hybrid[-1]['worst']:.4f} | Time: {hybrid_time:.0f}s"
    )

    print("\n" + "=" * 72)
    print("COMPARE: FedLEASE vs Hybrid-ResDR-SVD")
    print("=" * 72)
    print(f"  {'Method':<30} {'Best':>6} {'Final':>6} {'Worst':>6} {'Time':>6}")
    print(f"  {'-' * 30} {'-----':>6} {'-----':>6} {'-----':>6} {'-----':>6}")
    print(
        f"  {'[1] FedLEASE':<30} {lease_best:>6.3f} "
        f"{results_lease[-1]['global']:>6.3f} {results_lease[-1]['worst']:>6.3f} {lease_time:>5.0f}s"
    )
    print(
        f"  {'[2] Hybrid-ResDR-SVD':<30} {hybrid_best:>6.3f} "
        f"{results_hybrid[-1]['global']:>6.3f} {results_hybrid[-1]['worst']:>6.3f} {hybrid_time:>5.0f}s"
    )
    print(f"\n  Hybrid vs FedLEASE (Best): {(hybrid_best - lease_best) * 100:+.2f}%")
    print(f"  Hybrid vs FedLEASE (Final): {(results_hybrid[-1]['global'] - results_lease[-1]['global']) * 100:+.2f}%")
    print(f"  Hybrid vs FedLEASE (Worst): {(results_hybrid[-1]['worst'] - results_lease[-1]['worst']) * 100:+.2f}%")
    print(
        f"  Final Hybrid rank stats: "
        f"AvgActive={results_hybrid[-1]['rank_stats']['avg_active_rank']:.2f}, "
        f"Min={results_hybrid[-1]['rank_stats']['min_active_rank']}, "
        f"Max={results_hybrid[-1]['rank_stats']['max_active_rank']}, "
        f"Gini={results_hybrid[-1]['rank_stats']['rank_gini']:.2f}"
    )
    print("  Final per-domain accuracy:")
    for d in sorted(domain_heads_config):
        task_name = tasks[d].get("name", str(d))
        lval = results_lease[-1]["per_domain"].get(d, float("nan"))
        hval = results_hybrid[-1]["per_domain"].get(d, float("nan"))
        print(f"    domain {d} ({task_name:<8}) FedLEASE={lval:.4f} | Hybrid={hval:.4f} | Δ={(hval-lval)*100:+.2f}%")

    all_results = {
        "config": vars(args),
        "score_formula": "confidence * log1p(residual/residual_tau) * (usage+eps)^res_usage_alpha / (max(rank-rank_floor,0)+1)^res_gamma, with uniform floor growth first",
        "fedlease": {"rounds": results_lease, "time": lease_time},
        "hybrid_resdr_svd": {"rounds": results_hybrid, "time": hybrid_time},
        "client_clusters": client_clusters,
        "domain_heads_config": domain_heads_config,
        "tasks": {int(k): v for k, v in tasks.items()},
    }

    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"results/fair_compare_fedlease_vs_hybrid_resdr_svd_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=3)
    parser.add_argument("--samples_per_client", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--rank_init", type=int, default=4)
    parser.add_argument("--rank_floor", type=int, default=6)
    parser.add_argument("--rank_max", type=int, default=16)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--router_hidden", type=int, default=64)
    parser.add_argument("--res_beta", type=float, default=0.9)
    parser.add_argument("--res_gamma", type=float, default=0.5, help="Weak post-floor rank penalty exponent")
    parser.add_argument("--res_usage_alpha", type=float, default=0.5, help="Sub-linear usage exponent")
    parser.add_argument("--residual_tau", type=float, default=1.0, help="Scale for log1p residual compression")
    parser.add_argument("--res_min_count", type=float, default=32.0)
    parser.add_argument("--residual_mode", type=str, default="frob", choices=["frob", "spectral"])
    parser.add_argument("--grow_round_interval", type=int, default=2)
    parser.add_argument("--grow_warmup_rounds", type=int, default=2)
    parser.add_argument("--grow_stop_rounds", type=int, default=2)
    parser.add_argument("--max_grow_per_event", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--model_name_or_path", type=str, default="roberta-base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print_every", type=int, default=5)
    parser.add_argument("--log_file", type=str, default="./log_fedlease_vs_hybrid_resdr")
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
