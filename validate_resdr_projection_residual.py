"""
Validate the ResDR projection residual R = (I - P_B) G (I - P_A).

This script is intentionally independent from the main FedLEASE/ResDR training
runner. It provides three kinds of evidence that the residual used by ResDR is
measuring the part of the full gradient G that the current LoRA A/B factors
cannot express at the current rank:

  A) Synthetic sanity checks:
     - If G is constructed inside the current LoRA tangent space, residual ~ 0.
     - If G is constructed in the orthogonal complement, residual ~ G.
     - R is orthogonal to random tangent directions B dA + dB A.

  B) Real-batch checks on the current project model/data:
     - Reuses FedLEASEResidualModel and the project dataset loader.
     - Runs forward/backward on real batches, reconstructs each layer's local G,
       computes R, and reports orthogonality errors.

  C) Optional rank-growth loss probe:
     - Selects top/bottom residual candidates among layers for the assigned expert.
     - Adds one active rank to exactly one candidate layer in a copied model.
     - Trains a few small steps and compares loss decrease.

Run from the same directory as fair_comparison_resdr_factor_avg.py and
real_data_validate_optimized.py, for example:

  python validate_resdr_projection_residual.py \
    --mode all --client_id 0 --warmup_steps 20 \
    --num_real_batches 2 --run_loss_probe --probe_steps 5

Notes:
  - The script does not modify the main training files.
  - It saves JSON/CSV summaries under --output_dir.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fair_comparison_resdr_factor_avg import FedLEASEResidualModel, _get_amp_ctx
from real_data_validate_optimized import (
    dynamic_collate_fn,
    setup_datasets,
    tokenize_to_datasets,
)


# -----------------------------------------------------------------------------
# Linear algebra utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_orth(mat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Return an orthonormal basis for the column space of mat."""
    mat = mat.float()
    if mat.numel() == 0 or mat.size(1) == 0:
        return mat.new_zeros((mat.size(0), 0))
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


def orthogonal_complement(mat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Return an orthonormal basis for the orthogonal complement of col(mat)."""
    mat = mat.float()
    d = mat.size(0)
    if mat.numel() == 0 or mat.size(1) == 0 or torch.linalg.norm(mat).item() < eps:
        return torch.eye(d, device=mat.device, dtype=torch.float32)
    try:
        u, s, _ = torch.linalg.svd(mat, full_matrices=True)
    except RuntimeError:
        u, s, _ = torch.linalg.svd(mat.cpu(), full_matrices=True)
        u = u.to(mat.device)
        s = s.to(mat.device)
    rank = int((s > eps).sum().item())
    if rank >= d:
        return mat.new_zeros((d, 0))
    return u[:, rank:]


def projection_residual(
    G: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute R=(I-P_B)G(I-P_A), where P_A projects onto col(A^T)."""
    G = G.float()
    A = A.float()
    B = B.float()
    U_A = safe_orth(A.t(), eps=eps)  # [d_in, r_eff]
    U_B = safe_orth(B, eps=eps)      # [d_out, r_eff]

    R = G
    if U_B.numel() > 0:
        R = R - U_B @ (U_B.t() @ R)
    if U_A.numel() > 0:
        R = R - (R @ U_A) @ U_A.t()
    return R, U_A, U_B


def orthogonality_metrics(
    G: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    n_tangent_trials: int = 20,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Return norms/dots verifying that R is orthogonal to the LoRA tangent space."""
    R, _, _ = projection_residual(G, A, B)
    G = G.float()
    A = A.float()
    B = B.float()
    r_norm = torch.linalg.norm(R).item()
    g_norm = torch.linalg.norm(G).item()
    a_norm = torch.linalg.norm(A).item()
    b_norm = torch.linalg.norm(B).item()

    left = torch.linalg.norm(B.t() @ R).item() / (b_norm * r_norm + eps)
    right = torch.linalg.norm(R @ A.t()).item() / (a_norm * r_norm + eps)

    dots = []
    for _ in range(n_tangent_trials):
        dA = torch.randn_like(A)
        dB = torch.randn_like(B)
        T = B @ dA + dB @ A
        dot = torch.sum(R * T).item() / (
            torch.linalg.norm(R).item() * torch.linalg.norm(T).item() + eps
        )
        dots.append(abs(dot))

    return {
        "g_norm": float(g_norm),
        "r_norm": float(r_norm),
        "residual_ratio": float(r_norm / (g_norm + eps)),
        "left_orth_error": float(left),
        "right_orth_error": float(right),
        "tangent_dot_abs_mean": float(np.mean(dots)) if dots else 0.0,
        "tangent_dot_abs_max": float(np.max(dots)) if dots else 0.0,
    }


def residual_svd_expansion_test(
    G: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    k: int = 1,
    n_random: int = 5,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compare residual reduction after adding top residual directions vs random dirs."""
    R_old, U_A, U_B = projection_residual(G, A, B)
    old_norm = torch.linalg.norm(R_old).item()
    if old_norm < eps:
        return {
            "old_residual_norm": float(old_norm),
            "svd_new_residual_norm": float(old_norm),
            "svd_residual_ratio": 1.0,
            "svd_reduction": 0.0,
            "random_ratio_mean": 1.0,
            "random_reduction_mean": 0.0,
        }

    max_k = min(k, R_old.size(0), R_old.size(1))
    try:
        U, _, Vh = torch.linalg.svd(R_old.float(), full_matrices=False)
    except RuntimeError:
        U, _, Vh = torch.linalg.svd(R_old.float().cpu(), full_matrices=False)
        U = U.to(R_old.device)
        Vh = Vh.to(R_old.device)

    B_add = U[:, :max_k]
    A_add = Vh[:max_k, :]
    B_svd = torch.cat([B.float(), B_add], dim=1)
    A_svd = torch.cat([A.float(), A_add], dim=0)
    R_new, _, _ = projection_residual(G, A_svd, B_svd)
    svd_norm = torch.linalg.norm(R_new).item()

    random_ratios = []
    for _ in range(n_random):
        # Random directions in the complements of the current B and A^T spaces.
        if U_B.numel() > 0:
            rb = torch.randn(B.size(0), max_k, device=B.device)
            rb = rb - U_B @ (U_B.t() @ rb)
        else:
            rb = torch.randn(B.size(0), max_k, device=B.device)
        Qb = safe_orth(rb)
        if Qb.size(1) < max_k:
            Qb = torch.randn(B.size(0), max_k, device=B.device)
            Qb = safe_orth(Qb)
        Qb = Qb[:, :max_k]

        if U_A.numel() > 0:
            ra = torch.randn(A.size(1), max_k, device=A.device)
            ra = ra - U_A @ (U_A.t() @ ra)
        else:
            ra = torch.randn(A.size(1), max_k, device=A.device)
        Qa = safe_orth(ra)
        if Qa.size(1) < max_k:
            Qa = torch.randn(A.size(1), max_k, device=A.device)
            Qa = safe_orth(Qa)
        A_rand_add = Qa[:, :max_k].t()

        B_rand = torch.cat([B.float(), Qb], dim=1)
        A_rand = torch.cat([A.float(), A_rand_add], dim=0)
        R_rand, _, _ = projection_residual(G, A_rand, B_rand)
        random_ratios.append(torch.linalg.norm(R_rand).item() / (old_norm + eps))

    return {
        "old_residual_norm": float(old_norm),
        "svd_new_residual_norm": float(svd_norm),
        "svd_residual_ratio": float(svd_norm / (old_norm + eps)),
        "svd_reduction": float(1.0 - svd_norm / (old_norm + eps)),
        "random_ratio_mean": float(np.mean(random_ratios)) if random_ratios else 1.0,
        "random_reduction_mean": float(1.0 - np.mean(random_ratios)) if random_ratios else 0.0,
    }


# -----------------------------------------------------------------------------
# Part A: synthetic validation
# -----------------------------------------------------------------------------


def validate_synthetic(
    d_out: int = 96,
    d_in: int = 80,
    rank: int = 8,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, float]:
    set_seed(seed)
    dev = torch.device(device)
    A = torch.randn(rank, d_in, device=dev)
    B = torch.randn(d_out, rank, device=dev)

    # Tangent-space gradient: G_in = B X + Y A.
    X = torch.randn(rank, d_in, device=dev)
    Y = torch.randn(d_out, rank, device=dev)
    G_in = B @ X + Y @ A
    R_in, _, _ = projection_residual(G_in, A, B)
    tangent_ratio = torch.linalg.norm(R_in).item() / (torch.linalg.norm(G_in).item() + 1e-12)

    # Orthogonal-complement gradient: G_out = U_B_perp C U_A_perp^T.
    UB_perp = orthogonal_complement(B)
    UA_perp = orthogonal_complement(A.t())
    if UB_perp.size(1) == 0 or UA_perp.size(1) == 0:
        outside_recovery_error = 0.0
        outside_ratio = 0.0
    else:
        C = torch.randn(UB_perp.size(1), UA_perp.size(1), device=dev)
        G_out = UB_perp @ C @ UA_perp.t()
        R_out, _, _ = projection_residual(G_out, A, B)
        outside_recovery_error = torch.linalg.norm(R_out - G_out).item() / (
            torch.linalg.norm(G_out).item() + 1e-12
        )
        outside_ratio = torch.linalg.norm(R_out).item() / (torch.linalg.norm(G_out).item() + 1e-12)

    metrics = orthogonality_metrics(G_in + G_out if 'G_out' in locals() else G_in, A, B)
    out = {
        "synthetic_tangent_residual_ratio": float(tangent_ratio),
        "synthetic_outside_recovery_error": float(outside_recovery_error),
        "synthetic_outside_residual_ratio": float(outside_ratio),
    }
    out.update({f"synthetic_{k}": v for k, v in metrics.items()})
    return out


# -----------------------------------------------------------------------------
# Project data/model helpers
# -----------------------------------------------------------------------------


def build_project_model_and_data(args, device: str):
    """Load the project's data, tokenizer, and FedLEASEResidualModel."""
    from transformers import RobertaModel, RobertaTokenizer

    client_data_raw, client_domains, tasks, _ = setup_datasets(args.samples_per_client, args.seed)
    tokenizer = RobertaTokenizer.from_pretrained(args.model_name_or_path)
    client_datasets = tokenize_to_datasets(client_data_raw, tokenizer, args.max_length)

    client_ids = sorted(client_datasets.keys())
    client_domains_map = {cid: client_domains[cid] for cid in client_ids}
    domains = sorted(set(client_domains_map.values()))
    domain_to_cluster = {d: i for i, d in enumerate(domains)}
    client_clusters = {cid: domain_to_cluster[client_domains_map[cid]] for cid in client_ids}
    domain_heads_config = {d: t["num_labels"] for d, t in tasks.items()}

    base = RobertaModel.from_pretrained(args.model_name_or_path)
    model = FedLEASEResidualModel(
        base,
        num_experts=len(domain_to_cluster),
        rank_init=args.rank_init,
        rank_target=args.rank,
        rank_max=args.rank_max,
        top_k=args.top_k,
        router_hidden=args.router_hidden,
        residual_mode=args.residual_mode,
        domain_heads_config=domain_heads_config,
    ).to(device)

    metadata = {
        "client_ids": client_ids,
        "client_domains_map": client_domains_map,
        "client_clusters": client_clusters,
        "domain_heads_config": domain_heads_config,
        "tasks": {str(d): t.get("name", str(d)) for d, t in tasks.items()},
    }
    return model, client_datasets, metadata


def warmup_train_steps(
    model: FedLEASEResidualModel,
    dataset,
    domain_id: int,
    cluster_id: int,
    args,
    device: str,
) -> None:
    """Do a few local training steps so B is not all zero before validation."""
    if args.warmup_steps <= 0:
        return

    model.train()
    model.to(device)
    model.register_expert(cluster_id)
    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dynamic_collate_fn,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    steps = 0
    while steps < args.warmup_steps:
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _get_amp_ctx(device, args.use_amp):
                logits = model(input_ids, attn, domain_id=domain_id)
                loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            # Clear hooks/caches created by the ResDR layer. We only need warmup training here.
            for moe in model.moe_layers:
                moe.clear_residual_cache()
            steps += 1
            if steps >= args.warmup_steps:
                break


@dataclass
class RealBatchRecord:
    batch_index: int
    layer_index: int
    expert_id: int
    active_rank: int
    usage: float
    active_tokens: float
    confidence: float
    g_norm: float
    r_norm: float
    residual_ratio: float
    score_proxy: float
    left_orth_error: float
    right_orth_error: float
    tangent_dot_abs_mean: float
    tangent_dot_abs_max: float
    svd_residual_ratio: float
    svd_reduction: float
    random_ratio_mean: float
    random_reduction_mean: float


def _reconstruct_layer_gradient_and_metrics(
    moe,
    batch_index: int,
    layer_index: int,
    min_count: float,
    expansion_k: int,
    random_trials: int,
) -> Optional[RealBatchRecord]:
    """Use the cached x/top-k/grad_out in one ResDR layer to reconstruct G and R."""
    needed = ["_cache_x_flat", "_cache_grad_out", "_cache_topk_idx", "_cache_topk_w"]
    if not all(hasattr(moe, name) for name in needed):
        return None

    m = int(moe.assigned_expert)
    x = moe._cache_x_flat.float()
    grad_out = moe._cache_grad_out
    if grad_out.dim() == 3:
        grad_out = grad_out.reshape(-1, grad_out.size(-1))
    else:
        grad_out = grad_out.reshape(-1, grad_out.size(-1))
    grad_out = grad_out.float()

    topk_idx = moe._cache_topk_idx
    topk_w = moe._cache_topk_w
    selected = (topk_idx == m).float()
    w = (topk_w.float() * selected).sum(dim=1)
    usage = float(w.mean().item())
    if moe._cache_has_seq:
        w_flat = w[:, None].expand(-1, moe._cache_seq_len).reshape(-1, 1)
    else:
        w_flat = w.reshape(-1, 1)
    active_tokens = float((w_flat > 0).sum().item())
    if usage <= 0 or active_tokens <= 0:
        return None

    d_eff = grad_out * w_flat.to(grad_out.device, grad_out.dtype)
    G = (d_eff.t() @ x.to(d_eff.device)) / max(1.0, float(x.size(0)))

    r = int(moe.active_rank[m].item())
    A = moe.A_weight[m, :r].detach().float()
    B = moe.B_weight[m, :, :r].detach().float()

    ortho = orthogonality_metrics(G, A, B, n_tangent_trials=8)
    expansion = residual_svd_expansion_test(
        G,
        A,
        B,
        k=expansion_k,
        n_random=random_trials,
    )
    confidence = active_tokens / (active_tokens + float(min_count))
    # A score proxy close to the hybrid recommendation: confidence * log1p(residual) * sqrt(usage).
    score_proxy = confidence * math.log1p(ortho["r_norm"]) * math.sqrt(max(usage, 0.0) + 1e-12)

    return RealBatchRecord(
        batch_index=batch_index,
        layer_index=layer_index,
        expert_id=m,
        active_rank=r,
        usage=usage,
        active_tokens=active_tokens,
        confidence=float(confidence),
        g_norm=ortho["g_norm"],
        r_norm=ortho["r_norm"],
        residual_ratio=ortho["residual_ratio"],
        score_proxy=float(score_proxy),
        left_orth_error=ortho["left_orth_error"],
        right_orth_error=ortho["right_orth_error"],
        tangent_dot_abs_mean=ortho["tangent_dot_abs_mean"],
        tangent_dot_abs_max=ortho["tangent_dot_abs_max"],
        svd_residual_ratio=expansion["svd_residual_ratio"],
        svd_reduction=expansion["svd_reduction"],
        random_ratio_mean=expansion["random_ratio_mean"],
        random_reduction_mean=expansion["random_reduction_mean"],
    )


def collect_real_batch_records(
    model: FedLEASEResidualModel,
    dataset,
    domain_id: int,
    cluster_id: int,
    args,
    device: str,
) -> List[RealBatchRecord]:
    """Run real forward/backward passes and collect residual validation metrics."""
    model.train()
    model.to(device)
    model.register_expert(cluster_id)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dynamic_collate_fn,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    records: List[RealBatchRecord] = []
    for batch_index, batch in enumerate(loader):
        if batch_index >= args.num_real_batches:
            break
        model.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attn = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with _get_amp_ctx(device, args.use_amp):
            logits = model(input_ids, attn, domain_id=domain_id)
            loss = criterion(logits, labels)
        loss.backward()

        for layer_index, moe in enumerate(model.moe_layers):
            rec = _reconstruct_layer_gradient_and_metrics(
                moe,
                batch_index=batch_index,
                layer_index=layer_index,
                min_count=args.res_min_count,
                expansion_k=args.expansion_k,
                random_trials=args.random_trials,
            )
            if rec is not None:
                records.append(rec)
            moe.clear_residual_cache()
        model.zero_grad(set_to_none=True)

    return records


# -----------------------------------------------------------------------------
# Optional Part C: loss probe for top/bottom residual candidates
# -----------------------------------------------------------------------------


def _take_batches(dataset, batch_size: int, n_batches: int, device: str) -> List[dict]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=dynamic_collate_fn,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    batches = []
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        batches.append(b)
    return batches


def _mean_loss(model, batches: Sequence[dict], domain_id: int, device: str, use_amp: bool) -> float:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses = []
    with torch.no_grad():
        for batch in batches:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with _get_amp_ctx(device, use_amp):
                logits = model(input_ids, attn, domain_id=domain_id)
                loss = criterion(logits, labels)
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def _train_probe_steps(
    model,
    batches: Sequence[dict],
    domain_id: int,
    cluster_id: int,
    args,
    device: str,
) -> None:
    model.train()
    model.register_expert(cluster_id)
    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    steps = 0
    while steps < args.probe_steps:
        for batch in batches:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _get_amp_ctx(device, args.use_amp):
                logits = model(input_ids, attn, domain_id=domain_id)
                loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            for moe in model.moe_layers:
                moe.clear_residual_cache()
            steps += 1
            if steps >= args.probe_steps:
                break


def run_loss_probe(
    model: FedLEASEResidualModel,
    records: List[RealBatchRecord],
    dataset,
    domain_id: int,
    cluster_id: int,
    args,
    device: str,
) -> Dict[str, object]:
    """Probe whether high residual candidates benefit more from one added rank."""
    valid = [r for r in records if r.expert_id == cluster_id]
    if not valid:
        return {"enabled": False, "reason": "no valid records for selected cluster"}

    # Aggregate duplicate layer records across batches by mean score.
    by_layer: Dict[int, List[RealBatchRecord]] = {}
    for rec in valid:
        by_layer.setdefault(rec.layer_index, []).append(rec)
    candidates = []
    for layer_idx, rs in by_layer.items():
        candidates.append({
            "layer_index": layer_idx,
            "score_proxy": float(np.mean([x.score_proxy for x in rs])),
            "residual_ratio": float(np.mean([x.residual_ratio for x in rs])),
            "r_norm": float(np.mean([x.r_norm for x in rs])),
            "active_rank": int(rs[0].active_rank),
        })
    candidates.sort(key=lambda x: x["score_proxy"], reverse=True)
    k = min(args.top_candidates, max(1, len(candidates) // 3))
    selected = [("top", c) for c in candidates[:k]] + [("bottom", c) for c in candidates[-k:]]

    train_batches = _take_batches(dataset, args.batch_size, args.probe_train_batches, device)
    eval_batches = _take_batches(dataset, args.batch_size, args.probe_eval_batches, device)
    base_state = copy.deepcopy(model.state_dict())
    probe_results = []

    for group, cand in selected:
        probe_model = copy.deepcopy(model).to(device)
        probe_model.load_state_dict(base_state)
        probe_model.register_expert(cluster_id)
        layer_idx = int(cand["layer_index"])
        moe = probe_model.moe_layers[layer_idx]
        before_rank = int(moe.active_rank[cluster_id].item())
        added = moe.grow_expert_rank(cluster_id, 1)
        if added <= 0:
            del probe_model
            continue
        before_loss = _mean_loss(probe_model, eval_batches, domain_id, device, args.use_amp)
        _train_probe_steps(probe_model, train_batches, domain_id, cluster_id, args, device)
        after_loss = _mean_loss(probe_model, eval_batches, domain_id, device, args.use_amp)
        probe_results.append({
            "group": group,
            "layer_index": layer_idx,
            "score_proxy": cand["score_proxy"],
            "residual_ratio": cand["residual_ratio"],
            "r_norm": cand["r_norm"],
            "rank_before": before_rank,
            "rank_after": before_rank + added,
            "loss_before": before_loss,
            "loss_after": after_loss,
            "delta_loss": before_loss - after_loss,
        })
        del probe_model
        if device == "cuda":
            torch.cuda.empty_cache()

    top_delta = [x["delta_loss"] for x in probe_results if x["group"] == "top"]
    bottom_delta = [x["delta_loss"] for x in probe_results if x["group"] == "bottom"]
    scores = [x["score_proxy"] for x in probe_results]
    deltas = [x["delta_loss"] for x in probe_results]
    corr = float(np.corrcoef(scores, deltas)[0, 1]) if len(probe_results) >= 2 else float("nan")

    return {
        "enabled": True,
        "top_avg_delta_loss": float(np.mean(top_delta)) if top_delta else float("nan"),
        "bottom_avg_delta_loss": float(np.mean(bottom_delta)) if bottom_delta else float("nan"),
        "pearson_corr_score_delta_loss": corr,
        "num_candidates": len(probe_results),
        "details": probe_results,
    }


# -----------------------------------------------------------------------------
# Saving/reporting
# -----------------------------------------------------------------------------


def summarize_records(records: Sequence[RealBatchRecord]) -> Dict[str, float]:
    if not records:
        return {}
    keys = [
        "g_norm", "r_norm", "residual_ratio", "left_orth_error", "right_orth_error",
        "tangent_dot_abs_mean", "svd_residual_ratio", "svd_reduction",
        "random_ratio_mean", "random_reduction_mean", "score_proxy",
    ]
    out = {}
    for key in keys:
        vals = [getattr(r, key) for r in records]
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_median"] = float(np.median(vals))
        out[f"{key}_max"] = float(np.max(vals))
    return out


def save_outputs(
    output_dir: str,
    payload: Dict[str, object],
    records: Sequence[RealBatchRecord],
) -> Tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(output_dir, f"resdr_projection_validation_{ts}.json")
    csv_path = os.path.join(output_dir, f"resdr_projection_validation_records_{ts}.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    if records:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
            writer.writeheader()
            for rec in records:
                writer.writerow(asdict(rec))
    else:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            f.write("empty\n")
    return json_path, csv_path


def print_summary(payload: Dict[str, object]) -> None:
    print("\n" + "=" * 80)
    print("ResDR projection residual validation summary")
    print("=" * 80)
    if "synthetic" in payload:
        s = payload["synthetic"]
        print("[Synthetic]")
        print(f"  tangent residual ratio      : {s.get('synthetic_tangent_residual_ratio', float('nan')):.3e}")
        print(f"  outside recovery error      : {s.get('synthetic_outside_recovery_error', float('nan')):.3e}")
        print(f"  outside residual ratio      : {s.get('synthetic_outside_residual_ratio', float('nan')):.3e}")
    if "real_summary" in payload:
        r = payload["real_summary"]
        print("[Real batch]")
        print(f"  records                     : {payload.get('num_real_records', 0)}")
        print(f"  mean residual ratio         : {r.get('residual_ratio_mean', float('nan')):.3e}")
        print(f"  mean left orth error        : {r.get('left_orth_error_mean', float('nan')):.3e}")
        print(f"  mean right orth error       : {r.get('right_orth_error_mean', float('nan')):.3e}")
        print(f"  mean SVD residual reduction : {r.get('svd_reduction_mean', float('nan')):.3e}")
        print(f"  mean random reduction       : {r.get('random_reduction_mean', float('nan')):.3e}")
    if "loss_probe" in payload:
        p = payload["loss_probe"]
        print("[Loss probe]")
        if p.get("enabled"):
            print(f"  top avg delta loss          : {p.get('top_avg_delta_loss', float('nan')):.4e}")
            print(f"  bottom avg delta loss       : {p.get('bottom_avg_delta_loss', float('nan')):.4e}")
            print(f"  corr(score, delta_loss)     : {p.get('pearson_corr_score_delta_loss', float('nan')):.4f}")
        else:
            print(f"  skipped: {p.get('reason', 'disabled')}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate ResDR projection residual R=(I-PB)G(I-PA).")
    p.add_argument("--mode", choices=["synthetic", "real", "all"], default="all")
    p.add_argument("--output_dir", type=str, default="results")
    p.add_argument("--seed", type=int, default=42)

    # Synthetic settings.
    p.add_argument("--synthetic_dout", type=int, default=96)
    p.add_argument("--synthetic_din", type=int, default=80)
    p.add_argument("--synthetic_rank", type=int, default=8)

    # Project/model/data settings.
    p.add_argument("--model_name_or_path", type=str, default="roberta-base")
    p.add_argument("--samples_per_client", type=int, default=500)
    p.add_argument("--client_id", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--rank_init", type=int, default=4)
    p.add_argument("--rank_max", type=int, default=16)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--router_hidden", type=int, default=64)
    p.add_argument("--residual_mode", choices=["frob", "spectral"], default="frob")
    p.add_argument("--res_min_count", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup_steps", type=int, default=20, help="Small local warmup before measuring G/R.")
    p.add_argument("--num_real_batches", type=int, default=2)
    p.add_argument("--expansion_k", type=int, default=1)
    p.add_argument("--random_trials", type=int, default=5)
    p.add_argument("--no_amp", action="store_true", help="Disable CUDA autocast.")

    # Optional loss probe.
    p.add_argument("--run_loss_probe", action="store_true")
    p.add_argument("--top_candidates", type=int, default=6)
    p.add_argument("--probe_steps", type=int, default=5)
    p.add_argument("--probe_train_batches", type=int, default=2)
    p.add_argument("--probe_eval_batches", type=int, default=2)
    return p


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.use_amp = bool(device == "cuda" and not args.no_amp)
    print(f"Device: {device} | use_amp={args.use_amp}")
    print(f"Config: {vars(args)}")

    payload: Dict[str, object] = {
        "config": vars(args),
        "device": device,
        "started_at": datetime.now().isoformat(),
    }
    records: List[RealBatchRecord] = []

    if args.mode in {"synthetic", "all"}:
        syn_device = device if device == "cuda" else "cpu"
        payload["synthetic"] = validate_synthetic(
            d_out=args.synthetic_dout,
            d_in=args.synthetic_din,
            rank=args.synthetic_rank,
            seed=args.seed,
            device=syn_device,
        )

    if args.mode in {"real", "all"}:
        t0 = time.time()
        model, client_datasets, metadata = build_project_model_and_data(args, device)
        cid = int(args.client_id)
        if cid not in client_datasets:
            raise ValueError(f"client_id={cid} not found. Available: {sorted(client_datasets)}")
        domain_id = int(metadata["client_domains_map"][cid])
        cluster_id = int(metadata["client_clusters"][cid])
        print(f"Selected client {cid}: domain={domain_id}, cluster/expert={cluster_id}")
        warmup_train_steps(model, client_datasets[cid], domain_id, cluster_id, args, device)
        records = collect_real_batch_records(model, client_datasets[cid], domain_id, cluster_id, args, device)
        payload["metadata"] = metadata
        payload["selected_client"] = {"client_id": cid, "domain_id": domain_id, "cluster_id": cluster_id}
        payload["num_real_records"] = len(records)
        payload["real_summary"] = summarize_records(records)
        payload["real_runtime_sec"] = time.time() - t0

        if args.run_loss_probe:
            payload["loss_probe"] = run_loss_probe(
                model,
                records,
                client_datasets[cid],
                domain_id,
                cluster_id,
                args,
                device,
            )
        else:
            payload["loss_probe"] = {"enabled": False, "reason": "--run_loss_probe not set"}

    payload["finished_at"] = datetime.now().isoformat()
    json_path, csv_path = save_outputs(args.output_dir, payload, records)
    print_summary(payload)
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")


if __name__ == "__main__":
    main()
