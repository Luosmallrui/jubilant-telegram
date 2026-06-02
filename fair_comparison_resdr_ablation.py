"""
=========================================================================
FedLEASE-ResDR-SVD Ablation Runner
=========================================================================

Ablations implemented around the same main ResDR configuration:
  full             : score = usage * residual * confidence / (r + 1)^gamma
  usage_only       : score = usage / (r + 1)^gamma
  residual_only    : score = residual * confidence / (r + 1)^gamma
  no_confidence    : score = usage * residual / (r + 1)^gamma
  no_rank_penalty  : score = usage * residual * confidence
  uniform_growth   : ignore score; grow ranks uniformly from rank_init to rank target

This script reuses the model, data, training, evaluation, and SVD aggregation
building blocks from fair_comparison_resdr_factor_avg.py and
real_data_validate_optimized.py.

Recommended main configuration for the ablation stage:
  rank_init=4, rank=8, rank_max=16, grow_round_interval=1,
  grow_warmup_rounds=1, res_gamma=1.2

Example:
  python fair_comparison_resdr_ablation.py \
    --num_rounds 50 --local_epochs 3 --samples_per_client 500 \
    --batch_size 32 --rank 8 --rank_init 4 --rank_max 16 \
    --grow_round_interval 1 --grow_warmup_rounds 1 \
    --ablation_variants full,usage_only,residual_only,no_confidence,no_rank_penalty,uniform_growth \
    --log_file ./log_resdr_ablation
=========================================================================
"""

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, Iterable, List

import numpy as np
import torch

from fair_comparison_resdr_factor_avg import (
    FedLEASEResidualModel,
    _aggregate_residual_score_states,
    _sanitize_hf_endpoint_envs,
    _server_grow_residual_ranks,
    aggregate_domain_heads,
    evaluate,
    train_client,
)
from real_data_validate_optimized import (
    setup_datasets,
    tokenize_data_flat,
    tokenize_to_datasets,
)


ABLATION_VARIANTS = [
    "full",
    "usage_only",
    "residual_only",
    "no_confidence",
    "no_rank_penalty",
    "uniform_growth",
]


def _rank_gini(values: Iterable[int]) -> float:
    arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
    if arr.size == 0 or np.allclose(arr.sum(), 0.0):
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def _rewrite_score_states_for_ablation(
    client_results: Dict[int, dict],
    variant: str,
    gamma: float,
    eps: float = 1e-12,
) -> None:
    """Rewrite client-side score payloads to implement ablations A-D.

    This keeps the same locally measured usage/residual/confidence values and
    changes only the scalar score consumed by the server growth policy.
    """
    if variant == "uniform_growth":
        return

    for result in client_results.values():
        for state in result.get("score_states", {}).values():
            usage = float(state.get("usage", 0.0))
            residual = float(state.get("residual", 0.0))
            confidence = float(state.get("confidence", 0.0))
            active_rank = float(state.get("active_rank", 0.0))

            if variant == "full":
                penalty_gamma = gamma
                numerator = usage * residual * confidence
                formula = "usage*residual*confidence/(r+1)^gamma"
            elif variant == "usage_only":
                penalty_gamma = gamma
                numerator = usage
                formula = "usage/(r+1)^gamma"
            elif variant == "residual_only":
                penalty_gamma = gamma
                numerator = residual * confidence
                formula = "residual*confidence/(r+1)^gamma"
            elif variant == "no_confidence":
                penalty_gamma = gamma
                numerator = usage * residual
                formula = "usage*residual/(r+1)^gamma"
            elif variant == "no_rank_penalty":
                penalty_gamma = 0.0
                numerator = usage * residual * confidence
                formula = "usage*residual*confidence"
            else:
                raise ValueError(f"Unknown ablation variant: {variant}")

            denom = max((active_rank + 1.0) ** penalty_gamma, eps)
            state["score"] = float(numerator / denom)
            state["score_formula"] = formula
            state["score_ablation"] = variant
            state["score_gamma_used"] = float(penalty_gamma)


def _server_grow_uniform_ranks(
    global_model: FedLEASEResidualModel,
    num_clusters: int,
    rank_target: int,
    rank_max: int,
    rnd: int,
    num_rounds: int,
    grow_interval: int = 1,
    warmup_rounds: int = 1,
    stop_rounds: int = 2,
    max_grow_per_event: int = 1,
) -> dict:
    """Uniform-growth control ablation.

    It ignores residual/usage scores and grows the lowest-rank experts first
    inside each layer. With Q=num_clusters*max_grow_per_event, this makes each
    expert grow nearly uniformly until the per-layer average rank reaches
    rank_target.
    """
    stats_before = global_model.get_active_rank_stats()
    if rnd < warmup_rounds:
        return {**stats_before, "grown": 0, "growth_event": False, "growth_strategy": "uniform"}
    if stop_rounds > 0 and rnd >= num_rounds - stop_rounds:
        return {**stats_before, "grown": 0, "growth_event": False, "growth_strategy": "uniform"}
    if grow_interval <= 0 or (rnd - warmup_rounds) % grow_interval != 0:
        return {**stats_before, "grown": 0, "growth_event": False, "growth_strategy": "uniform"}

    grown = 0
    layer_grown = []
    for moe in global_model.moe_layers:
        target_total = int(num_clusters * rank_target)
        current_total = int(moe.active_rank.sum().item())
        budget_left = max(0, target_total - current_total)
        if budget_left <= 0:
            layer_grown.append(0)
            continue

        # Same per-event quota scale as score-driven growth for fairness.
        Q = min(num_clusters * int(max_grow_per_event), budget_left)
        layer_count = 0

        # Grow lower-rank experts first. Ties are broken by expert id for determinism.
        candidates = []
        for expert_idx in range(num_clusters):
            r = int(moe.active_rank[expert_idx].item())
            if r < rank_max:
                candidates.append((r, expert_idx))
        candidates.sort(key=lambda x: (x[0], x[1]))

        for _, expert_idx in candidates:
            if Q <= 0:
                break
            r = int(moe.active_rank[expert_idx].item())
            if r >= rank_max:
                continue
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
        "growth_strategy": "uniform",
        "layer_grown_mean": float(np.mean(layer_grown)) if layer_grown else 0.0,
    }


def _aggregate_router_states(global_model, client_results: Dict[int, dict], device: str) -> None:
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


def aggregate_resdr_svd_ablation(
    global_model: FedLEASEResidualModel,
    client_results: Dict[int, dict],
    client_clusters: Dict[int, int],
    num_clusters: int,
    client_domains_map: Dict[int, int],
    device: str,
    rank_target: int,
    rank_max: int,
    rnd: int,
    num_rounds: int,
    variant: str,
    grow_interval: int,
    warmup_rounds: int,
    stop_rounds: int,
    max_grow_per_event: int,
) -> dict:
    """SVD aggregation with score-driven or uniform rank growth."""
    score_states = _aggregate_residual_score_states(client_results, client_clusters, num_clusters)

    if variant == "uniform_growth":
        rank_stats = _server_grow_uniform_ranks(
            global_model,
            num_clusters=num_clusters,
            rank_target=rank_target,
            rank_max=rank_max,
            rnd=rnd,
            num_rounds=num_rounds,
            grow_interval=grow_interval,
            warmup_rounds=warmup_rounds,
            stop_rounds=stop_rounds,
            max_grow_per_event=max_grow_per_event,
        )
    else:
        rank_stats = _server_grow_residual_ranks(
            global_model,
            score_states,
            num_clusters=num_clusters,
            rank_target=rank_target,
            rank_max=rank_max,
            rnd=rnd,
            num_rounds=num_rounds,
            grow_interval=grow_interval,
            warmup_rounds=warmup_rounds,
            stop_rounds=stop_rounds,
            max_grow_per_event=max_grow_per_event,
        )
        rank_stats["growth_strategy"] = "score_driven"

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
            svd_states[key] = {
                "A_weight": a_new,
                "B_weight": b_new,
                "rank": r_cons,
            }
            consensus_ranks.append(r_cons)

        global_model.load_cluster_from_svd(cluster_id, svd_states)

    _aggregate_router_states(global_model, client_results, device)
    aggregate_domain_heads(
        global_model.domain_heads,
        {cid: r["head_states"] for cid, r in client_results.items()},
        client_domains_map,
        device,
    )

    scores = [float(v.get("score", 0.0)) for v in score_states.values()]
    usages = [float(v.get("usage", 0.0)) for v in score_states.values()]
    residuals = [float(v.get("residual", 0.0)) for v in score_states.values()]
    confidences = [float(v.get("confidence", 0.0)) for v in score_states.values()]

    rank_stats.update(
        {
            "variant": variant,
            "avg_consensus_rank": float(np.mean(consensus_ranks)) if consensus_ranks else 0.0,
            "score_mean": float(np.mean(scores)) if scores else 0.0,
            "score_max": float(np.max(scores)) if scores else 0.0,
            "usage_mean": float(np.mean(usages)) if usages else 0.0,
            "residual_mean": float(np.mean(residuals)) if residuals else 0.0,
            "confidence_mean": float(np.mean(confidences)) if confidences else 0.0,
        }
    )
    return rank_stats


def run_resdr_ablation_variant(
    variant: str,
    base_model,
    client_ids: List[int],
    client_datasets: Dict[int, object],
    client_test_data: Dict[int, dict],
    client_clusters: Dict[int, int],
    client_domains_map: Dict[int, int],
    num_clusters: int,
    domain_heads_config: Dict[int, int],
    args,
    device: str,
    use_amp: bool,
) -> dict:
    print("\n" + "=" * 72)
    print(f">>> Ablation: {variant}")
    print("=" * 72)

    global_model = FedLEASEResidualModel(
        copy.deepcopy(base_model),
        num_clusters,
        rank_init=args.rank_init,
        rank_target=args.rank,
        rank_max=args.rank_max,
        top_k=args.top_k,
        router_hidden=args.router_hidden,
        residual_mode=args.residual_mode,
        domain_heads_config=domain_heads_config,
    ).to(device)

    rounds = []
    t0 = time.time()

    for rnd in range(args.num_rounds):
        round_start = time.time()
        client_results = {}

        for cid in client_ids:
            local = copy.deepcopy(global_model)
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
                    gamma=args.res_gamma,
                    min_count=args.res_min_count,
                ),
                "router_states": local.get_router_states(),
                "head_states": local.domain_heads.get_states_by_domain(),
                "data_size": len(client_datasets[cid]),
            }
            del local
            if device == "cuda":
                torch.cuda.empty_cache()

        _rewrite_score_states_for_ablation(client_results, variant, gamma=args.res_gamma)

        rank_stats = aggregate_resdr_svd_ablation(
            global_model,
            client_results,
            client_clusters,
            num_clusters,
            client_domains_map,
            device,
            rank_target=args.rank,
            rank_max=args.rank_max,
            rnd=rnd,
            num_rounds=args.num_rounds,
            variant=variant,
            grow_interval=args.grow_round_interval,
            warmup_rounds=args.grow_warmup_rounds,
            stop_rounds=args.grow_stop_rounds,
            max_grow_per_event=args.max_grow_per_event,
        )

        accs = {}
        for cid in client_ids:
            eval_model = copy.deepcopy(global_model)
            eval_model.register_expert(client_clusters[cid])
            accs[cid] = evaluate(
                eval_model,
                client_test_data[cid],
                device,
                client_domains_map[cid],
                use_amp,
            )
            del eval_model
            if device == "cuda":
                torch.cuda.empty_cache()

        avg_acc = float(np.mean(list(accs.values())))
        worst_acc = float(min(accs.values()))
        rounds.append(
            {
                "global": avg_acc,
                "worst": worst_acc,
                "per_client": accs,
                "rank_stats": rank_stats,
            }
        )

        if rnd % args.print_every == 0 or rnd == args.num_rounds - 1:
            print(
                f"  R{rnd:3d} | Avg: {avg_acc:.4f} | Worst: {worst_acc:.4f} | "
                f"AvgRank: {rank_stats['avg_active_rank']:.2f} | "
                f"Min/MaxR: {rank_stats['min_active_rank']}/{rank_stats['max_active_rank']} | "
                f"Gini: {rank_stats['rank_gini']:.2f} | "
                f"Grown: {rank_stats['grown']} | "
                f"ScoreMax: {rank_stats['score_max']:.2e} | "
                f"{time.time() - round_start:.1f}s"
            )

        del client_results
        if device == "cuda":
            torch.cuda.empty_cache()

    total_time = time.time() - t0
    best = max(r["global"] for r in rounds)
    final = rounds[-1]["global"]
    worst_final = rounds[-1]["worst"]
    final_rank_stats = rounds[-1]["rank_stats"]

    print(
        f"  [{variant}] Best: {best:.4f} | Final: {final:.4f} | "
        f"Worst: {worst_final:.4f} | "
        f"FinalRank: {final_rank_stats['avg_active_rank']:.2f} | "
        f"Gini: {final_rank_stats['rank_gini']:.2f} | "
        f"Time: {total_time:.0f}s"
    )

    return {
        "rounds": rounds,
        "time": total_time,
        "summary": {
            "best": best,
            "final": final,
            "worst_final": worst_final,
            "final_avg_rank": final_rank_stats.get("avg_active_rank", 0.0),
            "final_min_rank": final_rank_stats.get("min_active_rank", 0),
            "final_max_rank": final_rank_stats.get("max_active_rank", 0),
            "final_rank_gini": final_rank_stats.get("rank_gini", 0.0),
        },
    }


def _parse_variants(raw: str) -> List[str]:
    variants = [x.strip() for x in raw.split(",") if x.strip()]
    bad = [x for x in variants if x not in ABLATION_VARIANTS]
    if bad:
        raise ValueError(f"Unknown variants: {bad}. Valid variants: {ABLATION_VARIANTS}")
    return variants


def main(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"BF16: {torch.cuda.is_bf16_supported()}")
    print(f"Config: {vars(args)}")

    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(
        args.samples_per_client,
        args.seed,
    )

    _sanitize_hf_endpoint_envs()

    print("\n=== Loading tokenizer/model ===")
    from transformers import RobertaModel, RobertaTokenizer

    tokenizer = RobertaTokenizer.from_pretrained(args.model_name_or_path)
    print("Tokenizing...")
    client_datasets = tokenize_to_datasets(client_data_raw, tokenizer, args.max_length)
    tokenized_test = tokenize_data_flat(test_data_raw, tokenizer, args.max_length)

    client_ids = sorted(client_datasets.keys())
    client_domains_map = {cid: client_domains[cid] for cid in client_ids}
    client_test_data = {cid: tokenized_test[client_domains_map[cid]] for cid in client_ids}
    domain_heads_config = {d: t["num_labels"] for d, t in tasks.items()}

    # Keep the same domain-based clustering as fair_comparison_resdr_factor_avg.py.
    domains = sorted(set(client_domains_map.values()))
    domain_to_cluster = {d: i for i, d in enumerate(domains)}
    client_clusters = {cid: domain_to_cluster[client_domains_map[cid]] for cid in client_ids}
    num_clusters = len(domain_to_cluster)

    print(f"Domain heads config: {domain_heads_config}")
    print(f"Client clusters (domain-based): {client_clusters}")
    print(f"Number of clusters/experts: {num_clusters}")

    base = RobertaModel.from_pretrained(args.model_name_or_path)
    variants = _parse_variants(args.ablation_variants)

    all_results = {
        "ablation_config": vars(args),
        "client_clusters": client_clusters,
        "variants": {},
    }

    for variant in variants:
        all_results["variants"][variant] = run_resdr_ablation_variant(
            variant,
            base,
            client_ids,
            client_datasets,
            client_test_data,
            client_clusters,
            client_domains_map,
            num_clusters,
            domain_heads_config,
            args,
            device,
            use_amp,
        )

    print("\n" + "=" * 84)
    print("ABLATION SUMMARY")
    print("=" * 84)
    print(
        f"  {'Variant':<18} {'Best':>7} {'Final':>7} {'Worst':>7} "
        f"{'AvgR':>6} {'MinR':>5} {'MaxR':>5} {'Gini':>6} {'Time':>7}"
    )
    print("  " + "-" * 82)
    for variant in variants:
        res = all_results["variants"][variant]
        s = res["summary"]
        print(
            f"  {variant:<18} {s['best']:>7.4f} {s['final']:>7.4f} {s['worst_final']:>7.4f} "
            f"{s['final_avg_rank']:>6.2f} {s['final_min_rank']:>5} {s['final_max_rank']:>5} "
            f"{s['final_rank_gini']:>6.2f} {res['time']:>6.0f}s"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.output_dir, f"resdr_ablation_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=3)
    parser.add_argument("--samples_per_client", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--rank_init", type=int, default=4)
    parser.add_argument("--rank_max", type=int, default=16)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--router_hidden", type=int, default=64)
    parser.add_argument("--res_beta", type=float, default=0.9)
    parser.add_argument("--res_gamma", type=float, default=1.2)
    parser.add_argument("--res_min_count", type=float, default=32.0)
    parser.add_argument("--residual_mode", type=str, default="frob", choices=["frob", "spectral"])
    parser.add_argument("--grow_round_interval", type=int, default=1)
    parser.add_argument("--grow_warmup_rounds", type=int, default=1)
    parser.add_argument("--grow_stop_rounds", type=int, default=2)
    parser.add_argument("--max_grow_per_event", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--model_name_or_path", type=str, default="roberta-base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print_every", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument(
        "--ablation_variants",
        type=str,
        default="full,usage_only,residual_only,no_confidence,no_rank_penalty,uniform_growth",
        help=f"Comma-separated subset of {ABLATION_VARIANTS}",
    )
    parser.add_argument("--log_file", type=str, default="./log_resdr_ablation")
    return parser


if __name__ == "__main__":
    parser = build_parser()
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
