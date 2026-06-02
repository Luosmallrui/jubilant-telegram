"""
==========================================================================
OPTIMIZED REAL DATA VALIDATION — A800 80G
==========================================================================

Optimizations vs original:
1. BMM-based MoE routing: einsum replaces nested Python loops over experts
   - But only computes ALL experts (not sparse top-k) since M=4 is small
   - Net win: fewer CUDA kernel launches, better GPU utilization
2. DataLoader + Dynamic Padding: pad to batch-max, not global max_length
   - Biggest win on SST-2 (avg ~20 tokens vs 128 padding)
3. BF16 autocast (NO GradScaler — BF16 has same exponent range as FP32)
4. Minor: zero_grad(set_to_none=True), pin_memory, non_blocking transfers
5. Extract client results immediately after training, del model to free VRAM

NOT done (and why):
- Multi-process client training: single GPU can't hold 8 models simultaneously
- Replacing deepcopy: MoE layers replace RoBERTa's attention projections
  in-place, so you can't just create a fresh model + load_state_dict.
  deepcopy is unavoidable here. We mitigate by del'ing immediately after.

==========================================================================
"""

import argparse
import os
import copy
import json
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader


# ============================================================
# DataLoader + Dynamic Padding
# ============================================================

class GLUEDataset(Dataset):
    """Stores token ids stripped of padding. Padding happens at collate time."""

    def __init__(self, input_ids, attention_mask, labels, num_labels,
                 domain=None, task_name=None):
        self.samples = []
        for i in range(input_ids.size(0)):
            length = int(attention_mask[i].sum().item())
            self.samples.append({
                'input_ids': input_ids[i, :length].clone(),
                'attention_mask': attention_mask[i, :length].clone(),
                'label': labels[i].item(),
            })
        self.num_labels = num_labels
        self.domain = domain
        self.task_name = task_name

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def dynamic_collate_fn(batch):
    """Pad to the max length within this batch only."""
    max_len = max(s['input_ids'].size(0) for s in batch)
    # RoBERTa uses pad_token_id=1, but 0 works for input_ids since attention_mask handles it
    input_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    labels = torch.tensor([s['label'] for s in batch], dtype=torch.long)

    for i, s in enumerate(batch):
        length = s['input_ids'].size(0)
        input_ids[i, :length] = s['input_ids']
        attention_mask[i, :length] = s['attention_mask']

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
    }


# ============================================================
# Dataset Setup (unchanged logic, dual output format)
# ============================================================

def setup_datasets(samples_per_client=500, seed=42):
    """Load 4 GLUE tasks and partition across 8 clients."""
    from datasets import load_from_disk
    import os

    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    rng = np.random.RandomState(seed)

    tasks = {
        0: {'name': 'sst2', 'dataset': 'glue', 'config': 'sst2',
            'text_key': 'sentence', 'text_key2': None, 'num_labels': 2,
            'val_split': 'validation'},
        1: {'name': 'mnli', 'dataset': 'glue', 'config': 'mnli',
            'text_key': 'premise', 'text_key2': 'hypothesis', 'num_labels': 3,
            'val_split': 'validation_matched'},
        2: {'name': 'qqp', 'dataset': 'glue', 'config': 'qqp',
            'text_key': 'question1', 'text_key2': 'question2', 'num_labels': 2,
            'val_split': 'validation'},
        3: {'name': 'qnli', 'dataset': 'glue', 'config': 'qnli',
            'text_key': 'question', 'text_key2': 'sentence', 'num_labels': 2,
            'val_split': 'validation'},
    }

    client_data = {}
    client_domains = {}
    test_data = {}

    for domain_id, task_info in tasks.items():
        print(f"Loading {task_info['name']}...")
        task_dir = os.path.join(DATA_DIR, task_info['name'])
        ds_train = load_from_disk(os.path.join(task_dir, 'train'))
        ds_val = load_from_disk(os.path.join(task_dir, task_info['val_split']))

        indices = rng.permutation(len(ds_train))

        for i, client_id in enumerate([domain_id, domain_id + 4]):
            start = i * samples_per_client
            end = start + samples_per_client
            selected = indices[start:end].tolist()
            subset = ds_train.select(selected)
            client_data[client_id] = {
                'data': subset, 'task': task_info, 'domain': domain_id,
            }
            client_domains[client_id] = domain_id
            print(f"  Client {client_id}: {task_info['name']}, {len(subset)} train samples")

        val_indices = rng.permutation(len(ds_val))[:min(500, len(ds_val))].tolist()
        test_data[domain_id] = {
            'data': ds_val.select(val_indices), 'task': task_info, 'domain': domain_id,
        }
        print(f"  {task_info['name']} val: {len(test_data[domain_id]['data'])} samples")

    return client_data, client_domains, tasks, test_data



def _tokenize_raw(data_dict, tokenizer, max_length):
    """Shared tokenization logic — returns (input_ids, attention_mask, labels, meta)."""
    results = {}
    for client_id, info in data_dict.items():
        task = info['task']
        data = info['data']
        texts = []
        for item in data:
            if task['text_key2']:
                text = item[task['text_key']] + ' [SEP] ' + item[task['text_key2']]
            else:
                text = item[task['text_key']]
            texts.append(text)
        labels = [item['label'] for item in data]
        encoded = tokenizer(
            texts, padding='max_length', truncation=True,
            max_length=max_length, return_tensors='pt'
        )
        results[client_id] = {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
            'labels': torch.tensor(labels, dtype=torch.long),
            'num_labels': task['num_labels'],
            'domain': info.get('domain'),
            'task_name': task['name'],
        }
    return results


def tokenize_to_datasets(client_data, tokenizer, max_length=128):
    """Return GLUEDataset objects for DataLoader training."""
    raw = _tokenize_raw(client_data, tokenizer, max_length)
    datasets = {}
    for cid, r in raw.items():
        datasets[cid] = GLUEDataset(
            r['input_ids'], r['attention_mask'], r['labels'],
            r['num_labels'], r.get('domain'), r.get('task_name'),
        )
    return datasets


def tokenize_data_flat(client_data, tokenizer, max_length=128):
    """Return flat tensors (for eval and expert-usage computation)."""
    return _tokenize_raw(client_data, tokenizer, max_length)


# ============================================================
# BMM-based MoE LoRA
# ============================================================

class LoRALayer(nn.Module):
    """Single LoRA adapter."""

    def __init__(self, in_features, out_features, rank=8):
        super().__init__()
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight)
        nn.init.zeros_(self.B.weight)
        self.scale = 8.0 / rank

    def forward(self, x):
        return self.B(self.A(x)) * self.scale


class MoELoRALayerBMM(nn.Module):
    """
    BMM-based MoE LoRA — replaces the nested Python loop with einsum.

    With M=4 experts this computes ALL expert outputs then gathers top-k.
    The extra compute (4x vs 2x for top_k=2) is vastly outweighed by
    eliminating M*K small CUDA kernel launches per layer per step.

    Memory cost per layer: [M, B*S, O] intermediate tensor.
    For M=4, B=32, S=128, O=768: 4*32*128*768*2bytes(bf16) = 24MB.
    Across 24 MoE layers: ~576MB — fine for A800 80G.
    """

    def __init__(self, original_linear, num_experts=4, rank=8, top_k=2):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.num_experts = num_experts
        self.rank = rank
        self.top_k = top_k
        self.scale = 8.0 / rank

        # Stacked expert weights: [M, R, D] and [M, O, R]
        self.A_weight = nn.Parameter(torch.empty(num_experts, rank, self.in_features))
        self.B_weight = nn.Parameter(torch.empty(num_experts, self.out_features, rank))

        for m in range(num_experts):
            nn.init.kaiming_uniform_(self.A_weight.data[m])
        nn.init.zeros_(self.B_weight.data)

        self.router = nn.Sequential(
            nn.Linear(self.in_features, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts),
        )

    def forward(self, x):
        base_out = self.original(x)

        has_seq = (x.dim() == 3)
        if has_seq:
            B, S, D = x.shape
            route_input = x.mean(dim=1)  # [B, D]
        else:
            B = x.shape[0]
            S = 1
            D = x.shape[-1]
            route_input = x

        # --- Router ---
        logits = self.router(route_input)  # [B, M]
        if self.training:
            logits = logits + torch.randn_like(logits) * 0.1

        self._last_router_logits = logits

        probs = torch.softmax(logits, dim=-1)  # [B, M]
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)  # [B, K]
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-8)  # [B, K]

        self._last_topk_idx = topk_idx.detach()

        # --- Compute all expert outputs via einsum ---
        if has_seq:
            x_flat = x.reshape(B * S, D)
        else:
            x_flat = x

        # A projection: [M, R, D] @ [N, D]^T -> [M, N, R]
        hidden = torch.einsum('mrd,nd->mnr', self.A_weight, x_flat)
        # B projection: [M, O, R] @ [M, N, R]^T -> [M, N, O]
        expert_outs = torch.einsum('mor,mnr->mno', self.B_weight, hidden) * self.scale

        # Reshape: [M, N, O] -> [B, M, S, O] or [B, M, O]
        if has_seq:
            expert_outs = expert_outs.view(self.num_experts, B, S, self.out_features)
            expert_outs = expert_outs.permute(1, 0, 2, 3)  # [B, M, S, O]
            # Gather top-k
            idx_exp = topk_idx[:, :, None, None].expand(-1, -1, S, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)  # [B, K, S, O]
            w = topk_w[:, :, None, None]  # [B, K, 1, 1]
        else:
            expert_outs = expert_outs.permute(1, 0, 2)  # [B, M, O]
            idx_exp = topk_idx[:, :, None].expand(-1, -1, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)  # [B, K, O]
            w = topk_w[:, :, None]  # [B, K, 1]

        moe_out = (selected * w).sum(dim=1)
        return base_out + moe_out

    def get_expert_lora_states(self, expert_idx):
        return {
            'A_weight': self.A_weight.data[expert_idx].clone(),
            'B_weight': self.B_weight.data[expert_idx].clone(),
        }

    def set_expert_lora_states(self, expert_idx, state):
        self.A_weight.data[expert_idx].copy_(state['A_weight'])
        self.B_weight.data[expert_idx].copy_(state['B_weight'])


class MoEClassifier(nn.Module):
    """Frozen RoBERTa + BMM-based MoE LoRA + task head."""

    def __init__(self, base_model, num_experts=4, rank=8, top_k=2, max_num_labels=3):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)

        self.num_experts = num_experts
        self.moe_layers = nn.ModuleList()

        for layer in self.base.encoder.layer:
            q_moe = MoELoRALayerBMM(layer.attention.self.query, num_experts, rank, top_k)
            v_moe = MoELoRALayerBMM(layer.attention.self.value, num_experts, rank, top_k)
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        hidden_size = base_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, max_num_labels)

    def forward(self, input_ids, attention_mask, num_labels=None):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled)
        if num_labels is not None and num_labels < logits.size(-1):
            logits = logits[:, :num_labels]
        return logits

    def get_router_logits(self):
        return [moe._last_router_logits for moe in self.moe_layers
                if hasattr(moe, '_last_router_logits')]

    def get_expert_usage(self):
        counts = torch.zeros(self.num_experts)
        for moe in self.moe_layers:
            if hasattr(moe, '_last_topk_idx'):
                for m in range(self.num_experts):
                    counts[m] += (moe._last_topk_idx == m).sum().item()
        return counts

    def get_trainable_params(self):
        params = []
        for moe in self.moe_layers:
            params.append(moe.A_weight)
            params.append(moe.B_weight)
            params.extend(moe.router.parameters())
        params.extend(self.classifier.parameters())
        return params

    def get_expert_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            for m in range(self.num_experts):
                states[f"layer_{i}_expert_{m}"] = moe.get_expert_lora_states(m)
        return states

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {
                k: v.clone() for k, v in moe.router.state_dict().items()
            }
        return states

    def load_expert_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            for m in range(self.num_experts):
                key = f"layer_{i}_expert_{m}"
                if key in states:
                    moe.set_expert_lora_states(m, states[key])

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.load_state_dict(states[key])


# ============================================================
# Single LoRA baseline
# ============================================================

class SingleLoRAClassifier(nn.Module):
    """Frozen RoBERTa + single LoRA on query/value + task head."""

    def __init__(self, base_model, rank=16, max_num_labels=3):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)

        self.lora_layers = nn.ModuleList()
        for layer in self.base.encoder.layer:
            q_lora = LoRALayer(
                layer.attention.self.query.in_features,
                layer.attention.self.query.out_features, rank
            )
            v_lora = LoRALayer(
                layer.attention.self.value.in_features,
                layer.attention.self.value.out_features, rank
            )
            self.lora_layers.extend([q_lora, v_lora])

            layer.attention.self._orig_query = layer.attention.self.query
            layer.attention.self._orig_value = layer.attention.self.value
            layer.attention.self._q_lora = q_lora
            layer.attention.self._v_lora = v_lora

        hidden_size = base_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, max_num_labels)
        self._patch_attention()

    def _patch_attention(self):
        for layer in self.base.encoder.layer:
            attn = layer.attention.self
            orig_q = attn._orig_query
            orig_v = attn._orig_value
            q_lora = attn._q_lora
            v_lora = attn._v_lora

            class LoRALinear(nn.Module):
                def __init__(self, orig, lora):
                    super().__init__()
                    self.orig = orig
                    self.lora = lora
                    self.orig.requires_grad_(False)
                    self.in_features = orig.in_features
                    self.out_features = orig.out_features

                def forward(self, x):
                    return self.orig(x) + self.lora(x)

            attn.query = LoRALinear(orig_q, q_lora)
            attn.value = LoRALinear(orig_v, v_lora)

    def forward(self, input_ids, attention_mask, num_labels=None):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled)
        if num_labels is not None and num_labels < logits.size(-1):
            logits = logits[:, :num_labels]
        return logits

    def get_trainable_params(self):
        return list(self.lora_layers.parameters()) + list(self.classifier.parameters())


# ============================================================
# FedLEASE baseline (BMM version)
# ============================================================

class FedLEASEMoELayer(nn.Module):
    """MoE LoRA layer for FedLEASE with BMM and per-expert gradient masking."""

    def __init__(self, original_linear, num_experts, rank=8, top_k=2):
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

        self.router = nn.Linear(self.in_features, num_experts, bias=False)
        self.assigned_expert = 0
        # Gradient hook handles to remove later
        self._hooks = []

    def register_expert(self, cluster_id):
        """Freeze all experts except assigned one via gradient hooks."""
        self.assigned_expert = cluster_id
        # Remove old hooks
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        # Register hooks that zero out gradients for non-assigned experts
        def make_hook(assigned):
            def hook(grad):
                mask = torch.zeros_like(grad)
                mask[assigned] = 1.0
                return grad * mask
            return hook

        self._hooks.append(
            self.A_weight.register_hook(make_hook(cluster_id))
        )
        self._hooks.append(
            self.B_weight.register_hook(make_hook(cluster_id))
        )

    def forward(self, x):
        base_out = self.original(x)

        has_seq = (x.dim() == 3)
        if has_seq:
            B, S, D = x.shape
            route_input = x.mean(dim=1)
        else:
            B = x.shape[0]
            S = 1
            D = x.shape[-1]
            route_input = x

        logits = self.router(route_input)
        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, min(self.top_k, self.num_experts), dim=-1)
        topk_w = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-8)

        if has_seq:
            x_flat = x.reshape(B * S, D)
        else:
            x_flat = x

        hidden = torch.einsum('mrd,nd->mnr', self.A_weight, x_flat)
        expert_outs = torch.einsum('mor,mnr->mno', self.B_weight, hidden) * self.scale

        if has_seq:
            expert_outs = expert_outs.view(self.num_experts, B, S, self.out_features)
            expert_outs = expert_outs.permute(1, 0, 2, 3)
            idx_exp = topk_idx[:, :, None, None].expand(-1, -1, S, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None, None]
        else:
            expert_outs = expert_outs.permute(1, 0, 2)
            idx_exp = topk_idx[:, :, None].expand(-1, -1, self.out_features)
            selected = torch.gather(expert_outs, 1, idx_exp)
            w = topk_w[:, :, None]

        moe_out = (selected * w).sum(dim=1)
        return base_out + moe_out


class FedLEASEClassifier(nn.Module):
    """FedLEASE: frozen RoBERTa + cluster-assigned MoE LoRA experts."""

    def __init__(self, base_model, num_experts, rank=8, top_k=2, max_num_labels=3):
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)
        self.num_experts = num_experts
        self.moe_layers = nn.ModuleList()

        for layer in self.base.encoder.layer:
            q_moe = FedLEASEMoELayer(layer.attention.self.query, num_experts, rank, top_k)
            v_moe = FedLEASEMoELayer(layer.attention.self.value, num_experts, rank, top_k)
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        hidden_size = base_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, max_num_labels)

    def register_expert(self, cluster_id):
        for moe in self.moe_layers:
            moe.register_expert(cluster_id)

    def forward(self, input_ids, attention_mask, num_labels=None):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled)
        if num_labels is not None and num_labels < logits.size(-1):
            logits = logits[:, :num_labels]
        return logits

    def get_trainable_params(self):
        params = []
        for moe in self.moe_layers:
            params.append(moe.A_weight)
            params.append(moe.B_weight)
            params.append(moe.router.weight)
        params.extend(self.classifier.parameters())
        return params  # Gradient hooks handle freezing

    def get_cluster_expert_states(self, cluster_id):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_expert_{cluster_id}"] = {
                'A_weight': moe.A_weight.data[cluster_id].clone(),
                'B_weight': moe.B_weight.data[cluster_id].clone(),
            }
        return states

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {'weight': moe.router.weight.data.clone()}
        return states

    def load_expert_states_for_cluster(self, cluster_id, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            if key in states:
                moe.A_weight.data[cluster_id].copy_(states[key]['A_weight'])
                moe.B_weight.data[cluster_id].copy_(states[key]['B_weight'])

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.weight.data.copy_(states[key]['weight'])


class FedLEASEAdaptiveMoELayer(nn.Module):
    """Adaptive-rank MoE LoRA with learnable gates per rank-1 component."""

    def __init__(self, original_linear, num_experts, rank_max=16, top_k=2,
                 gate_temp=1.0, gate_threshold=0.5):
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

        self.router = nn.Linear(self.in_features, num_experts, bias=False)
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

        has_seq = (x.dim() == 3)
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

        gate = self._gates()  # [M, R]
        hidden = torch.einsum('mrd,nd->mnr', self.A_weight, x_flat)
        hidden = hidden * gate[:, None, :]
        expert_outs = torch.einsum('mor,mnr->mno', self.B_weight, hidden) * self.scale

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


class FedLEASEAdaptiveClassifier(nn.Module):
    """FedLEASE variant with adaptive-rank LoRA and SVD-ready update extraction."""

    def __init__(self, base_model, num_experts, rank_max=16, top_k=2,
                 max_num_labels=3, gate_temp=1.0, gate_threshold=0.5):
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
                gate_temp=gate_temp,
                gate_threshold=gate_threshold,
            )
            v_moe = FedLEASEAdaptiveMoELayer(
                layer.attention.self.value,
                num_experts,
                rank_max=rank_max,
                top_k=top_k,
                gate_temp=gate_temp,
                gate_threshold=gate_threshold,
            )
            layer.attention.self.query = q_moe
            layer.attention.self.value = v_moe
            self.moe_layers.extend([q_moe, v_moe])

        hidden_size = base_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, max_num_labels)

    def register_expert(self, cluster_id):
        for moe in self.moe_layers:
            moe.register_expert(cluster_id)

    def forward(self, input_ids, attention_mask, num_labels=None):
        outputs = self.base(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(pooled)
        if num_labels is not None and num_labels < logits.size(-1):
            logits = logits[:, :num_labels]
        return logits

    def get_trainable_params(self):
        params = []
        for moe in self.moe_layers:
            params.append(moe.A_weight)
            params.append(moe.B_weight)
            params.append(moe.gate_logit)
            params.append(moe.router.weight)
        params.extend(self.classifier.parameters())
        return params

    def get_gate_penalty(self):
        loss = torch.tensor(0.0, device=self.classifier.weight.device)
        for moe in self.moe_layers:
            loss = loss + torch.sigmoid(moe.gate_logit).mean()
        return loss / max(len(self.moe_layers), 1)

    def get_cluster_update_payload(self, cluster_id):
        payload = {}
        for i, moe in enumerate(self.moe_layers):
            delta_w, eff_rank = moe.get_expert_delta(cluster_id)
            payload[f"layer_{i}_expert_{cluster_id}"] = {
                'delta_w': delta_w,
                'eff_rank': eff_rank,
            }
        return payload

    def load_cluster_from_svd(self, cluster_id, states, on_logit=6.0, off_logit=-6.0):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_expert_{cluster_id}"
            if key not in states:
                continue

            st = states[key]
            rank = int(st['rank'])
            rank = max(0, min(rank, moe.rank_max))

            moe.A_weight.data[cluster_id].zero_()
            moe.B_weight.data[cluster_id].zero_()
            if rank > 0:
                moe.A_weight.data[cluster_id, :rank].copy_(st['A_weight'])
                moe.B_weight.data[cluster_id, :, :rank].copy_(st['B_weight'])

            moe.gate_logit.data[cluster_id].fill_(off_logit)
            if rank > 0:
                moe.gate_logit.data[cluster_id, :rank].fill_(on_logit)

    def get_router_states(self):
        states = {}
        for i, moe in enumerate(self.moe_layers):
            states[f"layer_{i}_router"] = {'weight': moe.router.weight.data.clone()}
        return states

    def load_router_states(self, states):
        for i, moe in enumerate(self.moe_layers):
            key = f"layer_{i}_router"
            if key in states:
                moe.router.weight.data.copy_(states[key]['weight'])


# ============================================================
# Training with BF16 (no GradScaler)
# ============================================================

def _get_amp_ctx(device, use_amp):
    """Return the right autocast context. BF16 on A800, no GradScaler needed."""
    if use_amp and device == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type='cuda', dtype=dtype)
    else:
        import contextlib
        return contextlib.nullcontext()


def _needs_grad_scaler(use_amp):
    """GradScaler is only needed for FP16, not BF16."""
    if use_amp and torch.cuda.is_available():
        return not torch.cuda.is_bf16_supported()  # Only if falling back to FP16
    return False


def train_one_round(model, dataset_or_data, lr, epochs, device, is_moe=True,
                    batch_size=32, lambda_lb=0.05, global_params=None, mu=0.01,
                    use_amp=True):
    """
    Train on client's local data.
    - BF16 autocast (no GradScaler since BF16 has full exponent range)
    - DataLoader with dynamic padding if dataset_or_data is a GLUEDataset
    - Falls back to flat-tensor indexing otherwise
    """
    model.train()
    model.to(device)

    use_scaler = _needs_grad_scaler(use_amp)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler) if use_scaler else None

    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    num_experts = model.num_experts if is_moe else 0

    def _step(input_ids, attn_mask, labels, num_labels):
        optimizer.zero_grad(set_to_none=True)
        with _get_amp_ctx(device, use_amp):
            logits = model(input_ids, attn_mask, num_labels=num_labels)
            loss = criterion(logits, labels)
            if is_moe:
                loss = loss + _compute_lb_loss(model, num_experts, lambda_lb, device)
            if global_params is not None and mu > 0:
                loss = loss + _compute_prox_loss(model, global_params, mu, device)

        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

    if isinstance(dataset_or_data, GLUEDataset):
        num_labels = dataset_or_data.num_labels
        # num_workers=0: with only 500 samples / ~16 batches, worker spawn
        # overhead exceeds data loading time. Also avoids CUDA-in-fork issues.
        loader = DataLoader(
            dataset_or_data, batch_size=batch_size, shuffle=True,
            collate_fn=dynamic_collate_fn, num_workers=0, pin_memory=True,
        )
        for epoch in range(epochs):
            for batch in loader:
                _step(
                    batch['input_ids'].to(device, non_blocking=True),
                    batch['attention_mask'].to(device, non_blocking=True),
                    batch['labels'].to(device, non_blocking=True),
                    num_labels,
                )
    else:
        data = dataset_or_data
        input_ids = data['input_ids'].to(device)
        attn_mask = data['attention_mask'].to(device)
        labels = data['labels'].to(device)
        num_labels = data['num_labels']
        n = input_ids.size(0)
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = perm[start:end]
                _step(input_ids[idx], attn_mask[idx], labels[idx], num_labels)


def train_one_round_fedlease(model, dataset_or_data, lr, epochs, device,
                              batch_size=32, use_amp=True):
    """Train FedLEASE model."""
    model.train()
    model.to(device)

    use_scaler = _needs_grad_scaler(use_amp)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler) if use_scaler else None

    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    def _step(input_ids, attn_mask, labels, num_labels):
        optimizer.zero_grad(set_to_none=True)
        with _get_amp_ctx(device, use_amp):
            logits = model(input_ids, attn_mask, num_labels=num_labels)
            loss = criterion(logits, labels)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

    if isinstance(dataset_or_data, GLUEDataset):
        num_labels = dataset_or_data.num_labels
        loader = DataLoader(
            dataset_or_data, batch_size=batch_size, shuffle=True,
            collate_fn=dynamic_collate_fn, num_workers=0, pin_memory=True,
        )
        for epoch in range(epochs):
            for batch in loader:
                _step(
                    batch['input_ids'].to(device, non_blocking=True),
                    batch['attention_mask'].to(device, non_blocking=True),
                    batch['labels'].to(device, non_blocking=True),
                    num_labels,
                )
    else:
        data = dataset_or_data
        input_ids = data['input_ids'].to(device)
        attn_mask = data['attention_mask'].to(device)
        labels = data['labels'].to(device)
        num_labels = data['num_labels']
        n = input_ids.size(0)
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = perm[start:end]
                _step(input_ids[idx], attn_mask[idx], labels[idx], num_labels)


def train_one_round_fedlease_adaptive(model, dataset_or_data, lr, epochs, device,
                                      batch_size=32, use_amp=True, lambda_gate=1e-4):
    """Train adaptive-rank FedLEASE model with gate sparsity regularization."""
    model.train()
    model.to(device)

    use_scaler = _needs_grad_scaler(use_amp)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler) if use_scaler else None

    params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    def _step(input_ids, attn_mask, labels, num_labels):
        optimizer.zero_grad(set_to_none=True)
        with _get_amp_ctx(device, use_amp):
            logits = model(input_ids, attn_mask, num_labels=num_labels)
            ce_loss = criterion(logits, labels)
            gate_loss = model.get_gate_penalty()
            loss = ce_loss + lambda_gate * gate_loss

        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

    if isinstance(dataset_or_data, GLUEDataset):
        num_labels = dataset_or_data.num_labels
        loader = DataLoader(
            dataset_or_data, batch_size=batch_size, shuffle=True,
            collate_fn=dynamic_collate_fn, num_workers=0, pin_memory=True,
        )
        for epoch in range(epochs):
            for batch in loader:
                _step(
                    batch['input_ids'].to(device, non_blocking=True),
                    batch['attention_mask'].to(device, non_blocking=True),
                    batch['labels'].to(device, non_blocking=True),
                    num_labels,
                )
    else:
        data = dataset_or_data
        input_ids = data['input_ids'].to(device)
        attn_mask = data['attention_mask'].to(device)
        labels = data['labels'].to(device)
        num_labels = data['num_labels']
        n = input_ids.size(0)
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = perm[start:end]
                _step(input_ids[idx], attn_mask[idx], labels[idx], num_labels)


def _compute_lb_loss(model, num_experts, lambda_lb, device):
    """Load balancing loss (unchanged from original)."""
    router_logits_list = model.get_router_logits()
    loss_lb = torch.tensor(0.0, device=device)
    for rl in router_logits_list:
        probs = torch.softmax(rl, dim=-1)
        expert_idx = probs.argmax(dim=-1)
        f = torch.zeros(num_experts, device=device)
        for m in range(num_experts):
            f[m] = (expert_idx == m).float().mean()
        P = probs.mean(dim=0)
        loss_lb = loss_lb + num_experts * (f * P).sum()
        avg_p = probs.mean(dim=0)
        entropy = -(avg_p * torch.log(avg_p + 1e-8)).sum()
        max_ent = np.log(num_experts)
        loss_lb = loss_lb + (max_ent - entropy) / max_ent
    return lambda_lb * loss_lb / max(len(router_logits_list), 1)


def _compute_prox_loss(model, global_params, mu, device):
    """FedProx proximal term (unchanged from original)."""
    loss_prox = torch.tensor(0.0, device=device)
    for (name, local_p), (_, global_p) in zip(
            model.named_parameters(), global_params
    ):
        if local_p.requires_grad:
            loss_prox += ((local_p - global_p.to(device)) ** 2).sum()
    return (mu / 2.0) * loss_prox


def evaluate_model(model, data, device, is_moe=True, use_amp=True):
    model.eval()
    model.to(device)
    input_ids = data['input_ids'].to(device)
    attn_mask = data['attention_mask'].to(device)
    labels = data['labels'].to(device)
    num_labels = data['num_labels']
    with torch.no_grad():
        with _get_amp_ctx(device, use_amp):
            logits = model(input_ids, attn_mask, num_labels=num_labels)
        pred = logits.argmax(-1)
        acc = (pred == labels).float().mean().item()
    return acc


# ============================================================
# Aggregation (operates on extracted dicts, not full models)
# ============================================================

def get_client_expert_usage(model, data, device, num_experts):
    model.eval()
    model.to(device)
    with torch.no_grad():
        input_ids = data['input_ids'].to(device)
        attn_mask = data['attention_mask'].to(device)
        _ = model(input_ids, attn_mask, num_labels=data['num_labels'])
        counts = model.get_expert_usage()
    return counts


def _train_and_extract_moe(global_model, client_datasets, client_data_flat,
                            num_clients, lr, epochs, device, batch_size,
                            lambda_lb, mu, num_experts, use_amp):
    """
    Train all clients sequentially. After each client finishes, extract
    the data needed for aggregation and delete the model to free VRAM.
    """
    global_params = [(n, p.detach().clone()) for n, p in global_model.named_parameters()]

    client_results = []
    for k in range(num_clients):
        local = copy.deepcopy(global_model)

        train_one_round(
            local, client_datasets[k], lr, epochs, device,
            is_moe=True, batch_size=batch_size,
            lambda_lb=lambda_lb, global_params=global_params, mu=mu,
            use_amp=use_amp,
        )

        # Extract everything we need
        expert_states = local.get_expert_states()
        router_states = local.get_router_states()
        cls_state = {k_: v.clone() for k_, v in local.classifier.state_dict().items()}
        usage = get_client_expert_usage(local, client_data_flat[k], device, num_experts)
        data_size = len(client_datasets[k])

        client_results.append({
            'expert_states': expert_states,
            'router_states': router_states,
            'cls_state': cls_state,
            'expert_usage': usage,
            'data_size': data_size,
        })

        del local
        torch.cuda.empty_cache()

    return client_results


def expert_wise_aggregate(global_model, client_results, num_experts, device):
    """Expert-wise aggregation from extracted client results."""
    n_clients = len(client_results)
    client_expert_counts = [r['expert_usage'] for r in client_results]

    all_expert_keys = client_results[0]['expert_states'].keys()
    avg_expert_states = {}

    for key in all_expert_keys:
        expert_idx = int(key.split('_expert_')[-1])
        states, weights = [], []
        for k in range(n_clients):
            usage = client_expert_counts[k][expert_idx].item()
            if usage > 0:
                states.append(client_results[k]['expert_states'][key])
                weights.append(usage)

        if not states:
            avg_expert_states[key] = global_model.get_expert_states()[key]
            continue

        total_w = sum(weights)
        avg = {}
        for pn in states[0]:
            avg[pn] = sum(
                (w / total_w) * s[pn].to(device) for w, s in zip(weights, states)
            )
        avg_expert_states[key] = avg

    global_model.load_expert_states(avg_expert_states)

    # Router: weighted by data size
    total_data = sum(r['data_size'] for r in client_results)
    client_weights = [r['data_size'] / total_data for r in client_results]

    all_router_keys = client_results[0]['router_states'].keys()
    avg_router = {}
    for key in all_router_keys:
        avg = {}
        for pn in client_results[0]['router_states'][key]:
            avg[pn] = sum(
                client_weights[k] * client_results[k]['router_states'][key][pn].to(device)
                for k in range(n_clients)
            )
        avg_router[key] = avg
    global_model.load_router_states(avg_router)

    # Classifier: simple average
    avg_cls = {}
    for key in client_results[0]['cls_state']:
        avg_cls[key] = sum(r['cls_state'][key].to(device) for r in client_results) / n_clients
    global_model.classifier.load_state_dict(avg_cls)

    return client_expert_counts


def naive_fedavg_aggregate(global_model, client_results, device, is_moe=True):
    """FedAvg: simple average of all trainable params."""
    n = len(client_results)

    if is_moe:
        all_expert_keys = client_results[0]['expert_states'].keys()
        avg_es = {}
        for key in all_expert_keys:
            avg = {}
            for pn in client_results[0]['expert_states'][key]:
                avg[pn] = sum(r['expert_states'][key][pn].to(device) for r in client_results) / n
            avg_es[key] = avg
        global_model.load_expert_states(avg_es)

        avg_rs = {}
        for key in client_results[0]['router_states']:
            avg = {}
            for pn in client_results[0]['router_states'][key]:
                avg[pn] = sum(r['router_states'][key][pn].to(device) for r in client_results) / n
            avg_rs[key] = avg
        global_model.load_router_states(avg_rs)

    avg_cls = {}
    for key in client_results[0]['cls_state']:
        avg_cls[key] = sum(r['cls_state'][key].to(device) for r in client_results) / n
    global_model.classifier.load_state_dict(avg_cls)


def naive_fedavg_single_lora(global_model, client_results, device):
    """FedAvg for single LoRA models."""
    n = len(client_results)
    avg_lora = {}
    for key in client_results[0]['lora_state']:
        avg_lora[key] = sum(r['lora_state'][key].to(device) for r in client_results) / n
    global_model.lora_layers.load_state_dict(avg_lora)

    avg_cls = {}
    for key in client_results[0]['cls_state']:
        avg_cls[key] = sum(r['cls_state'][key].to(device) for r in client_results) / n
    global_model.classifier.load_state_dict(avg_cls)


# ============================================================
# FedLEASE helpers
# ============================================================

def fedlease_probe_phase(base_model, tokenized_data, num_clients, lr, epochs,
                         device, rank, max_labels, batch_size, use_amp=True):
    print("  [Probe] Training single LoRA per client...")
    client_B_params = []

    for k in range(num_clients):
        probe_model = SingleLoRAClassifier(
            copy.deepcopy(base_model), rank=rank, max_num_labels=max_labels
        ).to(device)

        train_one_round(probe_model, tokenized_data[k], lr, epochs, device,
                        is_moe=False, batch_size=batch_size, use_amp=use_amp)

        B_flat = []
        for lora_layer in probe_model.lora_layers:
            B_flat.append(lora_layer.B.weight.data.detach().cpu().view(-1))
        client_B_params.append(B_flat)

        del probe_model
        torch.cuda.empty_cache()

    return client_B_params


def fedlease_cluster_clients(client_B_params, max_experts=8):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    n = len(client_B_params)
    num_layers = len(client_B_params[0])

    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist = 0.0
            for l in range(num_layers):
                Bi = client_B_params[i][l]
                Bj = client_B_params[j][l]
                cos_sim = torch.dot(Bi, Bj) / (torch.norm(Bi) * torch.norm(Bj) + 1e-8)
                dist += (1 - cos_sim.item())
            dist_matrix[i, j] = dist / num_layers

    np.fill_diagonal(dist_matrix, 0)

    best_score = -2.0
    best_k = 2
    best_labels = np.zeros(n, dtype=int)

    for k in range(2, min(n, max_experts + 1)):
        clustering = AgglomerativeClustering(
            n_clusters=k, metric='precomputed', linkage='average'
        )
        labels = clustering.fit_predict(dist_matrix)
        score = silhouette_score(dist_matrix, labels, metric='precomputed')
        print(f"    K={k}, Silhouette={score:.4f}")
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    print(f"  [Cluster] Optimal K={best_k} (score={best_score:.4f})")
    for c in range(best_k):
        members = [i for i, l in enumerate(best_labels) if l == c]
        print(f"    Cluster {c}: clients {members}")

    return best_labels.tolist(), best_k


def fedlease_aggregate(global_model, client_results, client_clusters,
                       num_experts, device):
    """FedLEASE: within-cluster expert aggregation."""
    for cluster_id in range(num_experts):
        members = [k for k, c in enumerate(client_clusters) if c == cluster_id]
        if not members:
            continue

        # Average assigned expert across cluster members
        states_list = [client_results[k]['expert_states'] for k in members]
        avg_states = {}
        for key in states_list[0]:
            avg = {}
            for pn in states_list[0][key]:
                avg[pn] = sum(s[key][pn].to(device) for s in states_list) / len(states_list)
            avg_states[key] = avg
        global_model.load_expert_states_for_cluster(cluster_id, avg_states)

    # Router: average within each cluster
    for cluster_id in range(num_experts):
        members = [k for k, c in enumerate(client_clusters) if c == cluster_id]
        if not members:
            continue
        router_list = [client_results[k]['router_states'] for k in members]
        avg_router = {}
        for key in router_list[0]:
            avg = {}
            for pn in router_list[0][key]:
                avg[pn] = sum(s[key][pn].to(device) for s in router_list) / len(router_list)
            avg_router[key] = avg
        global_model.load_router_states(avg_router)

    # Classifier: average all clients
    n = len(client_results)
    avg_cls = {}
    for key in client_results[0]['cls_state']:
        avg_cls[key] = sum(r['cls_state'][key].to(device) for r in client_results) / n
    global_model.classifier.load_state_dict(avg_cls)


def fedlease_ar_svd_aggregate(global_model, client_results, client_clusters,
                              num_experts, device, rank_max,
                              min_consensus_rank=1, on_logit=6.0, off_logit=-6.0):
    """Aggregate in update space, then project back to LoRA by truncated SVD."""
    consensus_ranks = []
    client_eff_ranks = []

    for cluster_id in range(num_experts):
        members = [k for k, c in enumerate(client_clusters) if c == cluster_id]
        if not members:
            continue

        total_data = sum(client_results[k]['data_size'] for k in members)
        if total_data <= 0:
            continue
        member_weights = {
            k: client_results[k]['data_size'] / total_data
            for k in members
        }

        ref_payload = client_results[members[0]]['update_states']
        svd_states = {}

        for key in ref_payload:
            delta_avg = None
            weighted_eff_rank = 0.0

            for k in members:
                payload = client_results[k]['update_states'][key]
                w = member_weights[k]
                delta = payload['delta_w'].to(device)
                delta_avg = delta * w if delta_avg is None else delta_avg + delta * w
                weighted_eff_rank += w * float(payload['eff_rank'])

            if delta_avg is None:
                continue

            max_possible = min(rank_max, delta_avg.size(0), delta_avg.size(1))
            r_cons = int(round(weighted_eff_rank))
            r_cons = max(min_consensus_rank, min(r_cons, max_possible))

            mat = delta_avg.float()
            try:
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            except RuntimeError:
                # Fallback to CPU SVD for numerical robustness on some CUDA builds.
                u, s, vh = torch.linalg.svd(mat.cpu(), full_matrices=False)
                u = u.to(device)
                s = s.to(device)
                vh = vh.to(device)

            s_root = torch.sqrt(torch.clamp(s[:r_cons], min=1e-12))
            b_new = u[:, :r_cons] * s_root.unsqueeze(0)
            a_new = s_root.unsqueeze(1) * vh[:r_cons, :]

            svd_states[key] = {
                'A_weight': a_new,
                'B_weight': b_new,
                'rank': r_cons,
            }
            consensus_ranks.append(r_cons)
            client_eff_ranks.append(weighted_eff_rank)

        global_model.load_cluster_from_svd(
            cluster_id, svd_states, on_logit=on_logit, off_logit=off_logit
        )

    # Router: simple average over all clients.
    n = len(client_results)
    avg_router = {}
    for key in client_results[0]['router_states']:
        avg = {}
        for pn in client_results[0]['router_states'][key]:
            avg[pn] = sum(r['router_states'][key][pn].to(device) for r in client_results) / n
        avg_router[key] = avg
    global_model.load_router_states(avg_router)

    # Classifier: simple average over all clients.
    avg_cls = {}
    for key in client_results[0]['cls_state']:
        avg_cls[key] = sum(r['cls_state'][key].to(device) for r in client_results) / n
    global_model.classifier.load_state_dict(avg_cls)

    avg_consensus = float(np.mean(consensus_ranks)) if consensus_ranks else 0.0
    avg_eff = float(np.mean(client_eff_ranks)) if client_eff_ranks else 0.0
    return {
        'avg_consensus_rank': avg_consensus,
        'avg_client_eff_rank': avg_eff,
    }


# ============================================================
# Main
# ============================================================

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    print(f"Config: {vars(args)}")

    use_amp = (device == 'cuda')

    # 1. Load data
    print("\n=== Loading datasets ===")
    client_data_raw, client_domains, tasks, test_data_raw = setup_datasets(
        args.samples_per_client, args.seed
    )

    # 2. Tokenize
    print("\n=== Loading RoBERTa ===")
    from transformers import RobertaTokenizer, RobertaModel

    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

    print("Tokenizing data...")
    client_datasets = tokenize_to_datasets(client_data_raw, tokenizer, args.max_length)
    tokenized_data = tokenize_data_flat(client_data_raw, tokenizer, args.max_length)
    tokenized_test = tokenize_data_flat(test_data_raw, tokenizer, args.max_length)

    client_test_data = {}
    for client_id in range(8):
        client_test_data[client_id] = tokenized_test[client_domains[client_id]]

    max_labels = max(t['num_labels'] for t in tasks.values())
    results = {}

    # === Method 1: Expert-wise MoE (Ours) ===
    print("\n" + "=" * 60)
    print(">>> [OURS] Expert-wise MoE LoRA (BMM + BF16 + Dynamic Padding)")
    print("=" * 60)

    base = RobertaModel.from_pretrained('roberta-base')
    global_moe = MoEClassifier(
        copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    ).to(device)

    results['ours'] = []
    t0 = time.time()

    for t in range(args.num_rounds):
        round_start = time.time()

        client_results = _train_and_extract_moe(
            global_moe,
            {k: client_datasets[k] for k in range(8)},
            {k: tokenized_data[k] for k in range(8)},
            8, args.lr, args.local_epochs, device, args.batch_size,
            args.lambda_lb, args.mu, args.num_experts, use_amp,
        )

        cec = expert_wise_aggregate(global_moe, client_results, args.num_experts, device)

        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_moe, client_test_data[k], device, use_amp=use_amp)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['ours'].append({'global': global_acc, 'per_client': accs})

        round_time = time.time() - round_start
        if t % 5 == 0 or t == args.num_rounds - 1:
            avg_usage = torch.stack(cec).float().mean(0).numpy().round(0)
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f} | "
                  f"Round: {round_time:.1f}s | Total: {time.time()-t0:.0f}s | "
                  f"Expert usage: {avg_usage}")

        del client_results
        torch.cuda.empty_cache()

    ours_total = time.time() - t0
    print(f"  [OURS] Total time: {ours_total:.0f}s ({ours_total/60:.1f} min)")

    # === Method 2: FedAvg + MoE ===
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedAvg + MoE LoRA")
    print("=" * 60)

    global_moe2 = MoEClassifier(
        copy.deepcopy(base), args.num_experts, args.rank, args.top_k, max_labels
    ).to(device)

    results['fedavg_moe'] = []
    t0 = time.time()

    for t in range(args.num_rounds):
        client_results = _train_and_extract_moe(
            global_moe2,
            {k: client_datasets[k] for k in range(8)},
            {k: tokenized_data[k] for k in range(8)},
            8, args.lr, args.local_epochs, device, args.batch_size,
            args.lambda_lb, 0.0, args.num_experts, use_amp,
        )

        naive_fedavg_aggregate(global_moe2, client_results, device, is_moe=True)

        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_moe2, client_test_data[k], device, use_amp=use_amp)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedavg_moe'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f} | "
                  f"Total: {time.time()-t0:.0f}s")

        del client_results
        torch.cuda.empty_cache()

    fedavg_total = time.time() - t0
    print(f"  [FedAvg+MoE] Total time: {fedavg_total:.0f}s ({fedavg_total/60:.1f} min)")

    # === Method 3: FedLEASE ===
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedLEASE (static clustering)")
    print("=" * 60)

    t0 = time.time()

    client_B_params = fedlease_probe_phase(
        base, tokenized_data, 8, args.lr, args.local_epochs,
        device, args.rank, max_labels, args.batch_size, use_amp=use_amp
    )

    client_clusters, num_clusters = fedlease_cluster_clients(client_B_params)

    global_lease = FedLEASEClassifier(
        copy.deepcopy(base), num_clusters, args.rank, args.top_k, max_labels
    ).to(device)

    print(f"  Client cluster assignments: {client_clusters}")
    print(f"  Number of experts: {num_clusters}")

    results['fedlease'] = []
    for t in range(args.num_rounds):
        client_results = []
        for k in range(8):
            local = copy.deepcopy(global_lease)
            local.register_expert(client_clusters[k])

            train_one_round_fedlease(
                local, client_datasets[k], args.lr, args.local_epochs,
                device, batch_size=args.batch_size, use_amp=use_amp,
            )

            expert_states = local.get_cluster_expert_states(client_clusters[k])
            router_states = local.get_router_states()
            cls_state = {k_: v.clone() for k_, v in local.classifier.state_dict().items()}

            client_results.append({
                'expert_states': expert_states,
                'router_states': router_states,
                'cls_state': cls_state,
            })

            del local
            torch.cuda.empty_cache()

        fedlease_aggregate(global_lease, client_results, client_clusters,
                           num_clusters, device)

        accs = {}
        for k in range(8):
            eval_model = copy.deepcopy(global_lease)
            eval_model.register_expert(client_clusters[k])
            accs[k] = evaluate_model(eval_model, client_test_data[k], device, use_amp=use_amp)
            del eval_model

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedlease'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f} | "
                  f"Total: {time.time()-t0:.0f}s")

        del client_results
        torch.cuda.empty_cache()

    lease_total = time.time() - t0
    print(f"  [FedLEASE] Total time: {lease_total:.0f}s ({lease_total/60:.1f} min)")

    # === Method 3b: FedLEASE + Adaptive Rank + SVD ===
    print("\n" + "=" * 60)
    print(">>> [NEW] FedLEASE-AR-SVD (adaptive rank + update-space SVD)")
    print("=" * 60)

    global_lease_ar = FedLEASEAdaptiveClassifier(
        copy.deepcopy(base),
        num_clusters,
        rank_max=args.rank_max,
        top_k=args.top_k,
        max_num_labels=max_labels,
        gate_temp=args.gate_temp,
        gate_threshold=args.gate_threshold,
    ).to(device)

    print(f"  Client cluster assignments: {client_clusters}")
    print(f"  Number of experts: {num_clusters}")

    results['fedlease_ar_svd'] = []
    t0 = time.time()

    for t in range(args.num_rounds):
        client_results = []
        for k in range(8):
            local = copy.deepcopy(global_lease_ar)
            local.register_expert(client_clusters[k])

            train_one_round_fedlease_adaptive(
                local, client_datasets[k], args.lr, args.local_epochs,
                device, batch_size=args.batch_size, use_amp=use_amp,
                lambda_gate=args.lambda_gate,
            )

            update_states = local.get_cluster_update_payload(client_clusters[k])
            router_states = local.get_router_states()
            cls_state = {k_: v.clone() for k_, v in local.classifier.state_dict().items()}

            client_results.append({
                'update_states': update_states,
                'router_states': router_states,
                'cls_state': cls_state,
                'data_size': len(client_datasets[k]),
            })

            del local
            torch.cuda.empty_cache()

        rank_stats = fedlease_ar_svd_aggregate(
            global_lease_ar,
            client_results,
            client_clusters,
            num_clusters,
            device,
            rank_max=args.rank_max,
            min_consensus_rank=args.min_consensus_rank,
            on_logit=args.on_logit,
            off_logit=args.off_logit,
        )

        accs = {}
        for k in range(8):
            eval_model = copy.deepcopy(global_lease_ar)
            eval_model.register_expert(client_clusters[k])
            accs[k] = evaluate_model(eval_model, client_test_data[k], device, use_amp=use_amp)
            del eval_model

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedlease_ar_svd'].append({
            'global': global_acc,
            'per_client': accs,
            'rank_stats': rank_stats,
        })

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(
                f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f} | "
                f"ConsensusR: {rank_stats['avg_consensus_rank']:.2f} | "
                f"ClientEffR: {rank_stats['avg_client_eff_rank']:.2f} | "
                f"Total: {time.time()-t0:.0f}s"
            )

        del client_results
        torch.cuda.empty_cache()

    lease_ar_total = time.time() - t0
    print(
        f"  [FedLEASE-AR-SVD] Total time: {lease_ar_total:.0f}s "
        f"({lease_ar_total/60:.1f} min)"
    )

    # === Method 4: FedAvg + Single LoRA ===
    print("\n" + "=" * 60)
    print(">>> [BASELINE] FedAvg + Single LoRA")
    print("=" * 60)

    global_single = SingleLoRAClassifier(
        copy.deepcopy(base), rank=args.rank * 2, max_num_labels=max_labels
    ).to(device)

    results['fedavg_lora'] = []
    t0 = time.time()

    for t in range(args.num_rounds):
        client_results = []
        for k in range(8):
            local = copy.deepcopy(global_single)
            train_one_round(local, tokenized_data[k], args.lr, args.local_epochs,
                            device, is_moe=False, batch_size=args.batch_size,
                            use_amp=use_amp)

            client_results.append({
                'lora_state': {k_: v.clone() for k_, v in local.lora_layers.state_dict().items()},
                'cls_state': {k_: v.clone() for k_, v in local.classifier.state_dict().items()},
            })
            del local
            torch.cuda.empty_cache()

        naive_fedavg_single_lora(global_single, client_results, device)

        accs = {}
        for k in range(8):
            accs[k] = evaluate_model(global_single, client_test_data[k], device,
                                     is_moe=False, use_amp=use_amp)

        global_acc = np.mean(list(accs.values()))
        worst = min(accs.values())
        results['fedavg_lora'].append({'global': global_acc, 'per_client': accs})

        if t % 5 == 0 or t == args.num_rounds - 1:
            print(f"  R{t:3d} | Global: {global_acc:.4f} | Worst: {worst:.4f} | "
                  f"Total: {time.time()-t0:.0f}s")

        del client_results
        torch.cuda.empty_cache()

    lora_total = time.time() - t0
    print(f"  [FedAvg+LoRA] Total time: {lora_total:.0f}s ({lora_total/60:.1f} min)")

    # === Summary ===
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    for name, key, timing in [
        ("Expert-wise (Ours)", "ours", ours_total),
        ("FedLEASE", "fedlease", lease_total),
        ("FedLEASE-AR-SVD", "fedlease_ar_svd", lease_ar_total),
        ("FedAvg + MoE", "fedavg_moe", fedavg_total),
        ("FedAvg + Single LoRA", "fedavg_lora", lora_total),
    ]:
        best = max(r['global'] for r in results[key])
        final = results[key][-1]['global']
        worst_final = min(results[key][-1]['per_client'].values())
        print(f"  {name:<30} Best: {best:.4f}  Final: {final:.4f}  "
              f"Worst: {worst_final:.4f}  Time: {timing:.0f}s")

    ours_best = max(r['global'] for r in results['ours'])
    favg_best = max(r['global'] for r in results['fedavg_moe'])
    lora_best = max(r['global'] for r in results['fedavg_lora'])
    lease_best = max(r['global'] for r in results['fedlease'])
    lease_ar_best = max(r['global'] for r in results['fedlease_ar_svd'])
    print(f"\n  Ours vs FedLEASE:    {(ours_best - lease_best) * 100:+.2f}%")
    print(f"  Ours vs FedLEASE-AR-SVD: {(ours_best - lease_ar_best) * 100:+.2f}%")
    print(f"  FedLEASE-AR-SVD vs FedLEASE: {(lease_ar_best - lease_best) * 100:+.2f}%")
    print(f"  Ours vs FedAvg+MoE:  {(ours_best - favg_best) * 100:+.2f}%")
    print(f"  Ours vs FedAvg+LoRA: {(ours_best - lora_best) * 100:+.2f}%")

    # Save
    os.makedirs('results', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f'results/real_data_optimized_{ts}.json'
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num_rounds', type=int, default=20)
    p.add_argument('--local_epochs', type=int, default=3)
    p.add_argument('--samples_per_client', type=int, default=500)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_experts', type=int, default=4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--rank_max', type=int, default=16)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--lambda_align', type=float, default=0.1)
    p.add_argument('--lambda_lb', type=float, default=0.05)
    p.add_argument('--lambda_gate', type=float, default=1e-4)
    p.add_argument('--gate_temp', type=float, default=1.0)
    p.add_argument('--gate_threshold', type=float, default=0.5)
    p.add_argument('--min_consensus_rank', type=int, default=1)
    p.add_argument('--on_logit', type=float, default=6.0)
    p.add_argument('--off_logit', type=float, default=-6.0)
    p.add_argument('--mu', type=float, default=0.01, help='FedProx proximal coefficient')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log_file', type=str, default="./log", help='Path to log file')
    args = p.parse_args()

    # Setup logging
    if args.log_file:
        log_dir = os.path.dirname(args.log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)

        class Logger:
            def __init__(self, filename):
                self.terminal = sys.stdout
                self.log = open(filename, 'w')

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
