# Copyright (c) ModelScope Contributors. All rights reserved.
"""Low-level LoRA residual rebasing utilities."""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import torch
from safetensors.torch import load_file, save_file


def _load_adapter(adapter_dir: str) -> tuple[dict, dict]:
    config_path = os.path.join(adapter_dir, 'adapter_config.json')
    weight_path = os.path.join(adapter_dir, 'adapter_model.safetensors')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    state = load_file(weight_path, device='cpu')
    return config, state


def _lora_scale(config: dict) -> float:
    r = int(config['r'])
    alpha = float(config.get('lora_alpha', r))
    if r <= 0:
        raise ValueError(f'Invalid LoRA rank: {r}')
    return alpha / r


def _collect_lora_pairs(state: dict) -> Dict[str, Tuple[str, str]]:
    pairs = {}
    for key in state.keys():
        if key.endswith('.lora_A.weight'):
            prefix = key[:-len('.lora_A.weight')]
            b_key = f'{prefix}.lora_B.weight'
            if b_key in state:
                pairs[prefix] = (key, b_key)
    return pairs


def _extract_delta_map(config: dict, state: dict) -> dict:
    pairs = _collect_lora_pairs(state)
    scale = _lora_scale(config)
    delta = {}
    for prefix, (a_key, b_key) in pairs.items():
        a = state[a_key].float()
        b = state[b_key].float()
        delta[prefix] = (b @ a) * scale
    return delta


def _compress_to_lora(delta: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    out_dim, in_dim = delta.shape
    rank = max(1, min(rank, out_dim, in_dim))
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    u_r = u[:, :rank]
    s_r = s[:rank]
    vh_r = vh[:rank, :]
    b = u_r * s_r.unsqueeze(0)
    a = vh_r
    return a, b


def rebase_residual_adapter(
    shared_old_dir: str,
    shared_new_dir: str,
    residual_old_dir: str,
    output_dir: str,
    fixed_residual_rank: int,
) -> dict:
    """Rebase one residual adapter and write a new PEFT adapter directory.

    Implements: ``R_new ~= Compress(R_old + S_old - S_new)``.
    """
    shared_old_cfg, shared_old_state = _load_adapter(shared_old_dir)
    shared_new_cfg, shared_new_state = _load_adapter(shared_new_dir)
    residual_cfg, residual_state = _load_adapter(residual_old_dir)

    if shared_old_cfg.get('peft_type') != 'LORA' or shared_new_cfg.get('peft_type') != 'LORA' \
            or residual_cfg.get('peft_type') != 'LORA':
        raise ValueError('Only LoRA adapters are supported in this script.')

    d_old = _extract_delta_map(shared_old_cfg, shared_old_state)
    d_new = _extract_delta_map(shared_new_cfg, shared_new_state)
    d_res = _extract_delta_map(residual_cfg, residual_state)

    prefixes = set(d_res.keys())
    missing_old = prefixes - set(d_old.keys())
    missing_new = prefixes - set(d_new.keys())
    if missing_old or missing_new:
        raise ValueError(f'Shared adapters do not fully cover residual modules. '
                         f'missing_old={sorted(missing_old)}, missing_new={sorted(missing_new)}')

    rank = int(fixed_residual_rank)
    output_state = {}

    passthrough_keys = [k for k in residual_state.keys() if '.lora_A.weight' not in k and '.lora_B.weight' not in k]
    for k in passthrough_keys:
        output_state[k] = residual_state[k]

    for prefix in sorted(prefixes):
        target = d_res[prefix] + d_old[prefix] - d_new[prefix]
        a, b = _compress_to_lora(target, rank)
        output_state[f'{prefix}.lora_A.weight'] = a.to(dtype=residual_state[f'{prefix}.lora_A.weight'].dtype).contiguous()
        output_state[f'{prefix}.lora_B.weight'] = b.to(dtype=residual_state[f'{prefix}.lora_B.weight'].dtype).contiguous()

    os.makedirs(output_dir, exist_ok=True)
    save_file(output_state, os.path.join(output_dir, 'adapter_model.safetensors'))

    residual_cfg = dict(residual_cfg)
    residual_cfg['r'] = rank
    residual_cfg['lora_alpha'] = rank
    with open(os.path.join(output_dir, 'adapter_config.json'), 'w', encoding='utf-8') as f:
        json.dump(residual_cfg, f, indent=2, sort_keys=True)

    return {
        'path': output_dir,
        'rank': rank,
        'num_modules': len(prefixes),
    }


def adapter_effective_delta_norm(adapter_dir: str) -> float:
    """Compute Frobenius norm of all LoRA deltas in one adapter."""
    cfg, state = _load_adapter(adapter_dir)
    d = _extract_delta_map(cfg, state)
    total = 0.0
    for mat in d.values():
        total += torch.norm(mat).item()
    return total
