import json
import os
import tempfile

import torch
from safetensors.torch import save_file

from swift.tuners.residual_manifest import (get_outdated_tasks, load_manifest, register_residual, save_manifest,
                                            update_residual_after_rebase, update_shared_version)
from swift.tuners.residual_rebase import rebase_residual_adapter


def _write_adapter(adapter_dir: str, delta: torch.Tensor, rank: int = 2):
    os.makedirs(adapter_dir, exist_ok=True)
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    r = min(rank, delta.shape[0], delta.shape[1])
    b = u[:, :r] * s[:r].unsqueeze(0)
    a = vh[:r, :]
    state = {
        'base_model.model.layers.0.self_attn.q_proj.lora_A.weight': a.contiguous(),
        'base_model.model.layers.0.self_attn.q_proj.lora_B.weight': b.contiguous(),
    }
    save_file(state, os.path.join(adapter_dir, 'adapter_model.safetensors'))
    with open(os.path.join(adapter_dir, 'adapter_config.json'), 'w', encoding='utf-8') as f:
        json.dump({'peft_type': 'LORA', 'r': r, 'lora_alpha': r, 'bias': 'none', 'target_modules': ['q_proj']}, f)


def _delta_from_adapter(adapter_dir: str):
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, 'adapter_config.json'), 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    state = load_file(os.path.join(adapter_dir, 'adapter_model.safetensors'))
    a = state['base_model.model.layers.0.self_attn.q_proj.lora_A.weight'].float()
    b = state['base_model.model.layers.0.self_attn.q_proj.lora_B.weight'].float()
    return (b @ a) * (cfg['lora_alpha'] / cfg['r'])


def test_manifest_and_rebase():
    torch.manual_seed(7)
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = os.path.join(tmp, 'manifest.json')
        s_old = torch.randn(4, 4)
        s_new = torch.randn(4, 4)
        r_old = torch.randn(4, 4)

        shared_old_dir = os.path.join(tmp, 'shared_v1')
        shared_new_dir = os.path.join(tmp, 'shared_v2')
        residual_old_dir = os.path.join(tmp, 'task_a_old')
        residual_new_dir = os.path.join(tmp, 'task_a_new')

        _write_adapter(shared_old_dir, s_old, rank=2)
        _write_adapter(shared_new_dir, s_new, rank=2)
        _write_adapter(residual_old_dir, r_old, rank=2)

        manifest = {'base_model': 'dummy-base', 'shared': {}, 'residuals': {}}
        update_shared_version(manifest, current_version=2, current_path=shared_new_dir, previous_version=1,
                              previous_path=shared_old_dir)
        register_residual(manifest, task_name='task_a', path=residual_old_dir, based_on_shared_version=1, rank=2)
        save_manifest(manifest_path, manifest)

        loaded = load_manifest(manifest_path)
        assert loaded['base_model'] == 'dummy-base'
        assert get_outdated_tasks(loaded, 2) == ['task_a']

        result = rebase_residual_adapter(
            shared_old_dir=shared_old_dir,
            shared_new_dir=shared_new_dir,
            residual_old_dir=residual_old_dir,
            output_dir=residual_new_dir,
            fixed_residual_rank=2,
        )
        update_residual_after_rebase(loaded, task_name='task_a', new_path=result['path'], new_shared_version=2,
                                     rank=2, archive_old=True)
        save_manifest(manifest_path, loaded)

        after = load_manifest(manifest_path)
        assert after['residuals']['task_a']['path'] == residual_new_dir
        assert after['residuals']['task_a']['based_on_shared_version'] == 2
        assert after['residuals']['task_a']['archive'][0]['path'] == residual_old_dir

        lhs_target = _delta_from_adapter(shared_old_dir) + _delta_from_adapter(residual_old_dir)
        lhs_baseline = _delta_from_adapter(shared_new_dir) + _delta_from_adapter(residual_old_dir)
        lhs_rebased = _delta_from_adapter(shared_new_dir) + _delta_from_adapter(residual_new_dir)

        baseline_err = torch.norm(lhs_baseline - lhs_target).item()
        rebased_err = torch.norm(lhs_rebased - lhs_target).item()
        assert rebased_err < baseline_err
