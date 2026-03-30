#!/usr/bin/env python
# Copyright (c) ModelScope Contributors. All rights reserved.
"""Offline residual rebase tool for shared/residual LoRA workflow.

R_new ~= Compress(R_old + S_old - S_new)
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from typing import List

from swift.model import get_model_processor
from swift.tuners.residual_manifest import (get_outdated_tasks, load_manifest, save_manifest, update_residual_after_rebase,
                                            update_shared_version)
from swift.tuners.residual_rebase import rebase_residual_adapter
from swift.utils import get_logger

logger = get_logger()


def parse_args():
    parser = argparse.ArgumentParser(description='Rebase residual LoRA adapters after shared adapter update.')
    parser.add_argument('--base_model', type=str, default=None, help='Base model id/path. Overrides manifest.base_model.')
    parser.add_argument('--manifest_path', type=str, required=True, help='Manifest JSON path.')
    parser.add_argument('--shared_old_path', type=str, required=True, help='Old shared adapter path (S_old).')
    parser.add_argument('--shared_new_path', type=str, required=True, help='New shared adapter path (S_new).')
    parser.add_argument('--shared_new_version', type=int, required=True, help='New shared adapter version.')
    parser.add_argument('--output_root', type=str, required=True, help='Output root for rebased residual adapters.')
    parser.add_argument('--fixed_residual_rank', type=int, default=8, help='Fixed LoRA rank for rebased residual.')
    parser.add_argument('--archive_old', action='store_true', help='Archive old residual path in manifest.')
    parser.add_argument('--tasks', nargs='*', default=None, help='Optional subset of tasks to rebase.')
    parser.add_argument('--skip_load_base_model', action='store_true', help='Skip loading base model for dry/offline debugging.')
    return parser.parse_args()


def _resolve_tasks(manifest: dict, target_version: int, tasks: List[str] | None):
    outdated = set(get_outdated_tasks(manifest, target_version))
    if tasks:
        task_set = set(tasks)
        invalid = sorted(task_set - set(manifest.get('residuals', {}).keys()))
        if invalid:
            raise ValueError(f'Unknown tasks in --tasks: {invalid}')
        return sorted(outdated & task_set)
    return sorted(outdated)


def main():
    args = parse_args()
    manifest = load_manifest(args.manifest_path)

    base_model = args.base_model or manifest.get('base_model')
    if not base_model:
        raise ValueError('base_model must be provided either by --base_model or manifest.base_model')

    if not args.skip_load_base_model:
        logger.info(f'Loading base model for compatibility check: {base_model}')
        model, _ = get_model_processor(base_model, load_model=True, device_map='cpu')
        del model

    tasks_to_rebase = _resolve_tasks(manifest, args.shared_new_version, args.tasks)
    logger.info(f'Tasks to rebase: {tasks_to_rebase}')

    stamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    for task in tasks_to_rebase:
        residual = manifest['residuals'][task]
        residual_old_path = residual['path']
        output_path = os.path.join(args.output_root, task, f'shared_v{args.shared_new_version}_{stamp}')
        logger.info(f'Rebasing task={task}: {residual_old_path} -> {output_path}')

        result = rebase_residual_adapter(
            shared_old_dir=args.shared_old_path,
            shared_new_dir=args.shared_new_path,
            residual_old_dir=residual_old_path,
            output_dir=output_path,
            fixed_residual_rank=args.fixed_residual_rank,
        )
        update_residual_after_rebase(
            manifest,
            task_name=task,
            new_path=result['path'],
            new_shared_version=args.shared_new_version,
            rank=result['rank'],
            archive_old=args.archive_old,
        )

    update_shared_version(
        manifest,
        current_version=args.shared_new_version,
        current_path=args.shared_new_path,
        previous_path=args.shared_old_path,
        base_model=base_model,
    )
    save_manifest(args.manifest_path, manifest)
    logger.info(f'Rebase complete. Updated manifest: {args.manifest_path}')


if __name__ == '__main__':
    main()
