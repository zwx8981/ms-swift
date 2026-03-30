# Copyright (c) ModelScope Contributors. All rights reserved.
"""Utilities for lightweight shared/residual adapter manifest tracking."""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, Optional


def load_manifest(path: str) -> Dict[str, Any]:
    """Load a JSON manifest from disk.

    Returns an empty default manifest if ``path`` does not exist.
    """
    if not os.path.exists(path):
        return {'base_model': None, 'shared': {}, 'residuals': {}}
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    data.setdefault('shared', {})
    data.setdefault('residuals', {})
    return data


def save_manifest(path: str, manifest: Dict[str, Any]) -> None:
    """Save a manifest to disk atomically."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f'{path}.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def update_shared_version(manifest: Dict[str, Any], *, current_version: int, current_path: str,
                          previous_version: Optional[int] = None, previous_path: Optional[str] = None,
                          base_model: Optional[str] = None) -> Dict[str, Any]:
    """Update shared adapter version fields."""
    shared = manifest.setdefault('shared', {})
    if base_model is not None:
        manifest['base_model'] = base_model

    if previous_version is None:
        previous_version = shared.get('current_version')
    if previous_path is None:
        previous_path = shared.get('current_path')

    if previous_version is not None:
        shared['previous_version'] = previous_version
    if previous_path is not None:
        shared['previous_path'] = previous_path

    shared['current_version'] = int(current_version)
    shared['current_path'] = current_path
    return manifest


def register_residual(manifest: Dict[str, Any], *, task_name: str, path: str, based_on_shared_version: int,
                      rank: Optional[int] = None, status: str = 'active') -> Dict[str, Any]:
    """Create/update the active residual entry for a task."""
    residuals = manifest.setdefault('residuals', {})
    entry = {
        'task': task_name,
        'path': path,
        'based_on_shared_version': int(based_on_shared_version),
        'status': status,
    }
    if rank is not None:
        entry['rank'] = int(rank)
    entry.setdefault('archive', [])
    residuals[task_name] = entry
    return manifest


def archive_residual(manifest: Dict[str, Any], *, task_name: str, archived_path: str,
                     reason: str = 'rebased') -> Dict[str, Any]:
    """Append an archive entry to a task residual record."""
    entry = manifest.setdefault('residuals', {}).setdefault(task_name, {'task': task_name})
    archive = entry.setdefault('archive', [])
    archive.append({
        'path': archived_path,
        'status': 'archived',
        'reason': reason,
    })
    return manifest


def update_residual_after_rebase(manifest: Dict[str, Any], *, task_name: str, new_path: str,
                                 new_shared_version: int, rank: Optional[int] = None,
                                 archive_old: bool = True) -> Dict[str, Any]:
    """Update residual entry after generating a rebased residual adapter."""
    residuals = manifest.setdefault('residuals', {})
    old_entry = copy.deepcopy(residuals.get(task_name, {'task': task_name}))
    old_path = old_entry.get('path')

    if archive_old and old_path:
        archive_residual(manifest, task_name=task_name, archived_path=old_path, reason='rebased')

    entry = residuals.setdefault(task_name, {'task': task_name})
    entry['task'] = task_name
    entry['path'] = new_path
    entry['based_on_shared_version'] = int(new_shared_version)
    entry['status'] = 'active'
    if rank is not None:
        entry['rank'] = int(rank)
    elif 'rank' in old_entry:
        entry['rank'] = old_entry['rank']
    entry.setdefault('archive', old_entry.get('archive', []))
    return manifest


def get_outdated_tasks(manifest: Dict[str, Any], target_shared_version: int) -> list[str]:
    """Return task names whose residual is older than ``target_shared_version``."""
    residuals = manifest.get('residuals', {})
    outdated = []
    for task, entry in residuals.items():
        if int(entry.get('based_on_shared_version', -1)) < int(target_shared_version):
            outdated.append(task)
    return outdated
