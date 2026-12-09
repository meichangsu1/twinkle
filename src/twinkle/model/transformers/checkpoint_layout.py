# Copyright (c) ModelScope Contributors. All rights reserved.
"""Checkpoint layout: map runtime parameter names to safetensors sources.

Built from safetensors headers only (no tensor payloads are read) plus the HF
checkpoint conversion table (``transformers.conversion_mapping``). Forward-renaming
the real header keys is what disambiguates renames that are not invertible on their
own (e.g. ``.norm.`` vs ``.kv_norm.``). Loading reads through this map in the forward
direction; converters that export back to the checkpoint format read it in reverse via
:meth:`CheckpointLayout.origin_name` / :meth:`CheckpointLayout.expert_origin_names`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple, Union

import torch

_INDEX_FILE = 'model.safetensors.index.json'
_SINGLE_FILE = 'model.safetensors'


@dataclass(frozen=True)
class TensorSource:
    """One checkpoint tensor."""

    file: str  # absolute path of the safetensors file
    key: str  # checkpoint key
    shape: Tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class ExpertSource:
    """Runtime tensor ``[E, ...]`` assembled from per-expert checkpoint tensors.

    ``parts[p][e]`` is expert ``e`` of part ``p``: experts stack on dim 0 and parts
    concatenate on dim 1 (HF ``MergeModulelist(dim=0)`` then ``Concatenate(dim=1)``,
    e.g. DeepSeek-V4 ``experts.*.w1/w3`` -> ``gate_up_proj``).
    """

    parts: Tuple[Tuple[TensorSource, ...], ...]
    shape: Tuple[int, ...]
    dtype: torch.dtype


class CheckpointLayout:
    """``runtime parameter name -> checkpoint source`` for one model directory."""

    def __init__(self, sources: Dict[str, Union[TensorSource, ExpertSource]], model_dir: str,
                 model_type: Optional[str]):
        self.sources = sources
        self.model_dir = model_dir
        self.model_type = model_type

    @classmethod
    def supports_model_dir(cls, model_dir, model_type: Optional[str] = None) -> bool:
        """Cheap static gate: safetensors weights exist and every table operation is supported."""
        if not isinstance(model_dir, str) or not os.path.isdir(model_dir):
            return False
        if _find_safetensors_files(model_dir) is None:
            return False
        return _supported_conversions(model_type) is not None

    @classmethod
    def from_model_dir(cls,
                       model_dir,
                       model_type: Optional[str] = None,
                       *,
                       runtime_keys: Optional[Iterable[str]] = None,
                       base_model_prefix: Optional[str] = None) -> Optional['CheckpointLayout']:
        """Build the layout from safetensors headers and the HF conversion table.

        Returns ``None`` when the directory has no safetensors weights, when the table
        contains an operation this module does not support, or when two checkpoint keys
        claim the same runtime name. ``runtime_keys`` (the live model's ``state_dict``
        names) enables the same already-runtime fallback ``from_pretrained`` applies;
        without it, ambiguous keys (``model.norm.weight``) keep their forward-renamed name.
        """
        if not cls.supports_model_dir(model_dir, model_type):
            return None
        headers = _read_safetensors_headers(model_dir)
        if not headers:
            return None
        from transformers.core_model_loading import dot_natural_key

        renamings, converters = _supported_conversions(model_type)
        runtime_set = set(runtime_keys) if runtime_keys is not None else None
        meta = dict.fromkeys(runtime_keys) if runtime_keys is not None else None
        pattern_to_converter = {pattern: c for c in converters for pattern in c.source_patterns}
        sources: Dict[str, Union[TensorSource, ExpertSource]] = {}
        expert_parts: Dict[str, Dict[str, list]] = {}
        for key in sorted(headers, key=dot_natural_key):
            file, shape, dtype = headers[key]
            renamed, source_pattern = _rename_checkpoint_key(key, renamings, converters, base_model_prefix, meta,
                                                             runtime_set)
            if runtime_set is not None and renamed not in runtime_set:
                # Unexpected checkpoint key, mirroring from_pretrained's loading info.
                continue
            if source_pattern is None:
                if renamed in sources or renamed in expert_parts:
                    return None
                sources[renamed] = TensorSource(file=file, key=key, shape=shape, dtype=dtype)
            else:
                if renamed in sources:
                    return None
                expert_parts.setdefault(renamed, {}).setdefault(source_pattern, []).append(
                    TensorSource(file=file, key=key, shape=shape, dtype=dtype))
        for renamed, by_pattern in expert_parts.items():
            converter = pattern_to_converter[next(iter(by_pattern))]
            source = _build_expert_source(by_pattern, converter)
            if source is None:
                return None
            sources[renamed] = source
        return cls(sources, model_dir, model_type)

    def origin_name(self, runtime_name: str) -> Optional[str]:
        """Checkpoint key of a single-key source; ``None`` for expert sources and unknown names."""
        source = self.sources.get(runtime_name)
        return source.key if isinstance(source, TensorSource) else None

    def expert_origin_names(self, runtime_name: str) -> Optional[Tuple[Tuple[str, ...], ...]]:
        """``parts[p][e]`` checkpoint keys of an expert source; ``None`` for single-key sources."""
        source = self.sources.get(runtime_name)
        if not isinstance(source, ExpertSource):
            return None
        return tuple(tuple(part.key for part in part_sources) for part_sources in source.parts)

    def read(self, runtime_name: str, *, rows: Optional[slice] = None,
             experts: Optional[range] = None) -> torch.Tensor:
        """Read only the needed bytes with safetensors slicing.

        ``rows`` slices dim 0 of a single-key source, or the fused dim 1 of an expert
        source. ``experts`` selects a global expert range of an expert source and returns
        the fused local tensor ``[len(experts), ...]``. dtype is the checkpoint dtype,
        never cast.
        """
        source = self.sources[runtime_name]
        if isinstance(source, TensorSource):
            if experts is not None:
                raise ValueError(f"'{runtime_name}' is a single-key source; `experts` does not apply.")
            return _read_source_tensor(source, _normalize_rows(rows, source.shape[0]))
        expert_ids = list(range(source.shape[0])) if experts is None else list(experts)
        if any(e < 0 or e >= source.shape[0] for e in expert_ids):
            raise ValueError(f"experts {expert_ids} out of range for '{runtime_name}' ({source.shape[0]} experts).")
        row_span = None
        if rows is not None:
            normalized = _normalize_rows(rows, source.shape[1])
            row_span = (normalized.start, normalized.stop)
        rest_shape = source.shape[2:]
        if not expert_ids:
            rows_out = source.shape[1] if row_span is None else row_span[1] - row_span[0]
            return torch.empty((0, rows_out) + rest_shape, dtype=source.dtype)
        part_tensors = []
        offset = 0
        for part in source.parts:
            part_rows = part[0].shape[0]
            sub = None
            if row_span is not None:
                start, stop = max(row_span[0] - offset, 0), min(row_span[1] - offset, part_rows)
                sub = slice(start, stop) if start < stop else None
            offset += part_rows
            if row_span is not None and sub is None:
                continue
            stacked = torch.stack([_read_source_tensor(part[e], sub) for e in expert_ids], dim=0)
            part_tensors.append(stacked)
        if not part_tensors:
            return torch.empty((len(expert_ids), 0) + rest_shape, dtype=source.dtype)
        return torch.cat(part_tensors, dim=1) if len(part_tensors) > 1 else part_tensors[0]


def _find_safetensors_files(model_dir: str) -> Optional[list]:
    index_path = os.path.join(model_dir, _INDEX_FILE)
    single_path = os.path.join(model_dir, _SINGLE_FILE)
    if os.path.isfile(index_path):
        try:
            with open(index_path) as f:
                weight_map = (json.load(f) or {}).get('weight_map') or {}
        except (OSError, ValueError):
            return None
        files = sorted(set(weight_map.values()))
        return files or None
    if os.path.isfile(single_path):
        return [_SINGLE_FILE]
    return None


def _read_safetensors_headers(model_dir: str) -> Optional[Dict[str, Tuple[str, Tuple[int, ...], torch.dtype]]]:
    """{checkpoint key: (absolute file, shape, dtype)} read from safetensors headers only."""
    from safetensors import safe_open
    from safetensors.torch import _TYPES

    files = _find_safetensors_files(model_dir)
    if files is None:
        return None
    headers = {}
    for name in files:
        path = os.path.join(model_dir, name)
        if not os.path.isfile(path):
            return None
        with safe_open(path, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor_meta = f.get_slice(key)
                dtype = _TYPES.get(tensor_meta.get_dtype())
                if dtype is None:
                    return None
                headers[key] = (path, tuple(tensor_meta.get_shape()), dtype)
    return headers or None


def _supported_conversions(model_type: Optional[str]):
    """(renamings, converters) for ``model_type``, or ``None`` when an operation is unsupported."""
    try:
        from transformers.conversion_mapping import (
            Concatenate,
            MergeModulelist,
            get_checkpoint_conversion_mapping,
        )
        from transformers.core_model_loading import WeightConverter, WeightRenaming
    except ImportError:
        return None
    conversions = []
    if model_type is not None:
        conversions.extend(get_checkpoint_conversion_mapping(model_type) or [])
    # from_pretrained always appends the legacy table (get_model_conversion_mapping(add_legacy=True)).
    conversions.extend(get_checkpoint_conversion_mapping('legacy') or [])
    renamings, converters = [], []
    for entry in conversions:
        if isinstance(entry, WeightRenaming):
            renamings.append(entry)
        elif isinstance(entry, WeightConverter) and _is_supported_expert_converter(
                entry, MergeModulelist, Concatenate):
            converters.append(entry)
        else:
            return None
    return renamings, converters


def _is_supported_expert_converter(converter, merge_cls, concat_cls) -> bool:
    """Only the fused-expert assembly: MergeModulelist(dim=0) [, Concatenate(dim=1)], one target."""
    ops = list(converter.operations)
    if len(converter.target_patterns) != 1 or not converter.source_patterns:
        return False
    if not all('*' in pattern for pattern in converter.source_patterns):
        return False
    if len(ops) == 1:
        return isinstance(ops[0], merge_cls) and ops[0].dim == 0
    if len(ops) == 2:
        return (isinstance(ops[0], merge_cls) and ops[0].dim == 0 and isinstance(ops[1], concat_cls)
                and ops[1].dim == 1)
    return False


def _rename_checkpoint_key(key, renamings, converters, base_model_prefix, meta, runtime_set):
    """Forward-rename one checkpoint key, with from_pretrained's already-runtime fallback."""
    from transformers.core_model_loading import rename_source_key

    renamed, source_pattern = rename_source_key(key, renamings, converters, base_model_prefix, meta)
    if runtime_set is not None and renamed not in runtime_set and key in runtime_set:
        # Already-runtime key: do not rename, only fix a possible base_model_prefix.
        renamed, source_pattern = rename_source_key(
            key, [], [], base_model_prefix=base_model_prefix, meta_state_dict=meta)
    return renamed, source_pattern


def _build_expert_source(by_pattern: Dict[str, list], converter) -> Optional[ExpertSource]:
    patterns = converter.source_patterns
    if set(by_pattern) != set(patterns):
        return None
    parts = []
    num_experts = fused_rows = 0
    rest_shape = dtype = None
    for pattern in patterns:
        tensors = by_pattern[pattern]
        if num_experts and len(tensors) != num_experts:
            return None
        num_experts = num_experts or len(tensors)
        first_shape = tensors[0].shape
        if any(tuple(t.shape) != tuple(first_shape) for t in tensors):
            return None
        if rest_shape is None:
            rest_shape, dtype = tuple(first_shape[1:]), tensors[0].dtype
        elif tuple(first_shape[1:]) != rest_shape or any(t.dtype != dtype for t in tensors):
            return None
        fused_rows += first_shape[0]
        parts.append(tuple(tensors))
    return ExpertSource(parts=tuple(parts), shape=(num_experts, fused_rows) + rest_shape, dtype=dtype)


def _normalize_rows(rows: Optional[slice], dim_size: int) -> Optional[slice]:
    if rows is None:
        return None
    if rows.step not in (None, 1):
        raise ValueError(f'Only step-1 row slices are readable, got {rows}.')
    start = 0 if rows.start is None else rows.start
    stop = dim_size if rows.stop is None else rows.stop
    if start < 0 or stop < 0 or stop < start or stop > dim_size:
        raise ValueError(f'Row slice {rows} out of range for dim size {dim_size}.')
    return slice(start, stop)


def _read_source_tensor(source: TensorSource, rows: Optional[slice]) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(source.file, framework='pt', device='cpu') as f:
        if rows is None:
            return f.get_tensor(source.key)
        return f.get_slice(source.key)[rows]
