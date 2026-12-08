# Copyright (c) ModelScope Contributors. All rights reserved.
"""Export Transformers DeepSeek-V4 tensors in vLLM-Ascend's checkpoint layout."""
from pathlib import Path
from types import SimpleNamespace

import json

from .base import WeightConverter


# HF 5.14 flattens both the indexer and its compressor into one runtime
# module. Its reverse prefix rules alone cannot recover the release layout.
_INDEXER_RELEASE_KEYS = {
    'kv_proj.weight': 'compressor.wkv.weight',
    'gate_proj.weight': 'compressor.wgate.weight',
    'kv_norm.weight': 'compressor.norm.weight',
    'position_bias': 'compressor.ape',
    'q_b_proj.weight': 'wq_b.weight',
    'scorer.weights_proj.weight': 'weights_proj.weight',
}


def _checkpoint_origin_names(model_dir, mapping):
    """Invert load-time renames over safetensors headers, without loading any weights."""
    from safetensors import safe_open
    from transformers.core_model_loading import WeightRenaming, rename_source_key

    if not model_dir:
        return {}
    index = Path(model_dir) / 'model.safetensors.index.json'
    single = Path(model_dir) / 'model.safetensors'
    if index.is_file():
        keys = json.loads(index.read_text())['weight_map']
    elif single.is_file():
        with safe_open(str(single), framework='pt') as checkpoint:
            keys = checkpoint.keys()
    else:
        return {}

    renames = [rule for rule in mapping if isinstance(rule, WeightRenaming)]
    origins = {}
    aliases = {'gate_proj': 'w1', 'up_proj': 'w3', 'down_proj': 'w2'}
    for origin in keys:
        key = origin.removeprefix('model.')
        runtime, _ = rename_source_key(key, renames, [])
        if '.mlp.experts.' in runtime and runtime.endswith('.weight'):
            prefix, projection, suffix = runtime.rsplit('.', 2)
            runtime = f'{prefix}.{aliases.get(projection, projection)}.{suffix}'
        if runtime in origins:
            raise ValueError(f'Ambiguous DeepSeek-V4 weights {origin} and {origins[runtime]} for {runtime}')
        origins[runtime] = origin
    return origins


class DeepSeekV4AscendWeightConverter(WeightConverter):
    """Restore the unquantized DeepSeek release keys consumed by vLLM-Ascend."""

    @classmethod
    def supports_config(cls, config) -> bool:
        return not getattr(config, 'quantization_config', None)

    def __init__(self, config, model_dir):
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping

        mapping = get_checkpoint_conversion_mapping('deepseek_v4')
        if not mapping:
            raise RuntimeError('Transformers must provide the DeepSeek-V4 checkpoint conversion mapping.')
        self.context = SimpleNamespace(config=config, _weight_conversions=mapping)
        self.origins = _checkpoint_origin_names(model_dir, mapping)

    def convert(self, weights, *, expert_shards=None):
        from transformers.core_model_loading import revert_weight_conversion

        for name, tensor in weights:
            key = name.removeprefix('model.')
            if key.endswith(('.mlp.experts.gate_up_proj', '.mlp.experts.down_proj')):
                layer, projection = key.rsplit('.mlp.experts.', 1)
                gate_up = projection == 'gate_up_proj'
                if tensor.ndim != 3 or (gate_up and tensor.shape[1] % 2):
                    raise ValueError(f'Unexpected fused expert shape {tuple(tensor.shape)} for {name}')
                # FSDP has gathered [E, 2I, H] or [E, H, I]. Yield storage views so
                # splitting experts needs no second layer-sized allocation on NPU.
                shards = expert_shards(tensor) if expert_shards is not None else ((0, tensor),)
                for start, shard in shards:
                    for expert, matrix in enumerate(shard.unbind(0), start=start):
                        parts = zip(('w1', 'w3'), matrix.chunk(2, dim=0), strict=True) if gate_up else [('w2', matrix)]
                        for part, value in parts:
                            suffix = f'experts.{expert}.{part}.weight'
                            yield self.origins.get(f'{layer}.mlp.{suffix}', f'{layer}.ffn.{suffix}'), value
            elif key in self.origins:
                yield self.origins[key], tensor
            elif key.endswith('.self_attn.kv_norm.weight'):
                # Without an index HF's reverse compressor norm rule is ambiguous.
                yield key.replace('.self_attn.', '.attn.'), tensor
            else:
                layer, indexer, leaf = key.partition('.self_attn.compressor.indexer.')
                if indexer and leaf in _INDEXER_RELEASE_KEYS:
                    yield f'{layer}.attn.indexer.{_INDEXER_RELEASE_KEYS[leaf]}', tensor
                else:
                    yield from revert_weight_conversion(self.context, {key: tensor}).items()
