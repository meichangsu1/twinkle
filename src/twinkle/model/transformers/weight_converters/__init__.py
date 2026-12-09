# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import ExpertAdapterLayout, WeightConverter
from .deepseek_v4 import DeepSeekV4AscendWeightConverter

# (HF model_type, receiver weight_format, receiver device type) selects the on-wire layout.
WEIGHT_CONVERTERS: dict[tuple[str, str, str], type[WeightConverter]] = {
    ('deepseek_v4', 'vllm', 'npu'): DeepSeekV4AscendWeightConverter,
}


def create_weight_converter(config, model_dir, *, weight_format: str | None,
                            device_type: str | None, checkpoint_layout=None) -> WeightConverter | None:
    """The converter for one actor and receiver, or None when the default layout applies."""
    key = (getattr(config, 'model_type', None), weight_format, (device_type or '').lower())
    cls = WEIGHT_CONVERTERS.get(key)
    if cls is not None and cls.supports_config(config):
        return cls(config, model_dir, checkpoint_layout=checkpoint_layout)
    return None


__all__ = ['ExpertAdapterLayout', 'WeightConverter', 'WEIGHT_CONVERTERS', 'create_weight_converter']
