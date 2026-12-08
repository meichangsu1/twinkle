# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import WeightConverter
from .deepseek_v4 import DeepSeekV4AscendWeightConverter

# (HF model_type, receiver, device_type) selects the on-wire layout.
WEIGHT_CONVERTERS: dict[tuple[str, str, str], type[WeightConverter]] = {
    ('deepseek_v4', 'vllm', 'npu'): DeepSeekV4AscendWeightConverter,
}


def create_weight_converter(config, model_dir, *, receiver: str, device_type: str) -> WeightConverter | None:
    cls = WEIGHT_CONVERTERS.get((getattr(config, 'model_type', None), receiver, device_type))
    if cls is not None and cls.supports_config(config):
        return cls(config, model_dir)
    return None
