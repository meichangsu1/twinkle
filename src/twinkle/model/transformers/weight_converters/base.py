# Copyright (c) ModelScope Contributors. All rights reserved.
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


class WeightConverter(ABC):
    """Convert a stream of gathered Transformers weights into a rollout backend's layout."""

    @abstractmethod
    def __init__(self, config, model_dir):
        """Build the converter for one actor and its base checkpoint."""

    @classmethod
    def supports_config(cls, config) -> bool:
        return True

    @abstractmethod
    def convert(self, weights: Iterable[tuple[str, 'Tensor']]) -> Iterator[tuple[str, 'Tensor']]:
        ...
