from __future__ import annotations

from .longform_base import (
    LineageSelection,
    LongFormConflictError,
    LongFormError,
    LongFormNotFoundError,
    LongFormStoreBase,
)
from .longform_chunks import LongFormChunkMixin
from .longform_lineages import LongFormLineageMixin
from .longform_recovery import LongFormRecoveryMixin


class LongFormStore(
    LongFormLineageMixin,
    LongFormChunkMixin,
    LongFormRecoveryMixin,
    LongFormStoreBase,
):
    """Durable long-form lineage and chunk state machine."""


__all__ = [
    "LineageSelection",
    "LongFormConflictError",
    "LongFormError",
    "LongFormNotFoundError",
    "LongFormStore",
]
