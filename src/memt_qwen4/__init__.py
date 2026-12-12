"""Clean-room MIT MemT-1.0 parametric memory adaptation for Qwen/Qwen4-35B-A3B."""

from __future__ import annotations

from memt_qwen4.config import (
    COLAB_GPU_SPECS,
    ColabGPUSpec,
    ConfigValidationError,
    MemTConfig,
    MemTQwen4Config,
    Qwen4BackboneSpec,
    ResourcePlan,
    normalize_layer_types,
    plan_colab_resources,
)
from memt_qwen4.snapshot import (
    SNAPSHOT_CODEC,
    SNAPSHOT_FORMAT,
    SafeTensorRecord,
    SnapshotError,
    compute_snapshot_identity,
    hash_tokenizer_template,
    inspect_memory_snapshot,
    load_memory_snapshot,
    pack_fp32_tensor,
    save_memory_snapshot,
    unpack_fp32_tensor,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "COLAB_GPU_SPECS",
    "ColabGPUSpec",
    "ConfigValidationError",
    "MemTConfig",
    "MemTQwen4Config",
    "Qwen4BackboneSpec",
    "ResourcePlan",
    "SNAPSHOT_CODEC",
    "SNAPSHOT_FORMAT",
    "SafeTensorRecord",
    "SnapshotError",
    "compute_snapshot_identity",
    "hash_tokenizer_template",
    "inspect_memory_snapshot",
    "load_memory_snapshot",
    "normalize_layer_types",
    "pack_fp32_tensor",
    "plan_colab_resources",
    "save_memory_snapshot",
    "unpack_fp32_tensor",
]
