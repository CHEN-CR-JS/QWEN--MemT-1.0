"""MemT-1.0 parametric memory engine (pure-Python reference math, state pool, PyTorch GDN-2)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from memt_qwen4.memory.reference_math import (
    DEFAULT_EPS,
    DEFAULT_SOFTCAP_TAU,
    DEFAULT_WY_TILE_TOKENS,
    compute_decay_bias_init,
    compute_gates,
    finite_difference_gradcheck,
    gradcheck_stable_gdn2_write_read,
    inv_softplus,
    l2norm,
    logsigmoid,
    memory_read_snapshot,
    memory_read_snapshot_backward,
    rms_norm_gated,
    sigmoid,
    silu,
    softcap_silu,
    softplus,
    spectral_norm_bound_check,
    stable_gdn2_chunk_wy,
    stable_gdn2_sequence,
    stable_gdn2_step,
    stable_gdn2_step_backward,
)
from memt_qwen4.memory.state import (
    LayerMemoryState,
    MemoryStateError,
    MemoryStatePool,
    PoolCapacityError,
    SessionExistsError,
    SessionMemoryState,
    SessionNotFoundError,
    compute_layer_state_shape,
)

if TYPE_CHECKING:
    from memt_qwen4.memory.block import (
        ADAPTER_FORMAT,
        ADAPTER_KEY_REGEX,
        ADAPTER_KEY_TEMPLATE,
        Qwen4MemoryBlock,
        collect_memory_parameter_groups,
        expected_memory_block_param_count,
        format_adapter_key,
        load_memt_adapter,
        parse_adapter_key,
        save_memt_adapter,
    )
    from memt_qwen4.memory.gdn2 import (
        DEFAULT_CHUNK_TOKENS,
        WY_TILE_TOKENS,
        MemTRMSNormGated,
        compute_gates_torch,
        has_fla_triton,
        has_torch,
        l2norm_torch,
        memory_read_snapshot_torch,
        require_torch,
        softcap_silu_torch,
        stable_gdn2_chunk_wy_torch,
        stable_gdn2_sequence_torch,
        stable_gdn2_step_torch,
        stable_gdn2_windowed_commit,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # gdn2.py
    "DEFAULT_CHUNK_TOKENS": ("memt_qwen4.memory.gdn2", "DEFAULT_CHUNK_TOKENS"),
    "WY_TILE_TOKENS": ("memt_qwen4.memory.gdn2", "WY_TILE_TOKENS"),
    "MemTRMSNormGated": ("memt_qwen4.memory.gdn2", "MemTRMSNormGated"),
    "compute_gates_torch": ("memt_qwen4.memory.gdn2", "compute_gates_torch"),
    "has_fla_triton": ("memt_qwen4.memory.gdn2", "has_fla_triton"),
    "has_torch": ("memt_qwen4.memory.gdn2", "has_torch"),
    "l2norm_torch": ("memt_qwen4.memory.gdn2", "l2norm_torch"),
    "memory_read_snapshot_torch": ("memt_qwen4.memory.gdn2", "memory_read_snapshot_torch"),
    "require_torch": ("memt_qwen4.memory.gdn2", "require_torch"),
    "softcap_silu_torch": ("memt_qwen4.memory.gdn2", "softcap_silu_torch"),
    "stable_gdn2_chunk_wy_torch": ("memt_qwen4.memory.gdn2", "stable_gdn2_chunk_wy_torch"),
    "stable_gdn2_sequence_torch": ("memt_qwen4.memory.gdn2", "stable_gdn2_sequence_torch"),
    "stable_gdn2_step_torch": ("memt_qwen4.memory.gdn2", "stable_gdn2_step_torch"),
    "stable_gdn2_windowed_commit": ("memt_qwen4.memory.gdn2", "stable_gdn2_windowed_commit"),
    # block.py
    "ADAPTER_FORMAT": ("memt_qwen4.memory.block", "ADAPTER_FORMAT"),
    "ADAPTER_KEY_REGEX": ("memt_qwen4.memory.block", "ADAPTER_KEY_REGEX"),
    "ADAPTER_KEY_TEMPLATE": ("memt_qwen4.memory.block", "ADAPTER_KEY_TEMPLATE"),
    "Qwen4MemoryBlock": ("memt_qwen4.memory.block", "Qwen4MemoryBlock"),
    "collect_memory_parameter_groups": (
        "memt_qwen4.memory.block",
        "collect_memory_parameter_groups",
    ),
    "expected_memory_block_param_count": (
        "memt_qwen4.memory.block",
        "expected_memory_block_param_count",
    ),
    "format_adapter_key": ("memt_qwen4.memory.block", "format_adapter_key"),
    "load_memt_adapter": ("memt_qwen4.memory.block", "load_memt_adapter"),
    "parse_adapter_key": ("memt_qwen4.memory.block", "parse_adapter_key"),
    "save_memt_adapter": ("memt_qwen4.memory.block", "save_memt_adapter"),
}

__all__ = [
    # reference_math
    "DEFAULT_EPS",
    "DEFAULT_SOFTCAP_TAU",
    "DEFAULT_WY_TILE_TOKENS",
    "compute_decay_bias_init",
    "compute_gates",
    "finite_difference_gradcheck",
    "gradcheck_stable_gdn2_write_read",
    "inv_softplus",
    "l2norm",
    "logsigmoid",
    "memory_read_snapshot",
    "memory_read_snapshot_backward",
    "rms_norm_gated",
    "sigmoid",
    "silu",
    "softcap_silu",
    "softplus",
    "spectral_norm_bound_check",
    "stable_gdn2_chunk_wy",
    "stable_gdn2_sequence",
    "stable_gdn2_step",
    "stable_gdn2_step_backward",
    # state
    "LayerMemoryState",
    "MemoryStateError",
    "MemoryStatePool",
    "PoolCapacityError",
    "SessionExistsError",
    "SessionMemoryState",
    "SessionNotFoundError",
    "compute_layer_state_shape",
    # gdn2 (lazy)
    "DEFAULT_CHUNK_TOKENS",
    "WY_TILE_TOKENS",
    "MemTRMSNormGated",
    "compute_gates_torch",
    "has_fla_triton",
    "has_torch",
    "l2norm_torch",
    "memory_read_snapshot_torch",
    "require_torch",
    "softcap_silu_torch",
    "stable_gdn2_chunk_wy_torch",
    "stable_gdn2_sequence_torch",
    "stable_gdn2_step_torch",
    "stable_gdn2_windowed_commit",
    # block (lazy)
    "ADAPTER_FORMAT",
    "ADAPTER_KEY_REGEX",
    "ADAPTER_KEY_TEMPLATE",
    "Qwen4MemoryBlock",
    "collect_memory_parameter_groups",
    "expected_memory_block_param_count",
    "format_adapter_key",
    "load_memt_adapter",
    "parse_adapter_key",
    "save_memt_adapter",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
