"""SGLang >= 1.0.0 Qwen4ExpForConditionalGeneration serving adapter contract.

Uses PEP 562 lazy attribute exports so importing `memt_qwen4.sglang_adapter` never eagerly
imports torch, transformers, sglang, numpy, or safetensors.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from memt_qwen4.sglang_adapter.qwen4_exp import (
        ALLOWED_SGLANG_ATTENTION_BACKENDS,
        ALLOWED_SGLANG_DTYPES,
        ALLOWED_SGLANG_MODEL_TYPES,
        ALLOWED_SGLANG_PLE_DTYPES,
        ALLOWED_SGLANG_QUANTIZATIONS,
        DISALLOWED_SGLANG_FLAGS,
        MIN_SGLANG_VERSION,
        SGLANG_ARCHITECTURE,
        SKIPPED_WEIGHT_PREFIXES,
        AltStreamSyncGuard,
        ParsedSemVer,
        Qwen4ExpHookHandle,
        Qwen4ExpHookPlan,
        Qwen4ExpLayerHookSpec,
        SGLangAdapterError,
        SGLangConfigError,
        SGLangHookError,
        SGLangQwen4Config,
        SGLangVersionError,
        build_qwen4_exp_hook_plan,
        compute_sglang_snapshot_identity,
        is_memt_adapter_weight,
        is_skipped_sglang_weight,
        map_sglang_weight_key,
        normalize_model_type,
        normalize_sglang_config,
        parse_sglang_version,
        partition_checkpoint_weight_keys,
        register_qwen4_exp_hooks,
        require_sglang,
        slice_memory_readout_for_tp,
        validate_alt_stream_sync,
        validate_model_type,
        validate_quantization,
        validate_sglang_attention_backend,
        validate_sglang_config,
        validate_sglang_dtype,
        validate_sglang_memory_layers,
        validate_sglang_qwen4_config,
        validate_sglang_version,
        verify_sglang_snapshot_identity,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALLOWED_SGLANG_ATTENTION_BACKENDS": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_ATTENTION_BACKENDS",
    ),
    "ALLOWED_SGLANG_DTYPES": ("memt_qwen4.sglang_adapter.qwen4_exp", "ALLOWED_SGLANG_DTYPES"),
    "ALLOWED_SGLANG_MODEL_TYPES": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_MODEL_TYPES",
    ),
    "ALLOWED_SGLANG_PLE_DTYPES": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_PLE_DTYPES",
    ),
    "ALLOWED_SGLANG_QUANTIZATIONS": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "ALLOWED_SGLANG_QUANTIZATIONS",
    ),
    "DISALLOWED_SGLANG_FLAGS": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "DISALLOWED_SGLANG_FLAGS",
    ),
    "MIN_SGLANG_VERSION": ("memt_qwen4.sglang_adapter.qwen4_exp", "MIN_SGLANG_VERSION"),
    "SGLANG_ARCHITECTURE": ("memt_qwen4.sglang_adapter.qwen4_exp", "SGLANG_ARCHITECTURE"),
    "SKIPPED_WEIGHT_PREFIXES": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "SKIPPED_WEIGHT_PREFIXES",
    ),
    "AltStreamSyncGuard": ("memt_qwen4.sglang_adapter.qwen4_exp", "AltStreamSyncGuard"),
    "ParsedSemVer": ("memt_qwen4.sglang_adapter.qwen4_exp", "ParsedSemVer"),
    "Qwen4ExpHookHandle": ("memt_qwen4.sglang_adapter.qwen4_exp", "Qwen4ExpHookHandle"),
    "Qwen4ExpHookPlan": ("memt_qwen4.sglang_adapter.qwen4_exp", "Qwen4ExpHookPlan"),
    "Qwen4ExpLayerHookSpec": ("memt_qwen4.sglang_adapter.qwen4_exp", "Qwen4ExpLayerHookSpec"),
    "SGLangAdapterError": ("memt_qwen4.sglang_adapter.qwen4_exp", "SGLangAdapterError"),
    "SGLangConfigError": ("memt_qwen4.sglang_adapter.qwen4_exp", "SGLangConfigError"),
    "SGLangHookError": ("memt_qwen4.sglang_adapter.qwen4_exp", "SGLangHookError"),
    "SGLangQwen4Config": ("memt_qwen4.sglang_adapter.qwen4_exp", "SGLangQwen4Config"),
    "SGLangVersionError": ("memt_qwen4.sglang_adapter.qwen4_exp", "SGLangVersionError"),
    "build_qwen4_exp_hook_plan": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "build_qwen4_exp_hook_plan",
    ),
    "compute_sglang_snapshot_identity": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "compute_sglang_snapshot_identity",
    ),
    "is_memt_adapter_weight": ("memt_qwen4.sglang_adapter.qwen4_exp", "is_memt_adapter_weight"),
    "is_skipped_sglang_weight": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "is_skipped_sglang_weight",
    ),
    "map_sglang_weight_key": ("memt_qwen4.sglang_adapter.qwen4_exp", "map_sglang_weight_key"),
    "normalize_model_type": ("memt_qwen4.sglang_adapter.qwen4_exp", "normalize_model_type"),
    "normalize_sglang_config": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "normalize_sglang_config",
    ),
    "parse_sglang_version": ("memt_qwen4.sglang_adapter.qwen4_exp", "parse_sglang_version"),
    "partition_checkpoint_weight_keys": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "partition_checkpoint_weight_keys",
    ),
    "register_qwen4_exp_hooks": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "register_qwen4_exp_hooks",
    ),
    "require_sglang": ("memt_qwen4.sglang_adapter.qwen4_exp", "require_sglang"),
    "slice_memory_readout_for_tp": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "slice_memory_readout_for_tp",
    ),
    "validate_alt_stream_sync": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "validate_alt_stream_sync",
    ),
    "validate_model_type": ("memt_qwen4.sglang_adapter.qwen4_exp", "validate_model_type"),
    "validate_quantization": ("memt_qwen4.sglang_adapter.qwen4_exp", "validate_quantization"),
    "validate_sglang_attention_backend": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "validate_sglang_attention_backend",
    ),
    "validate_sglang_config": ("memt_qwen4.sglang_adapter.qwen4_exp", "validate_sglang_config"),
    "validate_sglang_dtype": ("memt_qwen4.sglang_adapter.qwen4_exp", "validate_sglang_dtype"),
    "validate_sglang_memory_layers": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "validate_sglang_memory_layers",
    ),
    "validate_sglang_qwen4_config": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "validate_sglang_qwen4_config",
    ),
    "validate_sglang_version": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "validate_sglang_version",
    ),
    "verify_sglang_snapshot_identity": (
        "memt_qwen4.sglang_adapter.qwen4_exp",
        "verify_sglang_snapshot_identity",
    ),
}

__all__ = [
    "ALLOWED_SGLANG_ATTENTION_BACKENDS",
    "ALLOWED_SGLANG_DTYPES",
    "ALLOWED_SGLANG_MODEL_TYPES",
    "ALLOWED_SGLANG_PLE_DTYPES",
    "ALLOWED_SGLANG_QUANTIZATIONS",
    "DISALLOWED_SGLANG_FLAGS",
    "MIN_SGLANG_VERSION",
    "SGLANG_ARCHITECTURE",
    "SKIPPED_WEIGHT_PREFIXES",
    "AltStreamSyncGuard",
    "ParsedSemVer",
    "Qwen4ExpHookHandle",
    "Qwen4ExpHookPlan",
    "Qwen4ExpLayerHookSpec",
    "SGLangAdapterError",
    "SGLangConfigError",
    "SGLangHookError",
    "SGLangQwen4Config",
    "SGLangVersionError",
    "build_qwen4_exp_hook_plan",
    "compute_sglang_snapshot_identity",
    "is_memt_adapter_weight",
    "is_skipped_sglang_weight",
    "map_sglang_weight_key",
    "normalize_model_type",
    "normalize_sglang_config",
    "partition_checkpoint_weight_keys",
    "register_qwen4_exp_hooks",
    "require_sglang",
    "slice_memory_readout_for_tp",
    "validate_alt_stream_sync",
    "validate_model_type",
    "validate_quantization",
    "validate_sglang_attention_backend",
    "validate_sglang_config",
    "validate_sglang_dtype",
    "validate_sglang_memory_layers",
    "validate_sglang_qwen4_config",
    "validate_sglang_version",
    "verify_sglang_snapshot_identity",
    "parse_sglang_version",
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
