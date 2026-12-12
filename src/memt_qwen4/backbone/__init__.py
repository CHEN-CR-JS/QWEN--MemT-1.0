"""Qwen4-35B-A3B backbone adapter, Layer-2 PLE offload, 3-state cache policy, and synthetic proxy.

Uses PEP 562 lazy attribute loading so importing `memt_qwen4.backbone` never eagerly imports
torch, transformers, accelerate, bitsandbytes, numpy, or safetensors.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from memt_qwen4.backbone.adapter import (
        DEFAULT_BNB_4BIT_SKIP_MODULES,
        FORBIDDEN_ATTN_IMPLEMENTATIONS,
        IGNORED_CHECKPOINT_KEY_PATTERNS,
        IGNORED_CHECKPOINT_KEY_PREFIXES,
        MIN_TRANSFORMERS_VERSION,
        PLE_NO_PLACEMENT_PARAM,
        BackboneAdapterError,
        BackboneHookPlan,
        HookAttachmentSpec,
        HookContractError,
        MemTHookController,
        MemTQwen4MoeForCausalLM,
        PretrainedLoadPlan,
        build_hook_plan,
        build_pretrained_load_plan,
        filter_text_only_state_dict_keys,
        has_accelerate,
        has_bitsandbytes,
        has_transformers,
        is_ignored_text_only_key,
        normalize_text_only_hf_config_dict,
        parse_version_tuple,
        require_transformers,
        strip_non_text_keys,
        validate_attn_implementation,
        validate_pre_oproj_input_shape,
        validate_self_attn_input_shape,
    )
    from memt_qwen4.backbone.cache_policy import (
        CONV_STATE_GDN_IDX,
        CONV_STATE_PLE_CONV_IDX,
        CONV_STATE_PLE_NGRAM_IDX,
        DEFAULT_COMPRESSED_STREAM_NAME,
        RECURRENT_STATE_GDN_IDX,
        CachePolicyError,
        CompressedAttentionCacheSlot,
        HybridCacheInspection,
        HybridCacheLayoutSpec,
        HybridCachePolicyController,
        LinearAttentionCacheSlot,
        LinearLayerCacheSpec,
        PurePythonHybridCache,
        QSALayerCacheSpec,
        build_hybrid_cache_layout,
        create_fresh_hybrid_cache,
        inspect_hybrid_cache,
        reset_hybrid_cache,
    )
    from memt_qwen4.backbone.ple_offload import (
        PLE_BYTES_PER_ELEM,
        PLE_MERGED_KEY_RE,
        PLE_NGRAM_PARAM_SUFFIX,
        PLE_SAFETENSORS_DTYPES,
        PLE_SHARD_KEY_RE,
        PLEOffloadError,
        PLEShardEntry,
        PLEShardLoadPlan,
        PLETableSpec,
        build_ple_device_map,
        compute_ple_layer_multipliers,
        compute_ple_shard_row_ranges,
        compute_ple_table_specs,
        find_consecutive_primes,
        get_no_placement_params,
        get_ple_zero_based_layer_indices,
        load_ple_index_map,
        plan_sharded_ple_load,
        prepare_ple_forward_kwargs,
        stream_load_ple_shards_into_tensor,
        stream_read_ple_shards_raw,
    )
    from memt_qwen4.backbone.synthetic import (
        SYNTHETIC_BACKBONE_REPO_ID,
        build_synthetic_qwen4_config,
        build_synthetic_qwen4_model,
        compute_default_mrope_section,
        to_hf_qwen4_text_config_dict,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # adapter.py
    "DEFAULT_BNB_4BIT_SKIP_MODULES": (
        "memt_qwen4.backbone.adapter",
        "DEFAULT_BNB_4BIT_SKIP_MODULES",
    ),
    "FORBIDDEN_ATTN_IMPLEMENTATIONS": (
        "memt_qwen4.backbone.adapter",
        "FORBIDDEN_ATTN_IMPLEMENTATIONS",
    ),
    "IGNORED_CHECKPOINT_KEY_PATTERNS": (
        "memt_qwen4.backbone.adapter",
        "IGNORED_CHECKPOINT_KEY_PATTERNS",
    ),
    "IGNORED_CHECKPOINT_KEY_PREFIXES": (
        "memt_qwen4.backbone.adapter",
        "IGNORED_CHECKPOINT_KEY_PREFIXES",
    ),
    "MIN_TRANSFORMERS_VERSION": ("memt_qwen4.backbone.adapter", "MIN_TRANSFORMERS_VERSION"),
    "PLE_NO_PLACEMENT_PARAM": ("memt_qwen4.backbone.adapter", "PLE_NO_PLACEMENT_PARAM"),
    "BackboneAdapterError": ("memt_qwen4.backbone.adapter", "BackboneAdapterError"),
    "BackboneHookPlan": ("memt_qwen4.backbone.adapter", "BackboneHookPlan"),
    "HookAttachmentSpec": ("memt_qwen4.backbone.adapter", "HookAttachmentSpec"),
    "HookContractError": ("memt_qwen4.backbone.adapter", "HookContractError"),
    "MemTHookController": ("memt_qwen4.backbone.adapter", "MemTHookController"),
    "MemTQwen4MoeForCausalLM": ("memt_qwen4.backbone.adapter", "MemTQwen4MoeForCausalLM"),
    "PretrainedLoadPlan": ("memt_qwen4.backbone.adapter", "PretrainedLoadPlan"),
    "build_hook_plan": ("memt_qwen4.backbone.adapter", "build_hook_plan"),
    "build_pretrained_load_plan": ("memt_qwen4.backbone.adapter", "build_pretrained_load_plan"),
    "filter_text_only_state_dict_keys": (
        "memt_qwen4.backbone.adapter",
        "filter_text_only_state_dict_keys",
    ),
    "has_accelerate": ("memt_qwen4.backbone.adapter", "has_accelerate"),
    "has_bitsandbytes": ("memt_qwen4.backbone.adapter", "has_bitsandbytes"),
    "has_transformers": ("memt_qwen4.backbone.adapter", "has_transformers"),
    "is_ignored_text_only_key": ("memt_qwen4.backbone.adapter", "is_ignored_text_only_key"),
    "normalize_text_only_hf_config_dict": (
        "memt_qwen4.backbone.adapter",
        "normalize_text_only_hf_config_dict",
    ),
    "parse_version_tuple": ("memt_qwen4.backbone.adapter", "parse_version_tuple"),
    "require_transformers": ("memt_qwen4.backbone.adapter", "require_transformers"),
    "strip_non_text_keys": ("memt_qwen4.backbone.adapter", "strip_non_text_keys"),
    "validate_attn_implementation": (
        "memt_qwen4.backbone.adapter",
        "validate_attn_implementation",
    ),
    "validate_pre_oproj_input_shape": (
        "memt_qwen4.backbone.adapter",
        "validate_pre_oproj_input_shape",
    ),
    "validate_self_attn_input_shape": (
        "memt_qwen4.backbone.adapter",
        "validate_self_attn_input_shape",
    ),
    # ple_offload.py
    "PLE_BYTES_PER_ELEM": ("memt_qwen4.backbone.ple_offload", "PLE_BYTES_PER_ELEM"),
    "PLE_MERGED_KEY_RE": ("memt_qwen4.backbone.ple_offload", "PLE_MERGED_KEY_RE"),
    "PLE_NGRAM_PARAM_SUFFIX": ("memt_qwen4.backbone.ple_offload", "PLE_NGRAM_PARAM_SUFFIX"),
    "PLE_SAFETENSORS_DTYPES": ("memt_qwen4.backbone.ple_offload", "PLE_SAFETENSORS_DTYPES"),
    "PLE_SHARD_KEY_RE": ("memt_qwen4.backbone.ple_offload", "PLE_SHARD_KEY_RE"),
    "PLEOffloadError": ("memt_qwen4.backbone.ple_offload", "PLEOffloadError"),
    "PLEShardEntry": ("memt_qwen4.backbone.ple_offload", "PLEShardEntry"),
    "PLEShardLoadPlan": ("memt_qwen4.backbone.ple_offload", "PLEShardLoadPlan"),
    "PLETableSpec": ("memt_qwen4.backbone.ple_offload", "PLETableSpec"),
    "build_ple_device_map": ("memt_qwen4.backbone.ple_offload", "build_ple_device_map"),
    "compute_ple_layer_multipliers": (
        "memt_qwen4.backbone.ple_offload",
        "compute_ple_layer_multipliers",
    ),
    "compute_ple_shard_row_ranges": (
        "memt_qwen4.backbone.ple_offload",
        "compute_ple_shard_row_ranges",
    ),
    "compute_ple_table_specs": ("memt_qwen4.backbone.ple_offload", "compute_ple_table_specs"),
    "find_consecutive_primes": ("memt_qwen4.backbone.ple_offload", "find_consecutive_primes"),
    "get_no_placement_params": ("memt_qwen4.backbone.ple_offload", "get_no_placement_params"),
    "get_ple_zero_based_layer_indices": (
        "memt_qwen4.backbone.ple_offload",
        "get_ple_zero_based_layer_indices",
    ),
    "load_ple_index_map": ("memt_qwen4.backbone.ple_offload", "load_ple_index_map"),
    "plan_sharded_ple_load": ("memt_qwen4.backbone.ple_offload", "plan_sharded_ple_load"),
    "prepare_ple_forward_kwargs": (
        "memt_qwen4.backbone.ple_offload",
        "prepare_ple_forward_kwargs",
    ),
    "stream_load_ple_shards_into_tensor": (
        "memt_qwen4.backbone.ple_offload",
        "stream_load_ple_shards_into_tensor",
    ),
    "stream_read_ple_shards_raw": (
        "memt_qwen4.backbone.ple_offload",
        "stream_read_ple_shards_raw",
    ),
    # cache_policy.py
    "CONV_STATE_GDN_IDX": ("memt_qwen4.backbone.cache_policy", "CONV_STATE_GDN_IDX"),
    "CONV_STATE_PLE_CONV_IDX": ("memt_qwen4.backbone.cache_policy", "CONV_STATE_PLE_CONV_IDX"),
    "CONV_STATE_PLE_NGRAM_IDX": ("memt_qwen4.backbone.cache_policy", "CONV_STATE_PLE_NGRAM_IDX"),
    "DEFAULT_COMPRESSED_STREAM_NAME": (
        "memt_qwen4.backbone.cache_policy",
        "DEFAULT_COMPRESSED_STREAM_NAME",
    ),
    "RECURRENT_STATE_GDN_IDX": ("memt_qwen4.backbone.cache_policy", "RECURRENT_STATE_GDN_IDX"),
    "CachePolicyError": ("memt_qwen4.backbone.cache_policy", "CachePolicyError"),
    "CompressedAttentionCacheSlot": (
        "memt_qwen4.backbone.cache_policy",
        "CompressedAttentionCacheSlot",
    ),
    "HybridCacheInspection": ("memt_qwen4.backbone.cache_policy", "HybridCacheInspection"),
    "HybridCacheLayoutSpec": ("memt_qwen4.backbone.cache_policy", "HybridCacheLayoutSpec"),
    "HybridCachePolicyController": (
        "memt_qwen4.backbone.cache_policy",
        "HybridCachePolicyController",
    ),
    "LinearAttentionCacheSlot": (
        "memt_qwen4.backbone.cache_policy",
        "LinearAttentionCacheSlot",
    ),
    "LinearLayerCacheSpec": ("memt_qwen4.backbone.cache_policy", "LinearLayerCacheSpec"),
    "PurePythonHybridCache": ("memt_qwen4.backbone.cache_policy", "PurePythonHybridCache"),
    "QSALayerCacheSpec": ("memt_qwen4.backbone.cache_policy", "QSALayerCacheSpec"),
    "build_hybrid_cache_layout": (
        "memt_qwen4.backbone.cache_policy",
        "build_hybrid_cache_layout",
    ),
    "create_fresh_hybrid_cache": (
        "memt_qwen4.backbone.cache_policy",
        "create_fresh_hybrid_cache",
    ),
    "inspect_hybrid_cache": ("memt_qwen4.backbone.cache_policy", "inspect_hybrid_cache"),
    "reset_hybrid_cache": ("memt_qwen4.backbone.cache_policy", "reset_hybrid_cache"),
    # synthetic.py
    "SYNTHETIC_BACKBONE_REPO_ID": (
        "memt_qwen4.backbone.synthetic",
        "SYNTHETIC_BACKBONE_REPO_ID",
    ),
    "build_synthetic_qwen4_config": (
        "memt_qwen4.backbone.synthetic",
        "build_synthetic_qwen4_config",
    ),
    "build_synthetic_qwen4_model": (
        "memt_qwen4.backbone.synthetic",
        "build_synthetic_qwen4_model",
    ),
    "compute_default_mrope_section": (
        "memt_qwen4.backbone.synthetic",
        "compute_default_mrope_section",
    ),
    "to_hf_qwen4_text_config_dict": (
        "memt_qwen4.backbone.synthetic",
        "to_hf_qwen4_text_config_dict",
    ),
}

__all__ = [
    # adapter.py
    "DEFAULT_BNB_4BIT_SKIP_MODULES",
    "FORBIDDEN_ATTN_IMPLEMENTATIONS",
    "IGNORED_CHECKPOINT_KEY_PATTERNS",
    "IGNORED_CHECKPOINT_KEY_PREFIXES",
    "MIN_TRANSFORMERS_VERSION",
    "PLE_NO_PLACEMENT_PARAM",
    "BackboneAdapterError",
    "BackboneHookPlan",
    "HookAttachmentSpec",
    "HookContractError",
    "MemTHookController",
    "MemTQwen4MoeForCausalLM",
    "PretrainedLoadPlan",
    "build_hook_plan",
    "build_pretrained_load_plan",
    "filter_text_only_state_dict_keys",
    "has_accelerate",
    "has_bitsandbytes",
    "has_transformers",
    "is_ignored_text_only_key",
    "normalize_text_only_hf_config_dict",
    "parse_version_tuple",
    "require_transformers",
    "strip_non_text_keys",
    "validate_attn_implementation",
    "validate_pre_oproj_input_shape",
    "validate_self_attn_input_shape",
    # ple_offload.py
    "PLE_BYTES_PER_ELEM",
    "PLE_MERGED_KEY_RE",
    "PLE_NGRAM_PARAM_SUFFIX",
    "PLE_SAFETENSORS_DTYPES",
    "PLE_SHARD_KEY_RE",
    "PLEOffloadError",
    "PLEShardEntry",
    "PLEShardLoadPlan",
    "PLETableSpec",
    "build_ple_device_map",
    "compute_ple_layer_multipliers",
    "compute_ple_shard_row_ranges",
    "compute_ple_table_specs",
    "find_consecutive_primes",
    "get_no_placement_params",
    "get_ple_zero_based_layer_indices",
    "load_ple_index_map",
    "plan_sharded_ple_load",
    "prepare_ple_forward_kwargs",
    "stream_load_ple_shards_into_tensor",
    "stream_read_ple_shards_raw",
    # cache_policy.py
    "CONV_STATE_GDN_IDX",
    "CONV_STATE_PLE_CONV_IDX",
    "CONV_STATE_PLE_NGRAM_IDX",
    "DEFAULT_COMPRESSED_STREAM_NAME",
    "RECURRENT_STATE_GDN_IDX",
    "CachePolicyError",
    "CompressedAttentionCacheSlot",
    "HybridCacheInspection",
    "HybridCacheLayoutSpec",
    "HybridCachePolicyController",
    "LinearAttentionCacheSlot",
    "LinearLayerCacheSpec",
    "PurePythonHybridCache",
    "QSALayerCacheSpec",
    "build_hybrid_cache_layout",
    "create_fresh_hybrid_cache",
    "inspect_hybrid_cache",
    "reset_hybrid_cache",
    # synthetic.py
    "SYNTHETIC_BACKBONE_REPO_ID",
    "build_synthetic_qwen4_config",
    "build_synthetic_qwen4_model",
    "compute_default_mrope_section",
    "to_hf_qwen4_text_config_dict",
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
