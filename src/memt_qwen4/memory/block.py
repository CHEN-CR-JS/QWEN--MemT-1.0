"""Production PyTorch Qwen4MemoryBlock, Appendix B initialization, and adapter I/O.

Clean-room MIT implementation derived strictly from arXiv 2610.26825v3 and verified
public Hugging Face Qwen4MoeTextAttention weight layouts (per-head interleaved [q_h, gate_h]
q_proj and head-axis repeat_kv tiling). Safely importable without PyTorch on CPU DevBox.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from memt_qwen4.memory.gdn2 import (
    _HAS_TORCH,
    DEFAULT_CHUNK_TOKENS,
    WY_TILE_TOKENS,
    MemTRMSNormGated,
    _compute_dtype,
    _ModuleBase,
    _validate_eps_torch,
    _validate_tau_torch,
    memory_read_snapshot_torch,
    require_torch,
    stable_gdn2_chunk_wy_torch,
)
from memt_qwen4.memory.reference_math import compute_decay_bias_init
from memt_qwen4.snapshot import (
    read_safetensors_file,
    safetensor_record_to_torch,
    tensor_to_safetensor_record,
    write_safetensors_file,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _torch_checkpoint = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any

__all__ = [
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

ADAPTER_FORMAT: Final[str] = "memt-adapter-v1"
ADAPTER_KEY_TEMPLATE: Final[str] = "model.language_model.layers.{layer_idx}.self_attn.memt.{param_name}"
ADAPTER_KEY_REGEX: Final[re.Pattern[str]] = re.compile(
    r"\Amodel\.language_model\.layers\.(0|[1-9][0-9]*)\.self_attn\.memt\.([^\s\x00-\x1f\x7f]+)\Z"
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def expected_memory_block_param_count(
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    gate_rank: int,
    num_memory_experts: int = 1,
) -> int:
    """Compute exact parameter count for one Qwen4MemoryBlock layer.

    Canonical Qwen4-35B-A3B (2048, 16, 256, 256, 1) -> 45,093,136 params/layer
    (450,931,360 across 10 QSA layers).
    """
    for name, val in (
        ("hidden_size", hidden_size),
        ("num_heads", num_heads),
        ("head_dim", head_dim),
        ("gate_rank", gate_rank),
        ("num_memory_experts", num_memory_experts),
    ):
        if not _is_strict_int(val) or val < 1:
            raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    width = num_heads * head_dim
    per_expert = (
        hidden_size * (5 * width + 2 * gate_rank)
        + 2 * gate_rank * width
        + num_heads
        + width
        + head_dim
    )
    router = (hidden_size * num_memory_experts) if num_memory_experts > 1 else 0
    return num_memory_experts * per_expert + router


def format_adapter_key(layer_idx: int, param_name: str) -> str:
    """Format canonical MemT adapter .safetensors tensor key for a layer parameter."""
    if not _is_strict_int(layer_idx) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    if (
        not isinstance(param_name, str)
        or param_name == ""
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in param_name)
    ):
        raise ValueError(
            f"param_name must be a non-empty string without whitespace or control characters, "
            f"got {param_name!r}"
        )
    return ADAPTER_KEY_TEMPLATE.format(layer_idx=layer_idx, param_name=param_name)


def parse_adapter_key(key: str) -> tuple[int, str]:
    """Parse canonical MemT adapter key into (layer_idx, param_name)."""
    if not isinstance(key, str):
        raise ValueError(f"Adapter key must be str, got {type(key).__name__}")
    match = ADAPTER_KEY_REGEX.fullmatch(key)
    if match is None:
        raise ValueError(
            f"Invalid MemT adapter key {key!r}; expected pattern {ADAPTER_KEY_TEMPLATE!r}"
        )
    return int(match.group(1)), match.group(2)


class Qwen4MemoryBlock(_ModuleBase):
    """Parallel Stable GDN-2 parametric memory block attached to Qwen4 QSA layers.

    Reads post-attn_hyper_connection hidden states (B, T, hidden_size) and emits
    SoftCapSiLU-gated pre-o_proj readouts (B, T, num_heads * head_dim).
    Supports both single-expert (E=1, 45,093,136 params/layer, zero router params)
    and dense Mixture-of-States (E>1, dense write to all experts + dense softmax router).
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 16,
        head_dim: int = 256,
        gate_rank: int = 256,
        rms_norm_eps: float = 1e-6,
        output_gate_softcap_limit: float = 2.0,
        wy_tile_tokens: int = WY_TILE_TOKENS,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        num_memory_experts: int = 1,
        half_life_min: float = 2048.0,
        half_life_max: float = 32768.0,
        window_steps: int = 1,
        init_seed: int = 42,
    ) -> None:
        t = require_torch()
        super().__init__()

        for name, val in (
            ("hidden_size", hidden_size),
            ("num_heads", num_heads),
            ("head_dim", head_dim),
            ("gate_rank", gate_rank),
            ("wy_tile_tokens", wy_tile_tokens),
            ("chunk_tokens", chunk_tokens),
            ("num_memory_experts", num_memory_experts),
            ("window_steps", window_steps),
        ):
            if not _is_strict_int(val) or val < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
        feps = _validate_eps_torch(rms_norm_eps, "Qwen4MemoryBlock(rms_norm_eps)")
        ftau = _validate_tau_torch(
            output_gate_softcap_limit, "Qwen4MemoryBlock(output_gate_softcap_limit)"
        )
        for name, fval_raw in (
            ("half_life_min", half_life_min),
            ("half_life_max", half_life_max),
        ):
            if isinstance(fval_raw, bool) or not isinstance(fval_raw, (int, float)):
                raise ValueError(
                    f"{name} must be a finite positive number (not bool), got {fval_raw!r}"
                )
        try:
            hl_min = float(half_life_min)
            hl_max = float(half_life_max)
        except OverflowError as exc:
            raise ValueError(
                f"Invalid half-life bounds: ({half_life_min!r}, {half_life_max!r})"
            ) from exc
        if (
            not math.isfinite(hl_min)
            or not math.isfinite(hl_max)
            or hl_min <= 0.0
            or hl_min > hl_max
        ):
            raise ValueError(
                f"Invalid half-life bounds: ({half_life_min}, {half_life_max})"
            )

        self.hidden_size: int = int(hidden_size)
        self.num_heads: int = int(num_heads)
        self.head_dim: int = int(head_dim)
        self.width: int = self.num_heads * self.head_dim
        self.gate_rank: int = int(gate_rank)
        self.rms_norm_eps: float = feps
        self.output_gate_softcap_limit: float = ftau
        self.wy_tile_tokens: int = int(wy_tile_tokens)
        self.chunk_tokens: int = int(chunk_tokens)
        self.num_memory_experts: int = int(num_memory_experts)
        self.half_life_min: float = hl_min
        self.half_life_max: float = hl_max
        self.window_steps: int = int(window_steps)

        if self.num_memory_experts == 1:
            in_proj_out = 5 * self.width + 2 * self.gate_rank
            self.in_proj = nn.Linear(self.hidden_size, in_proj_out, bias=False)
            self.f_down = nn.Linear(self.gate_rank, self.width, bias=False)
            self.g_down = nn.Linear(self.gate_rank, self.width, bias=False)
            self.decay_scale_log = nn.Parameter(t.zeros(self.num_heads))
            self.decay_bias = nn.Parameter(t.empty(self.width))
            self.o_norm = MemTRMSNormGated(
                self.head_dim,
                eps=self.rms_norm_eps,
                output_gate_softcap_limit=self.output_gate_softcap_limit,
            )
            self.experts: Any = None
            self.route_u: Any = None
            self.reset_parameters(seed=init_seed)
        else:
            self.experts = nn.ModuleList(
                [
                    Qwen4MemoryBlock(
                        hidden_size=self.hidden_size,
                        num_heads=self.num_heads,
                        head_dim=self.head_dim,
                        gate_rank=self.gate_rank,
                        rms_norm_eps=self.rms_norm_eps,
                        output_gate_softcap_limit=self.output_gate_softcap_limit,
                        wy_tile_tokens=self.wy_tile_tokens,
                        chunk_tokens=self.chunk_tokens,
                        num_memory_experts=1,
                        half_life_min=self.half_life_min,
                        half_life_max=self.half_life_max,
                        window_steps=self.window_steps,
                        init_seed=init_seed + e,
                    )
                    for e in range(self.num_memory_experts)
                ]
            )
            self.route_u = nn.Linear(self.hidden_size, self.num_memory_experts, bias=False)
            if self.route_u.weight.device.type != "meta":
                nn.init.zeros_(self.route_u.weight)

    @classmethod
    def from_config(cls, config: Any, init_seed: int = 42) -> Qwen4MemoryBlock:
        """Construct Qwen4MemoryBlock from a MemTQwen4Config instance."""
        return cls(
            hidden_size=config.backbone.hidden_size,
            num_heads=config.memt.num_heads,
            head_dim=config.memt.head_dim,
            gate_rank=config.memt.gate_rank,
            rms_norm_eps=config.backbone.rms_norm_eps,
            output_gate_softcap_limit=config.memt.output_gate_softcap_limit,
            wy_tile_tokens=config.memt.wy_tile_tokens,
            chunk_tokens=config.memt.chunk_tokens,
            num_memory_experts=config.memt.num_memory_experts,
            half_life_min=config.memt.half_life_min,
            half_life_max=config.memt.half_life_max,
            window_steps=config.memt.window_steps,
            init_seed=init_seed,
        )

    def _init_gate_and_decay_params(self, seed: int) -> None:
        t = require_torch()
        w = self.width
        r = self.gate_rank
        dev = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype

        if dev.type == "meta":
            return

        gen = t.Generator(device="cpu").manual_seed(int(seed))
        with t.no_grad():
            erase_w = t.empty(
                (w, self.hidden_size), dtype=t.float32, device="cpu"
            ).normal_(0.0, 0.02, generator=gen)
            f_lat_w = t.empty(
                (r, self.hidden_size), dtype=t.float32, device="cpu"
            ).normal_(0.0, 0.02, generator=gen)
            g_lat_w = t.empty(
                (r, self.hidden_size), dtype=t.float32, device="cpu"
            ).normal_(0.0, 0.02, generator=gen)
            g_down_w = t.empty((w, r), dtype=t.float32, device="cpu").normal_(
                0.0, 0.001, generator=gen
            )

            # MemT Appendix B.1: write_proj initialized equal to erase_proj
            self.in_proj.weight[3 * w : 4 * w].copy_(erase_w.to(device=dev, dtype=dtype))
            self.in_proj.weight[4 * w : 5 * w].copy_(erase_w.to(device=dev, dtype=dtype))
            self.in_proj.weight[5 * w : 5 * w + r].copy_(f_lat_w.to(device=dev, dtype=dtype))
            self.in_proj.weight[5 * w + r :].copy_(g_lat_w.to(device=dev, dtype=dtype))

            self.f_down.weight.zero_()
            self.g_down.weight.copy_(
                g_down_w.to(device=self.g_down.weight.device, dtype=self.g_down.weight.dtype)
            )
            self.decay_scale_log.zero_()

            bias_vals = compute_decay_bias_init(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                half_life_min=self.half_life_min,
                half_life_max=self.half_life_max,
                seed=int(seed),
            )
            bias_tensor = t.tensor(
                bias_vals,
                dtype=self.decay_bias.dtype,
                device=self.decay_bias.device,
            )
            self.decay_bias.copy_(bias_tensor)
            self.o_norm.reset_parameters()

    def reset_parameters(self, seed: int = 42) -> None:
        """Initialize all parameters deterministically per MemT Appendix B.1–B.2."""
        t = require_torch()
        if self.num_memory_experts > 1:
            for idx, expert in enumerate(self.experts):
                expert.reset_parameters(seed=seed + idx)
            if self.route_u.weight.device.type != "meta":
                nn.init.zeros_(self.route_u.weight)
            return

        dev = self.in_proj.weight.device
        if dev.type == "meta":
            return

        gen = t.Generator(device="cpu").manual_seed(int(seed) + 10_007)
        with t.no_grad():
            qkv_w = t.empty(
                (3 * self.width, self.hidden_size), dtype=t.float32, device="cpu"
            ).normal_(0.0, 0.02, generator=gen)
            self.in_proj.weight[: 3 * self.width].copy_(
                qkv_w.to(device=dev, dtype=self.in_proj.weight.dtype)
            )
        self._init_gate_and_decay_params(seed=seed)

    def init_from_qwen4_attention(
        self,
        q_proj_weight: Tensor,
        k_proj_weight: Tensor,
        v_proj_weight: Tensor,
        seed: int = 42,
    ) -> None:
        """Appendix B.1–B.2 initialization from Qwen4MoeTextAttention projections.

        Correctly handles Qwen4's verified weight layouts:
        - `q_proj_weight`: per-head interleaved `[q_h, gate_h]` of shape `(H * 2 * d, hidden)`
          (extracts `reshape(H, 2, d, hidden)[:, 0, :, :].reshape(H * d, hidden)`), or
          already-extracted `(H * d, hidden)`.
        - `k_proj_weight` / `v_proj_weight`: GQA `(kv_heads * d, hidden)` tiled along the
          head axis via `reshape(kv_heads, d, hidden).repeat_interleave(H // kv_heads, dim=0)`.
        """
        t = require_torch()
        if self.num_memory_experts > 1:
            for idx, expert in enumerate(self.experts):
                expert.init_from_qwen4_attention(
                    q_proj_weight, k_proj_weight, v_proj_weight, seed=seed + idx
                )
            if self.route_u.weight.device.type != "meta":
                nn.init.zeros_(self.route_u.weight)
            return

        h = self.num_heads
        d = self.head_dim
        w = self.width
        hidden = self.hidden_size

        if q_proj_weight.ndim != 2 or q_proj_weight.shape[1] != hidden:
            raise ValueError(
                f"q_proj_weight must have shape ({2 * w}, {hidden}) or ({w}, {hidden}), "
                f"got {tuple(q_proj_weight.shape)}"
            )
        if q_proj_weight.shape[0] == 2 * w:
            q_extracted = (
                q_proj_weight.detach()
                .reshape(h, 2, d, hidden)[:, 0, :, :]
                .reshape(w, hidden)
            )
        elif q_proj_weight.shape[0] == w:
            q_extracted = q_proj_weight.detach()
        else:
            raise ValueError(
                f"q_proj_weight row count {q_proj_weight.shape[0]} must be "
                f"2*H*d ({2 * w}) or H*d ({w})"
            )

        def _tile_kv(kv_weight: Tensor, name: str) -> Tensor:
            if kv_weight.ndim != 2 or kv_weight.shape[1] != hidden:
                raise ValueError(
                    f"{name} must be 2D with in_features={hidden}, got {tuple(kv_weight.shape)}"
                )
            rows = int(kv_weight.shape[0])
            if rows % d != 0:
                raise ValueError(f"{name} row count {rows} is not divisible by head_dim={d}")
            kv_heads = rows // d
            if kv_heads < 1 or h % kv_heads != 0:
                raise ValueError(
                    f"{name} kv_heads={kv_heads} must divide num_heads={h}"
                )
            n_rep = h // kv_heads
            if n_rep == 1:
                return kv_weight.detach()
            return (
                kv_weight.detach()
                .reshape(kv_heads, d, hidden)
                .repeat_interleave(n_rep, dim=0)
                .reshape(w, hidden)
            )

        k_tiled = _tile_kv(k_proj_weight, "k_proj_weight")
        v_tiled = _tile_kv(v_proj_weight, "v_proj_weight")

        dev = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        with t.no_grad():
            self.in_proj.weight[:w].copy_(q_extracted.to(device=dev, dtype=dtype))
            self.in_proj.weight[w : 2 * w].copy_(k_tiled.to(device=dev, dtype=dtype))
            self.in_proj.weight[2 * w : 3 * w].copy_(v_tiled.to(device=dev, dtype=dtype))
        self._init_gate_and_decay_params(seed=seed)

    def allocate_empty_state(
        self,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
    ) -> Tensor:
        """Allocate zero FP32 memory state [B, H, d, d] (E=1) or [B, E, H, d, d] (E>1)."""
        t = require_torch()
        if not _is_strict_int(batch_size) or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
        target_dtype = t.float32 if dtype is None else dtype
        if device is None:
            first_param = next(self.parameters())
            device = first_param.device
        if self.num_memory_experts == 1:
            return t.zeros((batch_size, self.num_heads, self.head_dim, self.head_dim), dtype=target_dtype, device=device)
        return t.zeros(
            (batch_size, self.num_memory_experts, self.num_heads, self.head_dim, self.head_dim),
            dtype=target_dtype,
            device=device,
        )

    def _normalize_input_hidden(self, hidden_states: Tensor) -> tuple[Tensor, bool]:
        if hidden_states.ndim == 2:
            if int(hidden_states.shape[-1]) != self.hidden_size:
                raise ValueError(
                    f"hidden_states last dim {hidden_states.shape[-1]} != hidden_size {self.hidden_size}"
                )
            return hidden_states.unsqueeze(0), True
        if hidden_states.ndim == 3:
            if int(hidden_states.shape[-1]) != self.hidden_size:
                raise ValueError(
                    f"hidden_states last dim {hidden_states.shape[-1]} != hidden_size {self.hidden_size}"
                )
            return hidden_states, False
        raise ValueError(
            f"hidden_states must be 2D (T, H) or 3D (B, T, H), got {tuple(hidden_states.shape)}"
        )

    def _normalize_state_for_read(self, state: Tensor, batch_size: int) -> Tensor:
        if self.num_memory_experts == 1:
            expected_tail = (self.num_heads, self.head_dim, self.head_dim)
            if state.ndim == 3 and tuple(state.shape) == expected_tail:
                return state.unsqueeze(0)
            if state.ndim == 4 and tuple(state.shape[1:]) == expected_tail:
                if state.shape[0] not in (1, batch_size):
                    raise ValueError(
                        f"State batch dim {state.shape[0]} incompatible with batch_size={batch_size}"
                    )
                return state
            raise ValueError(
                f"Expected state shape [B|1, {self.num_heads}, {self.head_dim}, {self.head_dim}] "
                f"or [{self.num_heads}, {self.head_dim}, {self.head_dim}], got {tuple(state.shape)}"
            )

        expected_tail_mos = (
            self.num_memory_experts,
            self.num_heads,
            self.head_dim,
            self.head_dim,
        )
        if state.ndim == 4 and tuple(state.shape) == expected_tail_mos:
            return state.unsqueeze(0)
        if state.ndim == 5 and tuple(state.shape[1:]) == expected_tail_mos:
            if state.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"MoS state batch dim {state.shape[0]} incompatible with batch_size={batch_size}"
                )
            return state
        raise ValueError(
            f"Expected MoS state shape [B|1, {self.num_memory_experts}, {self.num_heads}, "
            f"{self.head_dim}, {self.head_dim}], got {tuple(state.shape)}"
        )

    def forward_read(self, hidden_states: Tensor, state: Tensor | None) -> Tensor:
        """Read from frozen memory snapshot M_0 using full fused QKV GEMM for BF16 bit-parity."""
        t = require_torch()
        x, squeeze_batch = self._normalize_input_hidden(hidden_states)
        bsz, seq_len, _ = x.shape

        if state is None:
            zeros = t.zeros((bsz, seq_len, self.width), dtype=x.dtype, device=x.device)
            return zeros.squeeze(0) if squeeze_batch else zeros

        norm_state = self._normalize_state_for_read(state, bsz)

        if self.num_memory_experts == 1:
            w = self.width
            r = self.gate_rank
            w_dtype = self.in_proj.weight.dtype
            x_proj = x if x.dtype == w_dtype else x.to(dtype=w_dtype)
            # Full fused QKV GEMM preserves exact BF16 rounding bit-parity with forward_commit.
            qkv = F.linear(x_proj, self.in_proj.weight[: 3 * w])
            q = qkv[..., :w].reshape(bsz, seq_len, self.num_heads, self.head_dim)
            g_latent = F.linear(x_proj, self.in_proj.weight[5 * w + r :])
            g_in = g_latent if g_latent.dtype == self.g_down.weight.dtype else g_latent.to(
                dtype=self.g_down.weight.dtype
            )
            g = self.g_down(g_in).reshape(bsz, seq_len, self.num_heads, self.head_dim)
            out = (
                memory_read_snapshot_torch(
                    norm_state,
                    q,
                    g,
                    self.o_norm,
                    eps=self.rms_norm_eps,
                    tau=self.output_gate_softcap_limit,
                )
                .reshape(bsz, seq_len, w)
                .to(dtype=x.dtype)
            )
            return out.squeeze(0) if squeeze_batch else out

        # Mixture-of-States (E > 1): dense read across all experts + dense softmax router.
        comp_dtype = _compute_dtype(x.dtype)
        expert_outs = t.stack(
            [exp.forward_read(x, norm_state[:, e]) for e, exp in enumerate(self.experts)],
            dim=-2,
        )
        x_route = x if x.dtype == self.route_u.weight.dtype else x.to(dtype=self.route_u.weight.dtype)
        alpha = F.softmax(self.route_u(x_route).to(comp_dtype), dim=-1)
        out = (expert_outs.to(comp_dtype) * alpha.unsqueeze(-1)).sum(dim=-2).to(x.dtype)
        return out.squeeze(0) if squeeze_batch else out

    def forward_commit(
        self,
        hidden_states: Tensor,
        state: Tensor | None,
        window_steps: int | None = None,
        chunk_tokens: int | None = None,
        use_checkpoint: bool | None = None,
    ) -> Tensor:
        """Commit hidden states into dynamic memory state via chunked WY + windowed checkpointing."""
        t = require_torch()
        x, _ = self._normalize_input_hidden(hidden_states)
        bsz, seq_len, _ = x.shape

        win_steps = self.window_steps if window_steps is None else window_steps
        chk_tokens = self.chunk_tokens if chunk_tokens is None else chunk_tokens
        do_ckpt = self.training if use_checkpoint is None else use_checkpoint

        if not _is_strict_int(win_steps) or win_steps < 1:
            raise ValueError(f"window_steps must be an integer >= 1, got {win_steps!r}")
        if not _is_strict_int(chk_tokens) or chk_tokens < 1:
            raise ValueError(f"chunk_tokens must be an integer >= 1, got {chk_tokens!r}")

        comp_dtype = _compute_dtype(x.dtype)
        if state is not None and state.dtype == t.float64:
            comp_dtype = t.float64

        unbatched_state = False
        if state is None:
            cur_state = self.allocate_empty_state(
                batch_size=bsz, device=x.device, dtype=comp_dtype
            )
        else:
            if self.num_memory_experts == 1 and state.ndim == 3:
                unbatched_state = True
            elif self.num_memory_experts > 1 and state.ndim == 4:
                unbatched_state = True
            norm_state = self._normalize_state_for_read(state, bsz).to(
                device=x.device, dtype=comp_dtype
            )
            if norm_state.shape[0] == 1 and bsz > 1:
                cur_state = norm_state.expand(bsz, *norm_state.shape[1:]).clone()
                unbatched_state = False
            else:
                cur_state = norm_state

        if seq_len == 0:
            res = cur_state.clone()
            return res.squeeze(0) if unbatched_state and bsz == 1 else res

        if self.num_memory_experts > 1:
            updated_experts = [
                exp.forward_commit(
                    x,
                    cur_state[:, e],
                    window_steps=win_steps,
                    chunk_tokens=chk_tokens,
                    use_checkpoint=do_ckpt,
                )
                for e, exp in enumerate(self.experts)
            ]
            stacked = t.stack(updated_experts, dim=1)
            return stacked.squeeze(0) if unbatched_state and bsz == 1 else stacked

        w = self.width
        r = self.gate_rank
        h = self.num_heads
        d = self.head_dim
        window_tokens = chk_tokens * win_steps

        def _commit_window(st_in: Tensor, x_win: Tensor) -> Tensor:
            win_len = int(x_win.shape[1])
            s_local = st_in
            for c_start in range(0, win_len, chk_tokens):
                c_end = min(c_start + chk_tokens, win_len)
                x_step = x_win[:, c_start:c_end, :]
                t_step = int(x_step.shape[1])
                w_dtype = self.in_proj.weight.dtype
                x_proj = x_step if x_step.dtype == w_dtype else x_step.to(dtype=w_dtype)

                # Full fused QKV GEMM preserves exact BF16 rounding bit-parity with forward_read.
                qkv = F.linear(x_proj, self.in_proj.weight[: 3 * w])
                k_t = qkv[..., w : 2 * w].reshape(bsz, t_step, h, d).transpose(1, 2)
                v_t = qkv[..., 2 * w : 3 * w].reshape(bsz, t_step, h, d).transpose(1, 2)

                gate_proj = F.linear(x_proj, self.in_proj.weight[3 * w : 5 * w + r])
                erase_t = gate_proj[..., :w].reshape(bsz, t_step, h, d).transpose(1, 2)
                write_t = gate_proj[..., w : 2 * w].reshape(bsz, t_step, h, d).transpose(1, 2)
                f_lat = gate_proj[..., 2 * w :]
                f_in = f_lat if f_lat.dtype == self.f_down.weight.dtype else f_lat.to(
                    dtype=self.f_down.weight.dtype
                )
                decay_preact = self.f_down(f_in).reshape(bsz, t_step, h, d).transpose(1, 2)

                scale = t.exp(self.decay_scale_log.to(comp_dtype)).view(1, h, 1, 1)
                bias = self.decay_bias.to(comp_dtype).view(1, h, 1, d)
                log_decay = -scale * F.softplus(decay_preact.to(comp_dtype) + bias)

                s_local = stable_gdn2_chunk_wy_torch(
                    s_local,
                    k_t,
                    v_t,
                    erase_t,
                    write_t,
                    log_decay,
                    wy_tile_tokens=self.wy_tile_tokens,
                    eps=self.rms_norm_eps,
                )
            return s_local

        params_require_grad = any(p.requires_grad for p in self.parameters())
        for w_start in range(0, seq_len, window_tokens):
            w_end = min(w_start + window_tokens, seq_len)
            x_win = x[:, w_start:w_end, :]
            should_ckpt = (
                bool(do_ckpt)
                and t.is_grad_enabled()
                and (params_require_grad or cur_state.requires_grad or x_win.requires_grad)
            )
            if should_ckpt:
                cur_state = _torch_checkpoint(
                    _commit_window,
                    cur_state,
                    x_win,
                    use_reentrant=False,
                )
            else:
                cur_state = _commit_window(cur_state, x_win)

        return cur_state.squeeze(0) if unbatched_state and bsz == 1 else cur_state

    def parameter_groups(self, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        """Split trainable parameters into decay vs zero-weight-decay (decay_bias, decay_scale_log)."""
        decay_params: list[Any] = []
        no_decay_params: list[Any] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            leaf = name.rsplit(".", maxsplit=1)[-1]
            if leaf in ("decay_bias", "decay_scale_log"):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": float(weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def param_count(self) -> int:
        """Exact count of parameters owned by this Qwen4MemoryBlock."""
        return sum(int(p.numel()) for p in self.parameters())


def collect_memory_parameter_groups(
    blocks: Mapping[int, Qwen4MemoryBlock] | Sequence[Qwen4MemoryBlock],
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Aggregate optimizer parameter groups across all Qwen4MemoryBlock layers."""
    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    block_iter = (
        [blocks[idx] for idx in sorted(blocks.keys())]
        if isinstance(blocks, Mapping)
        else list(blocks)
    )
    for blk in block_iter:
        groups = blk.parameter_groups(weight_decay=weight_decay)
        decay_params.extend(groups[0]["params"])
        no_decay_params.extend(groups[1]["params"])
    return [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def _has_safetensors_torch() -> bool:
    try:
        import safetensors.torch  # noqa: F401
    except ImportError:
        return False
    return True


def save_memt_adapter(
    blocks: Mapping[int, Qwen4MemoryBlock],
    config: Any,
    path: str | Path,
    dtype: Any = None,
    *,
    use_pure_python: bool = False,
) -> dict[str, Any]:
    """Save modular MemT-1.0 adapter weights to a .safetensors checkpoint atomically.

    Uses exact tensor naming `model.language_model.layers.{layer_idx}.self_attn.memt.{param_name}`.
    """
    require_torch()
    if not isinstance(blocks, Mapping) or len(blocks) == 0:
        raise ValueError("blocks must be a non-empty mapping of layer_idx -> Qwen4MemoryBlock")

    for layer_idx in blocks:
        if not _is_strict_int(layer_idx) or layer_idx < 0:
            raise ValueError(
                f"Adapter layer index must be a non-negative integer (not bool), got {layer_idx!r}"
            )

    sorted_layers = sorted(blocks.keys())
    tensors: dict[str, Tensor] = {}
    total_params = 0

    for layer_idx in sorted_layers:
        blk = blocks[layer_idx]
        for param_name, param in sorted(blk.named_parameters()):
            if param.device.type == "meta":
                raise ValueError(
                    f"Cannot save meta-device parameter "
                    f"{format_adapter_key(layer_idx, param_name)!r}"
                )
            key = format_adapter_key(layer_idx, param_name)
            t_out = param.detach().to(device="cpu")
            if dtype is not None:
                t_out = t_out.to(dtype=dtype)
            tensors[key] = t_out.contiguous()
            total_params += int(t_out.numel())

    first_blk = blocks[sorted_layers[0]]
    metadata: dict[str, str] = {
        "format": ADAPTER_FORMAT,
        "layer_indices": ",".join(str(i) for i in sorted_layers),
        "num_params": str(total_params),
        "num_heads": str(getattr(getattr(config, "memt", None), "num_heads", first_blk.num_heads)),
        "head_dim": str(getattr(getattr(config, "memt", None), "head_dim", first_blk.head_dim)),
        "gate_rank": str(getattr(getattr(config, "memt", None), "gate_rank", first_blk.gate_rank)),
        "num_memory_experts": str(
            getattr(
                getattr(config, "memt", None),
                "num_memory_experts",
                first_blk.num_memory_experts,
            )
        ),
        "gdn_version": str(getattr(getattr(config, "memt", None), "gdn_version", "stable_gdn2")),
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if not use_pure_python and _has_safetensors_torch():
        from safetensors.torch import save_file as st_save_file  # type: ignore[import-not-found]

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
            st_save_file(tensors, str(tmp_path), metadata=metadata)
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        file_size = target.stat().st_size
        return {
            "path": str(target),
            "format": ADAPTER_FORMAT,
            "backend": "safetensors.torch",
            "layers": sorted_layers,
            "num_tensors": len(tensors),
            "num_params": total_params,
            "total_bytes": file_size,
            "metadata": metadata,
        }

    records = {key: tensor_to_safetensor_record(ten) for key, ten in tensors.items()}
    summary = write_safetensors_file(target, records, metadata=metadata, atomic=True)
    summary["format"] = ADAPTER_FORMAT
    summary["backend"] = "pure_python"
    summary["layers"] = sorted_layers
    summary["num_params"] = total_params
    return summary


def load_memt_adapter(
    blocks: Mapping[int, Qwen4MemoryBlock],
    path: str | Path,
    strict: bool = True,
    map_location: str | Any = "cpu",
    *,
    use_pure_python: bool = False,
) -> dict[str, Any]:
    """Load MemT-1.0 adapter weights transactionally into existing Qwen4MemoryBlock modules."""
    t = require_torch()
    if not isinstance(blocks, Mapping) or len(blocks) == 0:
        raise ValueError("blocks must be a non-empty mapping of layer_idx -> Qwen4MemoryBlock")

    for layer_idx in blocks:
        if not _is_strict_int(layer_idx) or layer_idx < 0:
            raise ValueError(
                f"Adapter layer index must be a non-negative integer (not bool), got {layer_idx!r}"
            )

    if isinstance(map_location, bool):
        raise ValueError(
            f"map_location must be a valid device specifier (not bool), got {map_location!r}"
        )
    if (
        str(map_location).split(":", 1)[0] == "meta"
        or getattr(map_location, "type", None) == "meta"
    ):
        raise ValueError(
            "Cannot load MemT adapter weights onto map_location='meta'; "
            "specify 'cpu' or a concrete accelerator device"
        )

    file_path = Path(path)
    loaded_tensors: dict[str, Tensor] = {}
    metadata: dict[str, str] = {}

    if not use_pure_python and _has_safetensors_torch():
        from safetensors import safe_open  # type: ignore[import-not-found]

        st_device: int | str = (
            map_location
            if (isinstance(map_location, int) and not isinstance(map_location, bool))
            else str(map_location)
        )
        try:
            with safe_open(str(file_path), framework="pt", device=st_device) as handle:
                raw_meta = handle.metadata()
                if raw_meta is not None:
                    metadata = {str(k): str(v) for k, v in raw_meta.items()}
                for key in handle.keys():
                    loaded_tensors[str(key)] = handle.get_tensor(key)
        except Exception as exc:
            raise ValueError(f"Failed to read MemT adapter checkpoint '{file_path}': {exc}") from exc
    else:
        records, metadata = read_safetensors_file(file_path)
        for key, rec in records.items():
            loaded_tensors[key] = safetensor_record_to_torch(rec, device=map_location)

    # Validate every key conforms to canonical ADAPTER_KEY_REGEX.
    for key in loaded_tensors:
        parse_adapter_key(key)

    expected_params: dict[str, Any] = {}
    for layer_idx, blk in blocks.items():
        for param_name, param in blk.named_parameters():
            expected_params[format_adapter_key(layer_idx, param_name)] = param

    expected_keys = set(expected_params.keys())
    loaded_keys = set(loaded_tensors.keys())
    missing_keys = sorted(expected_keys - loaded_keys)
    unexpected_keys = sorted(loaded_keys - expected_keys)

    if strict and (missing_keys or unexpected_keys):
        raise ValueError(
            f"MemT adapter key mismatch for '{file_path}': "
            f"missing={missing_keys}, unexpected={unexpected_keys}"
        )

    # Validate target device (no meta tensors) and exact tensor shapes BEFORE mutating any parameter.
    matched_keys = sorted(expected_keys & loaded_keys)
    for key in matched_keys:
        param = expected_params[key]
        if param.device.type == "meta":
            raise ValueError(
                f"Cannot load MemT adapter weights into meta-device parameter {key!r}; "
                f"materialize target Qwen4MemoryBlock on CPU or CUDA first"
            )
        src = loaded_tensors[key]
        if tuple(src.shape) != tuple(param.shape):
            raise ValueError(
                f"Shape mismatch for adapter key {key!r}: "
                f"checkpoint has {tuple(src.shape)}, target expects {tuple(param.shape)}"
            )

    loaded_layers: set[int] = set()
    with t.no_grad():
        for key in matched_keys:
            param = expected_params[key]
            src = loaded_tensors[key]
            param.copy_(src.to(device=param.device, dtype=param.dtype))
            layer_idx, _ = parse_adapter_key(key)
            loaded_layers.add(layer_idx)

    return {
        "loaded_layers": sorted(loaded_layers),
        "loaded_keys": len(matched_keys),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "metadata": metadata,
    }


# Keep explicit reference so static analyzers recognize internal torch flag export if probed.
_TORCH_AVAILABLE: Final[bool] = _HAS_TORCH
