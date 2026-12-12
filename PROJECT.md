# Project: QWEN--MemT-1.0 (`MemT-1.0` Parametric Memory Adaptation for `Qwen/Qwen4-35B-A3B`)

> **Authoritative Architecture Specification** — Clean-room MIT adaptation design for **MemT-1.0** (`arXiv:2610.26825v3`) targeting **`Qwen/Qwen4-35B-A3B`** and **`Qwen/Qwen4-35B-A3B-FP8`** with Google Colab GPU orchestration (Method 2A) and 30 TB Google Drive storage.

---

## Architecture

### Core Adaptation Principle
- **Target Backbone**: **`Qwen/Qwen4-35B-A3B`** (Apache-2.0, released Dec 3–4, 2026, `model_type="qwen4_moe"`, `Qwen4MoeForConditionalGeneration`, text-only loadable via `Qwen4MoeForCausalLM`) and official FP8 sibling **`Qwen/Qwen4-35B-A3B-FP8`**. (`MemTensor/MemT-1.0-Nano` already ships on `Qwen3.6-35B-A3B` / `qwen3_5_moe` and is **inference-only** with zero training code.)
- **Clean-Room MIT Implementation**: All code in `CHEN-CR-JS/QWEN--MemT-1.0` is cleanly implemented from the published mathematical specification (arXiv `2610.26825v3`) and public Hugging Face `transformers >= 5.27.1` / `Qwen4` / `SGLang >= 1.0.0` APIs, keeping the repository cleanly under its existing **MIT License** (avoiding copying upstream `MemTensor/MemT-1.0` PolyForm Noncommercial 1.0.0 code) while maintaining 100% mathematical and wire-format compatibility (`memt-memory-v1` `.safetensors` snapshots, ~902 MB `memt_block.safetensors` adapter weights).
- **Exact Hook Geometry**: Despite Qwen4's 4-stream Hyper-Connections (`hc_count=4`, `8192`-d), Layer-2 PLE N-gram table (20.48B params), and Qwen Sparse Attention (QSA), inside all **10 QSA layers** (`idx in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`):
  1. `attn_hyper_connection` mixes the 4 streams down to a **single-stream normalized hidden state** `hidden_states: (B, T, 2048)` entering `self_attn`.
  2. `self_attn` computes sigmoid-gated attention output `attn_output * sigmoid(gate)` of shape `(B, T, 16 * 256 = 4096)` immediately before `o_proj(4096 -> 2048)`.
  3. Therefore, `Qwen4MemoryBlock` (45,093,136 params/layer × 10 = **450,931,360 trainable params**, ~902 MB BF16 adapter-only, **40 MiB** FP32 dynamic state `[1, 16, 256, 256]` × 10) attaches **in parallel with `self_attn`**: reading post-`attn_hyper_connection` `(B, T, 2048)` and adding its `SoftCapSiLU(τ=2.0)`-gated readout `(B, T, 4096)` **immediately pre-`o_proj`**, letting frozen `o_proj` + `attn_hyper_connection` inject memory into all 4 residual streams.
- **Frozen Backbone + Modular Adapter**: All ~56B backbone weights (`Qwen4` core + 20.48B CPU-resident PLE + MoE) stay strictly frozen while gradients flow through backbone layers to train only the 451M Hyper Memory parameters (~902 MB BF16 checkpoint).
- **Dual-Environment Execution Model (DevBox + Google Colab GPU)**:
  - **Local DevBox** (2 vCPU, 7.8 GiB RAM, no GPU, Python 3.12.16, `pytest`/`ruff`/`mypy`, strict DNS allowlist `github.com`/`api.github.com`/`www.googleapis.com`/`drive.googleapis.com`, zero ML packages installed): owns all software engineering, pure-Python math/protocol/serialization/data/eval/notebook/CLI production modules, static analysis (`ruff`/`mypy`), and full pure-Python unit & E2E verification.
  - **Google Colab GPU — Method 2A Selected (Blocker B2 RESOLVED 2026-12-11T17:50Z; Refined to Method 2A 2026-12-11T18:57Z)**:
    - **Default Primary Autonomous Path (Method 2A)**: Local Desktop Antigravity (Local mode — zero GPU burn during coding/analysis) + **Colab Hosted MCP (`serverUrl: "https://colaboratory.googleapis.com/mcp"`)** / **`google-colab-cli`** (`colaboratory` OAuth scope + GCP `colaboratory.googleapis.com` API enabled), provisioning GPU runtimes strictly on demand (`create_runtime` → Drive sync → `delete_runtime` + inner `runtime.unassign()`), with Colab Terminal `agy` documented as secondary option:
      1. **300s MCP Timeout Mitigation**: Async detached launcher (`setsid`/subprocess writing `pid`, `status.json`, `events.jsonl`, `stdout.log`) + non-blocking status poller & log tailer so long training jobs are NEVER interrupted by Colab MCP `execute_code`'s 300-second stream limit.
      2. **Double-Layer GPU Quota-Leak Protection**: Inner runtime `try/except BaseException/finally` + deterministic Drive flush (`drive.flush_and_unmount()` / Drive REST API HTTP-200 commit) + unconditional `google.colab.runtime.unassign()`, PLUS outer caller-side `try/finally` issuing Colab MCP `delete_runtime` / `google-colab-cli` teardown + watchdog.
      3. **Turnkey Method 2A Local Handoff Kit** checked into repo (`docs/COLAB_AUTO_SETUP.md`, `.agents/skills/colab-autonomous-gpu/SKILL.md`, `configs/colab_mcp_config.example.json` using `"serverUrl": "https://colaboratory.googleapis.com/mcp"`, `scripts/colab_headless_run.py`) for zero-friction agent takeover on Local Desktop.
    - **Visual / Fallback Path**: Retain all 4 self-contained `.ipynb` notebooks synced to `Colab Notebooks` (`1ecnariWpc19q9OFng30rHOs7dvMzGGu3`, MIME `application/vnd.google.colaboratory`) and GitHub `CHEN-CR-JS/QWEN--MemT-1.0`.
  - **Google Drive Project Folders (Blocker B1 UNBLOCKED 2026-12-11T17:28Z — full read/write verified via `gdrive` CLI)**:
    - Project artifact folder `QWEN--MemT-1.0`: `1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L` (datasets, wheels, ~902 MB MemT checkpoints, benchmark/eval telemetry JSONs & logs).
    - `Colab Notebooks` folder: `1ecnariWpc19q9OFng30rHOs7dvMzGGu3` (target for uploading generated `.ipynb` notebooks with MIME `application/vnd.google.colaboratory` for 1-click launch in Google Colab!).
  - **All Blockers Resolved (B1 + B2)**: Zero open user blockers; proceed autonomously through M1–M6, full E2E verification, git push, and Google Drive sync.

### Data & Module Flow
```
[M1: Config / Validator / Snapshot Codec / Reference & PyTorch Stable GDN-2 Qwen4MemoryBlock]
        │                                                            │
        ▼                                                            ▼
[M2: Qwen4 Backbone Adapter + Tokenizer/Chat +               [M5: Colab Ops + Watchdog +
     3-State Cache/PLE Isolation + MemTQwen4Session +             Transfer Benchmark + Drive Sync +
     Synthetic 5M Qwen4 Proxy + SGLang >=1.0 Adapter]             Turnkey .ipynb Notebook Suite]
        │                                                            │
        ▼                                                            │
[M3: Trajectory Data Pipeline + Packed EOS Isolation +               │
     Stage 1 CPT & Stage 2 Top-64 KL Distillation Trainer]           │
        │                                                            │
        └──────────────────────────┬─────────────────────────────────┘
                                   ▼
            [M4: Evaluation Harness + Memory Benchmarks + Unified CLI + README]
                                   │
                                   ▼
            [M6: Final Milestone — Phase 1 E2E Tiers 1-4 + Phase 2 Tier 5 Hardening]
                     ▲
                     │ (TEST_READY.md)
            [Parallel E2E Testing Track Orchestrator — Opaque-Box Tiers 1-4 in tests/e2e/]
```

---

## Code Layout

Every module has strict exclusive write ownership by milestone (never put source/tests/data inside `.agents/teamwork/`):

```text
/home/antigravity/CHEN-CR-JS/QWEN--MemT-1.0/
├── PROJECT.md                              # Project Orchestrator (this file)
├── TEST_INFRA.md                           # E2E Testing Track Orchestrator
├── TEST_READY.md                           # E2E Testing Track Orchestrator (completion signal)
├── .gitignore                              # M4 (strictly blocks .agents/teamwork/, weights/datasets/caches/logs/drafts from GitHub!)
├── LICENSE                                 # Existing MIT license
├── README.md                               # M4 (clean-room MIT attribution to MemTensor/MemT-1.0 & arXiv:2610.26825v3, NOT a fork; HF for trained weights; Method 2A local zero-bloat & 1-click Colab links)
├── pyproject.toml                          # M1 (package metadata, optional deps [torch,colab,dev], CLI entrypoints)
├── configs/                                # M1
│   ├── qwen4_35b_a3b_memt.json             # Canonical verified Qwen/Qwen4-35B-A3B + MemT-1.0 config
│   ├── qwen4_35b_a3b_fp8_memt.json         # Official Qwen/Qwen4-35B-A3B-FP8 + MemT-1.0 config
│   └── qwen4_tiny_synthetic_memt.json      # ~5M-param synthetic Qwen4 config for zero-CU testing
├── src/memt_qwen4/
│   ├── __init__.py                         # M1 (public package exports & version)
│   ├── config.py                           # M1 (Qwen4BackboneSpec, MemTConfig, MemTQwen4Config, validation, Colab VRAM/RAM planner)
│   ├── snapshot.py                         # M1 (pure-Python memt-memory-v1 .safetensors codec + SHA-256 snapshot_identity)
│   ├── memory/                             # M1
│   │   ├── __init__.py
│   │   ├── reference_math.py               # Pure-Python reference Stable GDN-2, WY tile=64, SoftCapSiLU, RMSNorm, init & gradcheck
│   │   ├── state.py                        # Dynamic Local Memory State pool & FP32 [1,H,K,V] manager (pure-Python + PyTorch)
│   │   ├── gdn2.py                         # Differentiable PyTorch Stable GDN-2 chunked WY + windowed autograd (+ optional FLA/Triton)
│   │   └── block.py                        # PyTorch Qwen4MemoryBlock (451M/10L, fused QKV parity, App B init, MoS option, adapter save/load)
│   ├── backbone/                           # M2
│   │   ├── __init__.py
│   │   ├── adapter.py                      # MemTQwen4MoeForCausalLM (transformers>=5.27.1, post-HC/pre-o_proj hooks, BF16/FP8/4-bit)
│   │   ├── ple_offload.py                  # CPU PLE _no_placement_params + memory-safe sharded PLE loader (avoids 82GB concat OOM)
│   │   ├── cache_policy.py                 # 3-state DynamicCache (GDN conv + PLE conv + PLE n-gram + QSA compressed) chunk reset
│   │   └── synthetic.py                    # ~5M-param synthetic Qwen4MoeForCausalLM builder (100% architectural fidelity)
│   ├── tokenizer.py                        # M2 (dual tokenizer-compat/ & root tiktoken support, reasoning_effort, <think>/tool parser)
│   ├── session.py                          # M2 (MemTQwen4Session: chat, ingest, commit_history, save/load_state, memory_read, reset)
│   ├── sglang_adapter/                     # M2
│   │   ├── __init__.py
│   │   └── qwen4_exp.py                    # SGLang >= 1.0.0 Qwen4ExpForConditionalGeneration MemT hook/config/validation contract
│   ├── data/                               # M3
│   │   ├── __init__.py
│   │   ├── chunking.py                     # 2048-token chunker, unified (history, query, response) format, EOS=248046 PLE boundary isolation
│   │   └── synthetic_datasets.py           # Deterministic synthetic memory dataset generator (recall, update, rule, abstention, doc QA)
│   ├── training/                           # M3
│   │   ├── __init__.py
│   │   ├── losses.py                       # Stage 1 CPT CE + Stage 2 Top-64 (T=1.0) Forward KL distillation (pure-Python ref + PyTorch)
│   │   ├── schedule.py                     # WSD LR schedule (warmup/constant/cosine), param groups (decay_bias/scale wd=0)
│   │   ├── teacher_cache.py                # Offline Top-64 teacher logit cache writer/reader (eliminates dual-model Colab VRAM)
│   │   └── trainer.py                      # Frozen-backbone MemTTrainer (CPT + PT, grad ckpt, windowed GDN-2, ~902MB Drive resume)
│   ├── eval/                               # M4
│   │   ├── __init__.py
│   │   ├── metrics.py                      # Pure-Python exact/token-F1/update/abstention/rule/regression/efficiency scorers
│   │   ├── benchmarks.py                   # Memory smoke suite ("kitten named memmy"), multi-turn/long-doc suite, ablation runner
│   │   └── runner.py                       # Unified evaluation & profiling runner (TTFT, commit latency, peak VRAM, 40 MiB state verify)
│   ├── cli.py                              # M4 (unified CLI: validate-config, plan-resources, prepare-data, train, eval, inspect-snapshot, etc.)
│   ├── __main__.py                         # M4 (`python -m memt_qwen4`)
│   └── colab/                              # M5
│       ├── __init__.py
│       ├── controller.py                   # Single-cell subprocess runner, wall-clock/stall watchdog, Drive flush, unconditional runtime.unassign()
│       ├── headless_runner.py              # Option 2 first-class Colab MCP (300s-safe async launch/poll/tail) + google-colab-cli + agy + outer delete_runtime guard
│       ├── benchmark.py                    # Drive FUSE vs Drive API vs GitHub vs HF Hub (hf_xet/hf_transfer) transfer benchmark & analyzer
│       ├── drive_sync.py                   # `gdrive` CLI wrapper for folders 1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L & 1ecnariWpc19q9OFng30rHOs7dvMzGGu3 + scope diagnostics
│       └── notebook_builder.py             # Pure-Python JSON nbformat v4 generator + schema/AST/safety validator for all 4 Colab notebooks
├── configs/colab_mcp_config.example.json   # M5 (Hosted Colab MCP https://colaboratory.googleapis.com/mcp example config)
├── docs/                                   # M5
│   └── COLAB_AUTO_SETUP.md                 # Zero-friction Local Antigravity (Colab MCP / google-colab-cli) & Colab Terminal (agy) handoff guide
├── .agents/skills/colab-autonomous-gpu/    # M5 (checked-in Antigravity project skill — OUTSIDE .agents/teamwork/!)
│   └── SKILL.md                            # Autonomous GPU orchestration skill for local desktop / Colab Terminal takeover
├── notebooks/                              # M5 (generated & validated turnkey Colab notebooks, also synced to Drive Colab Notebooks)
│   ├── 00_infra_benchmark.ipynb            # <0.01 CU Colab CPU transfer-speed & VM probe
│   ├── 01_verify_and_smoke_test.ipynb      # PyTorch + synthetic Qwen4 + live Qwen4 config verification
│   ├── 02_train_memt_qwen4.ipynb           # Auto-SKU GPU training (G4/A100-80/H100/A100-40) + ~902MB Drive checkpoints + auto-unassign
│   └── 03_eval_memt_qwen4.ipynb            # Trained adapter evaluation + snapshot test + report upload + auto-unassign
├── scripts/                                # M5
│   ├── colab_bootstrap.sh                  # Fast Colab environment setup (uv venv, Drive wheel cache, HF_XET_HIGH_PERFORMANCE)
│   └── colab_headless_run.py               # Headless CLI runner for Colab MCP / google-colab-cli / Colab Terminal agy with 300s-safe async + double teardown
└── tests/
    ├── unit/                               # M1–M5 unit tests (`test_m1_*.py` .. `test_m5_*.py`)
    └── e2e/                                # E2E Testing Track Orchestrator (Tiers 1–4 + Tier 5 adversarial)
```

---

## Feature Inventory

Every feature discovered during Step 0 Survey and required by `ORIGINAL_REQUEST.md` is assigned below (ZERO unassigned features):

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Exact `Qwen/Qwen4-35B-A3B` & `-FP8` Config Schema & Trap Guards | Verified release params (`num_experts=256, top_k=8, hc_count=4, hc_lowrank=256, indexer_head_dim=128, ple_layer_ids=[2], ngram_vocab_size_base=10_000_000, split_ngram_parts=128, output_gate_type="sigmoid"`, `max_position_embeddings=1048576`, `eos_token_id=[248046, 248044]`); rejects `transformers` class-default mismatch, `flash_attention_2`, and `output_gate_type` collision with MemT `"silu"`; normalizes `"full_attention"` ↔ `"indexed_attention"`. | M1 | survey_qwen_2, ORIGINAL_REQUEST |
| F2 | Colab GPU/RAM Resource Budget & SKU Auto-Planner | Exact parameter count (`450,931,360` params = 451M), FP32 state (`40 MiB`), disk/VRAM/host-RAM calculator across T4/L4/A100-40GB/A100-80GB/G4-96GB/H100-80GB recommending BF16/FP8/4-bit backbone & PLE offload strategy. | M1 | survey_memt_1, survey_qwen_2, survey_infra_3 |
| F3 | Core Stable GDN-2 `Qwen4MemoryBlock` (Reference + PyTorch) | Exact Stable GDN-2 write (`erase_sqrt=exp(0.5*logsigmoid)`, `write=sigmoid`, `log_decay=-exp(s)*softplus(f_down+b)`, `U=erase_sqrt*L2Norm(K)`, `M_i=(I-U^TU)DM_{i-1}+U^T(write*V)`), chunked WY (`WY_TILE_TOKENS=64`, `chunk_tokens=2048`), snapshot read (`Q@M/sqrt(256)` + `MemTRMSNormGated` `SoftCapSiLU(τ=2.0)`), full fused QKV GEMM bit-parity, differentiable backward + windowed checkpointing, optional MoS ($E \ge 1$), pure-Python reference oracle & spectral stability check. | M1 | survey_memt_1, survey_qwen_2 |
| F4 | Appendix B.1–B.2 Memory Initialization & Adapter Serialization | Copy query half of `q_proj`, tile `k_proj`/`v_proj` 2→16 heads, `N(0,0.02^2)` gate inputs (`write=erase`), zero `f_down`, `N(0,0.001^2)` `g_down`, log-uniform $\tau_{1/2} \in [2048,32768]$ `decay_bias`, zero `decay_scale_log`, weight-decay exclusion; modular ~902 MB `memt_block.safetensors` save/load. | M1 | survey_memt_1, survey_qwen_2 |
| F5 | `memt-memory-v1` `.safetensors` Snapshot Codec & Identity | Pure-Python binary `.safetensors` reader/writer (`memory.<layer>` FP32 `[1,16,256,256]`, metadata `{"format":"memt-memory-v1","identity":"<sha256>"}`) + `qwen4-text-raw-v1` SHA-256 snapshot identity validator. | M1 | survey_memt_1, survey_qwen_2 |
| F6 | `MemTQwen4MoeForCausalLM` Backbone Wrapper & Hooks | `transformers >= 5.27.1` text-only wrapper (strips `visual.*`/`mtp.*`, freezes backbone while preserving autograd flow, enforces `"sdpa"`/`"eager"`, attaches `Qwen4MemoryBlock` to the 10 QSA layers strictly post-`attn_hyper_connection` 2048-d / pre-`o_proj` 4096-d after backbone sigmoid gate; supports BF16/FP8/4-bit frozen backbones). | M2 | survey_memt_1, survey_qwen_2, ORIGINAL_REQUEST |
| F7 | Layer-2 PLE CPU Offload & 3-State Hybrid Cache Isolation | `_no_placement_params` CPU offload + memory-safe sharded PLE loader (avoids 82 GB BF16 concat spike on <=83.5 GB Colab RAM); explicit `ple_input_ids` forwarding; resets `LinearAttentionLayer(number_of_states=3)` (GDN conv, PLE dilated conv, PLE n-gram history) + `DynamicCompressedLayer` tails cleanly per chunk (`reset_per_chunk`). | M2 | survey_qwen_2 |
| F8 | Dual Qwen4 Tokenizer, Chat Formatting & Response Parser | Supports both `tokenizer-compat/` Jinja fallback (zero `trust_remote_code`) and root `Qwen4Tokenizer` (`tiktoken` + `trust_remote_code=True`); `reasoning_effort` (`xhigh/high/low/off`), `preserve_thinking`, `eos_token_id=[248046, 248044]`, `<think>...</think>` & tool-call parser. | M2 | survey_memt_1, survey_qwen_2 |
| F9 | Stateful `MemTQwen4Session` Lifecycle API | High-level session manager (`chat`, `ingest`, `commit_history`, `save_state`, `load_state`, `set_memory_read`, `reset`, `get_state_stats`, lease/epoch tracking) compatible with MemT-1.0 session semantics & `memt-memory-v1` snapshots. | M2 | survey_memt_1, survey_qwen_2 |
| F10 | Synthetic ~5M-Param Qwen4 Proxy Factory | Instantiates full-mechanism synthetic `Qwen4MoeForCausalLM` (3:1 GDN+QSA, 4-stream HC, Layer-2 PLE, 8-expert MoE, 3-state cache) for zero-CU unit/integration/Colab smoke tests. | M2 | survey_qwen_2 |
| F11 | SGLang `>= 1.0.0` Serving Adapter Contract | Clean-room `Qwen4ExpForConditionalGeneration` integration adapter (`qkv_proj`/`o_proj` hook registration, `alt_stream` indexer sync guard, relaxed version/quantization config validator for `sglang>=1.0.0`). | M2 | survey_memt_1, survey_qwen_2 |
| F12 | Trajectory Data Pipeline & Packed-Sequence EOS Isolation | Unified `(history_chunks, query, teacher_response)` builder with `chunk_tokens=2048`, EOS (`248046`) packed-sequence boundary isolation for PLE/GDN, and deterministic synthetic memory dataset generator (recall, update, rule, abstention, long-doc QA). | M3 | survey_memt_1, survey_qwen_2 |
| F13 | Frozen-Backbone Stage 1 CPT & Stage 2 Top-64 KL Distillation Trainer | Stage 1 CE loss on isolated 2K segments + Stage 2 Off-Policy Top-64 ($T_d=1.0$) Forward KL distillation over response tokens (online dual-pass + offline Top-64 teacher logit cache); FP32 master/AdamW/grads, WSD LR schedule, grad clip `1.0`, weight-decay exclusions, windowed grad checkpointing, ~902 MB adapter checkpoint save & `--resume_from_checkpoint`. | M3 | survey_memt_1, survey_qwen_2, ORIGINAL_REQUEST |
| F14 | Evaluation Harness, Memory Benchmarks & Efficiency Profiler | Smoke recall ("kitten named memmy"), multi-turn commit/clear/recall, snapshot round-trip, `memory_read=False` ablation, structured memory benchmarks (recall, update/overwrite, rule, abstention, long-doc), general capability non-regression, TTFT/commit latency/VRAM/40 MiB state profiler. | M4 | survey_memt_1, survey_qwen_2, ORIGINAL_REQUEST |
| F15 | Unified CLI & Project Documentation | `python -m memt_qwen4` / `memt-qwen4` CLI covering config validation, resource planning, data prep, training (`--dry-run` on CPU), evaluation, snapshot inspection, benchmark reporting, notebook building, Drive sync; complete `README.md` with 1-click Colab launch URLs. | M4 | survey_memt_1, survey_infra_3 |
| F16 | Drive ↔ GitHub ↔ HF Transfer Speed Benchmark Framework | Low-cost (<0.01 CU) CPU-runtime benchmark comparing GitHub `git clone --depth 1` vs Google Drive FUSE (`cp` & `.tar` cold read) vs Drive REST API vs HuggingFace Hub (`hf_xet` & `hf_transfer`) + checkpoint write & `flush_and_unmount()` timing, outputting `benchmark_results.json` & storage-split plan. | M5 | ORIGINAL_REQUEST, survey_infra_3 |
| F17 | Double-Layer Quota-Safe Colab Controller & 300s-Safe Headless MCP/CLI Runner | Inner runtime single-cell subprocess isolation (survives CUDA OOM/segfault), wall-clock & stall watchdog thread, deterministic Drive flush (`drive.flush_and_unmount()` + Drive REST API commit, never `os.sync()`), unconditional `google.colab.runtime.unassign()` in `finally:`; PLUS Option 2 first-class headless Colab Hosted MCP (`https://colaboratory.googleapis.com/mcp`) / `google-colab-cli` / Colab Terminal `agy` async detached job launcher + status poller/log tailer (explicitly bypassing MCP `execute_code`'s 300s timeout) and outer `delete_runtime` / CLI teardown guard. | M5 | ORIGINAL_REQUEST, survey_infra_3 |
| F18 | Google Drive Dual-Folder Sync, Turnkey Notebooks & Local Handoff Kit | `gdrive` CLI sync utility (`1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L` project folder + `1ecnariWpc19q9OFng30rHOs7dvMzGGu3` `Colab Notebooks` MIME `application/vnd.google.colaboratory`), `scripts/colab_bootstrap.sh`, `scripts/colab_headless_run.py`, pure-Python JSON generator + validator for 4 visual/fallback `.ipynb` notebooks (`00..03`), AND checked-in local takeover kit (`docs/COLAB_AUTO_SETUP.md`, `.agents/skills/colab-autonomous-gpu/SKILL.md`, `configs/colab_mcp_config.example.json`). | M5 | ORIGINAL_REQUEST, survey_infra_3 |

---

## Milestones

| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Core Config, Snapshot Codec & Stable GDN-2 Memory Engine | `pyproject.toml`, `configs/qwen4_*.json`, `config.py`, `snapshot.py`, `memory/{reference_math,state,gdn2,block}.py`, `tests/unit/test_m1_*.py` (F1–F5) | none | **DONE** (5/5 PASS Iter 6; 16 files; `211 passed, 2 skipped`; Auditor `CLEAN`) |
| M2 | Qwen4-35B-A3B Backbone Adapter, Tokenizer, Cache & Session Runtime | `backbone/{adapter,ple_offload,cache_policy,synthetic}.py`, `tokenizer.py`, `session.py`, `sglang_adapter/qwen4_exp.py`, `tests/unit/test_m2_*.py` (F6–F11) | M1 | IN_PROGRESS (`9e6b054af0559f4f026f8738fd1c7f63`) |
| M3 | Data Pipeline & Frozen-Backbone CPT/Distillation Trainer | `data/{chunking,synthetic_datasets}.py`, `training/{losses,schedule,teacher_cache,trainer}.py`, `tests/unit/test_m3_*.py` (F12–F13) | M1, M2 | PLANNED |
| M4 | Evaluation Harness, Benchmarks, Unified CLI & Docs | `eval/{metrics,benchmarks,runner}.py`, `cli.py`, `__main__.py`, `README.md`, `.gitignore`, `tests/unit/test_m4_*.py` (F14–F15) | M1, M2, M3, M5 | PLANNED |
| M5 | Option 2 Headless Colab MCP/CLI Runner, Drive Sync, Transfer Benchmark, Notebooks & Local Handoff Kit | `colab/{controller,headless_runner,benchmark,drive_sync,notebook_builder}.py`, `notebooks/00..03*.ipynb`, `scripts/{colab_bootstrap.sh,colab_headless_run.py}`, `configs/colab_mcp_config.example.json`, `docs/COLAB_AUTO_SETUP.md`, `.agents/skills/colab-autonomous-gpu/SKILL.md`, `tests/unit/test_m5_*.py` (F16–F18) | M1 | IN_PROGRESS (`7f9bedbd22dfcea09a6b8487cf0ba48d`) |
| E2E | E2E Testing Track (Parallel Opaque-Box Suite) | `TEST_INFRA.md`, `tests/e2e/` (Tiers 1–4 covering F1–F18), `TEST_READY.md` | none (uses Interface Contracts below) | IN_PROGRESS (`ca4f33a17e278c14bbf0fa262f6cb267`) |
| M6 | Final Milestone (E2E Tiers 1–4 Pass + Tier 5 Adversarial Hardening) | Phase 1: pass 100% E2E Tiers 1–4 (`TEST_READY.md`); Phase 2: Tier-5 Challenger-initiated adversarial coverage hardening; final git push & Google Drive dual-folder sync | M1–M5, E2E (`TEST_READY.md`) | PLANNED |

---

## Interface Contracts

### 1. Configuration & Resource Planner (`memt_qwen4.config`)
- `Qwen4BackboneSpec` (dataclass): holds exact verified `Qwen/Qwen4-35B-A3B` defaults (`model_type="qwen4_moe"`, `text_model_type="qwen4_moe_text"`, `vocab_size=248320`, `hidden_size=2048`, `num_hidden_layers=40`, `full_attention_interval=4`, `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=256`, `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`, `indexer_budget=2048`, `indexer_compress_ratio=4`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `linear_conv_kernel_dim=4`, `backbone_gdn_output_gate_type="sigmoid"`, `hc_count=4`, `hc_lowrank=256`, `ple_layer_ids=(2,)`, `ngram_vocab_size_base=10_000_000`, `split_ngram_parts=128`, `num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `max_position_embeddings=1048576`, `rope_theta=10_000_000.0`, `partial_rotary_factor=0.25`, `rms_norm_eps=1e-6`, `eos_token_id=(248046, 248044)`, `attn_implementation="sdpa"`).
- `MemTConfig` (dataclass): `memory_layer_indices: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)`, `num_heads: int = 16`, `head_dim: int = 256`, `gate_rank: int = 256`, `gdn_version: str = "stable_gdn2"`, `stable_gdn2_sqrt_erase_gate: bool = True`, `output_gate_type: str = "silu"`, `output_gate_softcap_limit: float = 2.0`, `wy_tile_tokens: int = 64`, `chunk_tokens: int = 2048`, `num_memory_experts: int = 1`, `linear_attention_state_policy: str = "reset_per_chunk"`, `half_life_min: float = 2048.0`, `half_life_max: float = 32768.0`, `window_steps: int = 1`.
- `MemTQwen4Config` (dataclass): combines `backbone: Qwen4BackboneSpec`, `memt: MemTConfig`, `model_type: str = "memt_qwen4_moe"`, `architectures: tuple[str, ...] = ("MemTQwen4MoeForCausalLM",)`, `backbone_precision: str = "bf16"` (`"bf16" | "fp8" | "int4"`), `ple_device: str = "cpu"`, `ple_precision: str = "bf16"` (`"bf16" | "fp8"`), `sharded_ple_loader: bool = True`.
  - Methods: `validate() -> list[str]` (raises `ConfigValidationError` on invalid combinations such as `attn_implementation="flash_attention_2"`, wrong `layer_types`, `memt.output_gate_type != "silu"`, mismatched QSA layer indices, `num_experts_per_tok > num_experts`, etc.), `memory_param_count() -> int` (`450_931_360` for canonical Qwen4-35B-A3B), `state_bytes_fp32() -> int` (`41_943_040` = 40 MiB), `to_dict()`, `from_dict(d)`, `from_json_file(path)`, `normalize_layer_types(raw_types)`.
- `plan_colab_resources(config: MemTQwen4Config, gpu_sku: str, mode: str = "train", seq_len: int = 2048) -> ResourcePlan`: returns structured VRAM/RAM/disk estimates, feasibility boolean, warnings (e.g. 82 GB BF16 PLE concat spike on A100-40GB), and recommended precision/windowing overrides.

### 2. Snapshot Codec (`memt_qwen4.snapshot`)
- Constants: `SNAPSHOT_FORMAT = "memt-memory-v1"`, `SNAPSHOT_CODEC = "qwen4-text-raw-v1"`.
- `compute_snapshot_identity(config: MemTQwen4Config, tokenizer_template_sha256: str = "") -> str`: deterministic SHA-256 hex digest binding architecture, memory layer indices, `(H, K, V)`, `gdn_version`, `codec`, and tokenizer template hash.
- `save_memory_snapshot(path: str | Path, states: dict[int, list | Any], identity: str) -> dict[str, Any]`: writes valid `.safetensors` binary file with `__metadata__ = {"format": "memt-memory-v1", "identity": identity, "codec": "qwen4-text-raw-v1"}` and FP32 (`F32`) tensors named `memory.<layer_idx>` of shape `[1, H, K, V]` (empty tensor dict allowed for zero-memory sessions).
- `load_memory_snapshot(path: str | Path, expected_identity: str | None = None) -> tuple[dict[int, tuple[tuple[int, ...], bytes]], dict[str, str]]`: validates format magic/bounds/dtype/identity (raises `SnapshotError` on mismatch/corruption) and returns raw tensor shapes+FP32 bytes + metadata; helper `unpack_fp32_tensor(...)` converts to nested Python floats or `torch.Tensor`.

### 3. Memory Engine (`memt_qwen4.memory`)
- `reference_math`: pure-Python exact implementations of `l2norm`, `softcap_silu(x, tau=2.0)`, `rms_norm_gated(r, g, weight, eps=1e-6, tau=2.0)`, `stable_gdn2_step(state, k, v, erase_logits, write_logits, log_decay)`, `stable_gdn2_chunk_wy(...)` (verified numerically equivalent to token-level recurrence within `1e-5`), `memory_read_snapshot(state, q, g, o_norm_weight, eps, tau)`, `compute_decay_bias_init(num_heads, head_dim, half_life_min, half_life_max, seed)`, `spectral_norm_bound_check(u_vec)`.
- `block.Qwen4MemoryBlock` (PyTorch `nn.Module`, imported cleanly even without `torch` via lazy/guarded class check or clear `ImportError` on instantiation):
  - Parameters matching MemT-1.0 exact naming: `in_proj`, `f_down`, `g_down`, `decay_scale_log`, `decay_bias`, `o_norm`.
  - Methods: `forward_read(hidden_states, state)`, `forward_commit(hidden_states, state, window_steps=None)`, `init_from_qwen4_attention(q_proj_weight, k_proj_weight, v_proj_weight, seed=42)`, `parameter_groups(weight_decay=0.01)` (separating `decay_bias` and `decay_scale_log` with `weight_decay=0.0`).
  - Adapter weights I/O: `save_memt_adapter(blocks, config, path)` / `load_memt_adapter(blocks, path)` using key pattern `model.language_model.layers.{layer_idx}.self_attn.memt.{param_name}`.

### 4. Backbone Adapter, Tokenizer & Session (`memt_qwen4.backbone`, `tokenizer`, `session`)
- `MemTQwen4MoeForCausalLM`:
  - `from_pretrained_qwen4(model_id_or_path, memt_config, ...)` / `from_backbone_model(backbone, memt_config, init_from_backbone=True)`
  - Hooks all `memt_config.memory_layer_indices` QSA layers (`self_attn` pre-hook for 2048-d post-`attn_hyper_connection` input; `self_attn.o_proj` pre-hook adding 4096-d memory readout).
  - Enforces frozen backbone parameters (`requires_grad=False`) while keeping `Qwen4MemoryBlock` parameters `requires_grad=True`.
  - Exposes `set_memory_read(enabled: bool)`, `commit_memory_states(input_ids, states, ...)`, `save_memt_adapter(path)`, `load_memt_adapter(path)`.
- `Qwen4ChatAdapter` (`memt_qwen4.tokenizer`): `format_messages(messages, reasoning_effort="high", preserve_thinking=True, add_generation_prompt=True)`, `parse_response(text) -> ParsedResponse(thinking, content, tool_calls)`, `resolve_tokenizer_source(model_dir, allow_remote_code=False)` (auto-prefers `tokenizer-compat/` when `allow_remote_code=False`).
- `MemTQwen4Session` (`memt_qwen4.session`): `chat(prompt, commit=True, ...)`, `ingest(text_or_chunks)`, `commit_history(messages)`, `save_state(path)`, `load_state(path)`, `set_memory_read(enabled)`, `reset()`, `get_state_stats() -> dict`.

### 5. Data & Training (`memt_qwen4.data`, `memt_qwen4.training`)
- `chunk_token_sequence(token_ids, chunk_tokens=2048, eos_token_id=248046) -> list[list[int]]`
- `pack_trajectories(trajectories, max_pack_tokens, eos_token_id=248046) -> list[PackedTrajectory]` (preserves explicit `seq_idx` & EOS boundaries so PLE n-grams and GDN states never cross trajectory boundaries).
- `generate_synthetic_memory_dataset(num_samples, seed=42, categories=...) -> list[MemorySample]` (deterministic pure-Python dataset covering `fact_recall`, `state_update`, `rule_application`, `abstention`, `document_qa`).
- `top_k_forward_kl_loss_ref(teacher_logits, student_logits, k=64, temperature=1.0, mask=None)` (pure-Python reference) & `top_k_forward_kl_loss(...)` (PyTorch).
- `WSDSchedule(peak_lr, min_lr, warmup_steps, total_steps, decay_steps)` (`lr_at(step) -> float`).
- `TeacherTopKCache` (`save_batch`, `load_batch`, binary/compressed Top-64 indices + logits storage).
- `MemTTrainer`: supports `stage="cpt" | "distill"`, `dry_run()` (CPU-safe validation of config, param counts, schedule, VRAM plan without `torch`), `train()`, resumable adapter-only checkpoints + `metrics.jsonl`.

### 6. Evaluation & CLI (`memt_qwen4.eval`, `memt_qwen4.cli`)
- Pure-Python scorers: `exact_match`, `token_f1`, `score_abstention`, `score_update_tracking`, `score_rule_application`, `summarize_eval_report(results, baseline_results=None) -> EvalSummary`.
- Unified CLI (`python -m memt_qwen4 <subcommand>`):
  - `validate-config --config <path> [--strict]`
  - `plan-resources --config <path> --gpu <T4|L4|A100_40GB|A100_80GB|G4_96GB|H100_80GB> [--mode train|infer] [--json]`
  - `prepare-data --output <path> --num-samples <N> [--seed 42]`
  - `train --config <path> --stage <cpt|distill> [--dry-run] [--data <path>] [--output-dir <dir>] [--resume-from <path>]`
  - `eval --config <path> [--dry-run] [--adapter <path>] [--output <path>]`
  - `inspect-snapshot --path <path> [--expected-identity <hex>]`
  - `analyze-benchmark --input <benchmark_results.json> [--output <plan.json>]`
  - `build-notebooks --output-dir <notebooks/> [--verify]`
  - `sync-drive --action <status|push|pull|push-notebooks> --folder-id 1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L [--notebooks-folder-id 1ecnariWpc19q9OFng30rHOs7dvMzGGu3] [--local-dir <dir>]`

### 7. Colab Quota-Safe Controller, Option 2 Headless MCP/CLI Runner & Notebooks (`memt_qwen4.colab`)
- `DEFAULT_DRIVE_PROJECT_FOLDER_ID = "1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L"`, `DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID = "1ecnariWpc19q9OFng30rHOs7dvMzGGu3"`, `COLAB_NOTEBOOK_MIME_TYPE = "application/vnd.google.colaboratory"`, `COLAB_MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"`, `MCP_EXECUTE_CODE_TIMEOUT_SECONDS = 300`.
- `ColabRunConfig` (`command`, `drive_output_dir`, `max_wall_minutes`, `stall_timeout_minutes`, `auto_unassign=True`, `flush_sleep_seconds=5`, `use_drive_api_commit=False`).
- `run_quota_safe_job(cfg, runtime_hooks=None) -> JobResult`: runs `cfg.command` in an isolated child subprocess, enforces wall-clock & log-stall watchdog, writes `status.json` + `DONE.sha256`, calls `flush_drive` (`google.colab.drive.flush_and_unmount()` or injected hook), and unconditionally calls `unassign_runtime` (`google.colab.runtime.unassign()` or injected hook) inside `finally:` whenever `auto_unassign=True` — even on `KeyboardInterrupt`, `SystemExit`, child crash, or watchdog kill!
- **Option 2 Headless Runner (`memt_qwen4.colab.headless_runner`)**:
  - `HeadlessJobSpec` (`job_id`, `command`, `work_dir`, `drive_output_dir`, `gpu_sku`, `max_wall_minutes`, `stall_timeout_minutes`, `mcp_poll_interval_seconds=20`, `mcp_call_budget_seconds=240` strictly `< 300`, `auto_unassign=True`, `outer_delete_runtime=True`).
  - `launch_async_job(spec) -> AsyncJobHandle`: launches detached subprocess (`start_new_session=True`, wrapped in inner quota-safe controller) writing `pid`, `status.json`, `events.jsonl`, `stdout.log`, returning immediately (<5s) so Colab MCP `execute_code`'s 300-second limit is NEVER hit!
  - `poll_async_job(handle_or_dir, tail_lines=40) -> AsyncJobStatus`: non-blocking status inspection (PID liveness, `status.json` state, elapsed time, stalled detection, latest log tail).
  - `run_with_outer_teardown(spec, create_runtime_fn, launch_fn, poll_fn, delete_runtime_fn, sleep_fn=None) -> OuterRunResult`: outer caller-side lifecycle loop enforcing `try/finally` that ALWAYS calls `delete_runtime_fn(runtime_id)` on completion, failure, stall, timeout, or `KeyboardInterrupt` (double-layer leak protection!).
  - `render_mcp_launch_snippet(spec) -> str`, `render_mcp_poll_snippet(job_dir) -> str`, `render_cli_commands(spec) -> dict[str, list[str]]` (generating exact `google-colab-cli` & Colab Terminal `agy` commands + `delete_runtime` teardown).
  - `validate_handoff_kit(repo_root) -> dict[str, Any]`: validates presence & structure of `docs/COLAB_AUTO_SETUP.md` (Method 2A default path: `google-colab-cli` `colaboratory` OAuth scope, GCP `colaboratory.googleapis.com` API enablement, `mcp_config.json` `serverUrl`, 300s async launch/poll, `create_runtime` -> Drive sync -> `delete_runtime` + `runtime.unassign()`), `.agents/skills/colab-autonomous-gpu/SKILL.md`, `configs/colab_mcp_config.example.json` (valid JSON with `"serverUrl": "https://colaboratory.googleapis.com/mcp"`), `scripts/colab_headless_run.py`, and all 4 notebooks.
- `TransferBenchmarkReport` + `recommend_storage_strategy(report) -> StorageRecommendation`: compares measured MB/s across `github_clone`, `drive_fuse_cp`, `drive_fuse_tar`, `drive_api`, `hf_xet`, `hf_transfer`, and `drive_flush_latency_s`, outputting concrete storage placement rules.
- `build_all_notebooks(output_dir, repo_url=..., drive_folder_id="1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L", colab_notebooks_folder_id="1ecnariWpc19q9OFng30rHOs7dvMzGGu3")` + `validate_notebook(path)` (validates JSON nbformat v4 structure, Python syntax via `ast.parse` on every code cell, presence of single-cell subprocess controller + `flush_and_unmount` + unconditional `runtime.unassign()` in `finally:` for all notebooks!).

### 8. Canonical Build / Lint / Test Commands (DevBox)
- Syntax & package install check: `PYTHONPATH=src python3 -m compileall -q src tests`
- Lint: `ruff check src tests`
- Typecheck: `mypy --ignore-missing-imports src/memt_qwen4`
- Unit tests: `PYTHONPATH=src pytest -q tests/unit`
- E2E tests: `PYTHONPATH=src pytest -q tests/e2e`
- Full suite: `PYTHONPATH=src pytest -q tests`

---

## Known Environment & Architectural Constraints

1. **DevBox Sandbox**: CPU-only (2 vCPU, 7.8 GiB RAM, 85 GiB free disk), Python 3.12.16, `pytest`/`ruff`/`mypy`/`uv` available, **zero ML libraries installed** (`torch`, `transformers`, `numpy`, `safetensors`, `nbformat` absent), DNS allowlist restricted to `github.com`, `api.github.com`, `www.googleapis.com`, `drive.googleapis.com`. All non-PyTorch modules MUST run cleanly using Python 3.12 stdlib only; PyTorch/`transformers` modules MUST be 100% genuine production code with clean lazy imports so importing package metadata/config/CLI never fails when `torch` is absent, and PyTorch runtime tests use `pytest.importorskip("torch")` locally while running in full on Colab (`01_verify_and_smoke_test.ipynb`).
2. **`Qwen4MoeTextConfig` Default Trap**: `transformers` class defaults (`num_experts=512, top_k=10, hc_lowrank=320, indexer_head_dim=256, ngram_vocab_size_base=20M, split_ngram_parts=512, ple_layer_ids=[]`) DO NOT match `Qwen/Qwen4-35B-A3B`'s real `config.json`. Always load/validate explicit release values.
3. **`layer_types` Remapping**: `Qwen4MoeTextConfig.__post_init__` rewrites `"full_attention"` → `"indexed_attention"`; accept both when validating raw vs loaded configs.
4. **No FlashAttention-2**: `Qwen4MoePreTrainedModel._supports_flash_attn = False`; always enforce `"sdpa"` or `"eager"`.
5. **PLE Host-RAM Spike**: Naive HF `Concatenate(dim=0, force_cpu=True)` across 128 BF16 PLE shards spikes host RAM to ~82 GB (risking OOM on Colab A100-40GB 83.5 GB RAM / L4 53 GB RAM). Support FP8 PLE and sharded/streaming PLE loading.
6. **Tokenizer `trust_remote_code`**: Root `Qwen/Qwen4-35B-A3B` needs `tiktoken` + `trust_remote_code=True`; `tokenizer-compat/` works with `trust_remote_code=False`.
7. **`output_gate_type` Separation**: Backbone GDN uses `"sigmoid"`; MemT memory block uses `"silu"` (`SoftCapSiLU(τ=2.0)`). Never conflate these keys.
8. **License Hygiene & Attribution Wording**: Keep `CHEN-CR-JS/QWEN--MemT-1.0` clean-room MIT; do NOT paste PolyForm Noncommercial code from upstream `MemTensor/MemT-1.0`. In `README.md`, explicitly thank and cite `MemTensor/MemT-1.0` and arXiv `2610.26825v3`, **NEVER** describe the repository as a "fork" or "branch" of upstream code — clearly state it is an independent clean-room MIT implementation of MemT-1.0's published mathematical specification adapted to `Qwen/Qwen4-35B-A3B` (preserving `memt-memory-v1` snapshot/protocol compatibility). Recommend publishing trained adapter/model weights to **Hugging Face** (not GitHub).
9. **GitHub Clean Finished Artifacts Policy (Zero Unverified Intermediate Push)**: Do NOT push intermediate/unverified work to GitHub `origin/main` before full testing AND Victory Audit approval. Enforce strict `.gitignore` blocking `.agents/teamwork/`, drafts, `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.gguf`, `*.tar*`, `datasets/`, `checkpoints/`, `weights/`, `hf_cache/`, `logs/`, `*.log`, and caches. Only clean finished source, lightweight configs, tests, docs, Method 2A handoff kit, and `.ipynb` notebooks belong on GitHub.
10. **Google Drive (30 TB) Full Asset Hierarchy**: Use `QWEN--MemT-1.0` (`1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L`) as the full operational asset store with clean subdirectories (`weights/`, `checkpoints/`, `datasets/`, `hf_cache/`, `wheels/`, `logs/`, `eval_reports/`, `snapshots/`, `benchmarks/`, `workspace_mirror/`), and upload all 4 `.ipynb` notebooks to `Colab Notebooks` (`1ecnariWpc19q9OFng30rHOs7dvMzGGu3`, MIME `application/vnd.google.colaboratory`).
11. **Method 2A Local Machine "Zero-Bloat" Hard Constraint**: Enforce in `docs/COLAB_AUTO_SETUP.md`, `.agents/skills/colab-autonomous-gpu/SKILL.md`, `README.md`, and M5 scripts that the user's local computer MUST ONLY hold the lightweight `git clone` repo (a few MB) + lightweight `google-colab-cli`. **STRICTLY FORBIDDEN locally**: downloading `Qwen4-35B-A3B` weights, installing heavy PyTorch/CUDA stacks, storing datasets, large caches, or checkpoints. All heavy artifacts MUST flow strictly between **Google Drive (30 TB) ↔ Colab cloud ephemeral `/content`**; local Antigravity Agent ONLY sends commands via Colab MCP / `google-colab-cli` and inspects lightweight JSON/text summaries.
