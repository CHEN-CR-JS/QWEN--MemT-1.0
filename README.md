# QWEN--MemT-1.0 — Parametric Memory Adaptation for `Qwen/Qwen4-35B-A3B`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An **independent, clean-room MIT implementation** of the **MemT-1.0** parametric memory architecture ([`arXiv:2610.26825v3`](https://arxiv.org/abs/2610.26825), acknowledging [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)), engineered from scratch for the open-source **`Qwen/Qwen4-35B-A3B`** (and **`Qwen/Qwen4-35B-A3B-FP8`**) hybrid sparse-attention MoE backbone while maintaining full mathematical and `memt-memory-v1` `.safetensors` snapshot wire-format compatibility.

> **Attribution & License Boundary:** This repository is built independently from scratch under the **MIT License** strictly from the published mathematical specification (`arXiv:2610.26825v3`) and public Apache-2.0 `Qwen4` / `transformers` / `SGLang` interfaces, without copying any PolyForm Noncommercial source code from `MemTensor/MemT-1.0`. Full academic credit for the MemT-1.0 algorithm belongs to the MemTensor authors.

---

## Key Capabilities

- **Exact `Qwen/Qwen4-35B-A3B` Hook Geometry (`memt_qwen4.backbone`, `memt_qwen4.memory`)**:
  - Parallel `Qwen4MemoryBlock` attached to all **10 QSA (`indexed_attention`) layers** (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`), reading the post-`attn_hyper_connection` 2048-d hidden state and injecting its `SoftCapSiLU(τ=2.0)`-gated 4096-d memory readout immediately pre-`o_proj` (strictly keeping backbone weights frozen).
  - Exact parameter budget: **450,931,360 trainable parameters** (~902 MB BF16 modular `memt_block.safetensors` adapter) and **O(1) 40 MiB FP32 session memory state** (`41,943,040` bytes = `[1, 16, 256, 256] × 10`).
  - Stable GDN-2 chunked WY (`WY_TILE_TOKENS=64`, `chunk_tokens=2048`) with pure-Python float64 reference oracle and differentiable PyTorch implementation.
  - Built-in Qwen4 trap guards: enforces `attn_implementation="sdpa"`/`"eager"` (never `flash_attention_2`), separates backbone GDN `"sigmoid"` gate from MemT `"silu"` gate, supports Layer-2 20.48B PLE CPU offload + O(1)-RAM sharded streaming (preventing the 82 GB BF16 concat RAM spike), resets Qwen4's 3-state hybrid cache per chunk, and supports dual `tokenizer-compat/` (zero `trust_remote_code`) & root `Qwen4Tokenizer`.
- **Stage 1 CPT & Stage 2 Top-64 Forward KL Distillation (`memt_qwen4.data`, `memt_qwen4.training`)**:
  - 2048-token chunking and strict `EOS=248046` + `seq_idx` packed-sequence trajectory isolation.
  - Deterministic 5-category synthetic memory dataset (`fact_recall`, `state_update`, `rule_application`, `abstention`, `document_qa`).
  - Offline CRC32-verified compressed `TeacherTopKCache` to eliminate dual-model Colab VRAM pressure, WSD LR schedule, Appendix B.2 `decay_bias`/`decay_scale_log` weight-decay exclusions, and resumable ~902 MB adapter checkpoints.
- **Evaluation Harness, SGLang ≥ 1.0.0 Contract & Unified CLI (`memt_qwen4.eval`, `memt_qwen4.sglang_adapter`, `memt_qwen4.cli`)**:
  - Smoke recall (`"kitten named memmy"`), update tracking, rule application, abstention, `memory_read=False` ablation, baseline regression deltas, and 40 MiB efficiency profiling.
  - Clean-room `Qwen4ExpForConditionalGeneration` serving contract for `sglang >= 1.0.0`.
- **Autonomous Google Colab GPU Ops & Quota Protection (`memt_qwen4.colab`)**:
  - **Method 2A (Primary)**: Local Desktop Antigravity + Google Colab Hosted MCP (`https://colaboratory.googleapis.com/mcp`) / `google-colab-cli`, featuring **300s-safe async launch + non-blocking poll** and **double-layer GPU teardown** (inner `drive.flush_and_unmount()` + unconditional `google.colab.runtime.unassign()` in `finally:` PLUS outer `delete_runtime`).
  - `<0.01 CU` CPU transfer benchmark comparing Google Drive FUSE/API vs GitHub vs Hugging Face Hub (`hf_xet` / `hf_transfer`).

---

## Storage & Release Policy (Zero-Bloat Local PC)

| Location | Role | What Goes Here |
|---|---|---|
| **GitHub** (`CHEN-CR-JS/QWEN--MemT-1.0`) | Clean finished release code only | Pure source code, configs, tests, docs, Method 2A handoff kit, and `.ipynb` notebooks (few MB total; `.gitignore` blocks all weights, caches, datasets, logs, and internal orchestration state). |
| **Google Drive (30 TB)** (`QWEN--MemT-1.0`: `1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L`) | Full operational asset store | `weights/`, `checkpoints/` (~902 MB adapters), `datasets/`, `hf_cache/`, `wheels/`, `logs/`, `eval_reports/`, `snapshots/` (40 MiB), `benchmarks/`, `workspace_mirror/`. |
| **Google Drive `Colab Notebooks`** (`1ecnariWpc19q9OFng30rHOs7dvMzGGu3`) | Visual Colab notebooks | Synced `00..03*.ipynb` registered as `application/vnd.google.colaboratory`. |
| **Hugging Face Hub** | Public model release | Upload your finished trained ~902 MB `memt_block.safetensors` adapter (and `config.json`) to Hugging Face once tuned and evaluated — never commit model weights to GitHub. |
| **Local PC (Method 2A)** | **Strict Zero-Bloat** | Only this lightweight `git clone` (~few MB) + lightweight `google-colab-cli`. **NEVER** download `Qwen4-35B-A3B` weights, PyTorch/CUDA stacks, datasets, or checkpoints locally; all heavy assets flow strictly between **Google Drive ↔ Colab `/content`**. |

---

## Method 2A Quickstart (Local Desktop Antigravity + Colab MCP)

Full zero-pitfall setup instructions live in [`docs/COLAB_AUTO_SETUP.md`](docs/COLAB_AUTO_SETUP.md), paired with the checked-in project skill [`.agents/skills/colab-autonomous-gpu/SKILL.md`](.agents/skills/colab-autonomous-gpu/SKILL.md) and MCP template [`configs/colab_mcp_config.example.json`](configs/colab_mcp_config.example.json):

```bash
# 1. Lightweight local clone (only a few MB; zero ML deps installed locally)
git clone https://github.com/CHEN-CR-JS/QWEN--MemT-1.0.git
cd QWEN--MemT-1.0

# 2. Verify local handoff kit integrity
python3 scripts/colab_headless_run.py validate-kit

# 3. Install lightweight google-colab-cli & login with `colaboratory` OAuth scope
uv tool install google-colab-cli
google-colab-cli auth login --scope https://www.googleapis.com/auth/colaboratory
gcloud services enable colaboratory.googleapis.com --project="${GOOGLE_CLOUD_QUOTA_PROJECT}"

# 4. Merge configs/colab_mcp_config.example.json ("serverUrl": "https://colaboratory.googleapis.com/mcp")
#    into Local Desktop Antigravity MCP Settings, then open this repo in Local Mode!
```

---

## One-Click Google Colab Notebooks (Visual / Fallback Path)

All 4 self-contained `nbformat` v4 notebooks enforce isolated subprocess execution, wall-clock/stall watchdogs, deterministic `google.colab.drive.flush_and_unmount()`, and unconditional `google.colab.runtime.unassign()` inside `finally:`:

1. **Stage 0 — Transfer-Speed Benchmark (`<0.01 CU` CPU Runtime):**
   - [Open `00_infra_benchmark.ipynb` in Colab](https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/00_infra_benchmark.ipynb)
2. **Stage 1 — PyTorch / Synthetic 5M Proxy / Live `Qwen4-35B-A3B` Smoke Verification (L4 / T4 GPU):**
   - [Open `01_verify_and_smoke_test.ipynb` in Colab](https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/01_verify_and_smoke_test.ipynb)
3. **Stage 2 — Frozen-Backbone CPT & Top-64 KL Distillation Training (G4 96GB / A100 80GB / H100 / A100 40GB):**
   - [Open `02_train_memt_qwen4.ipynb` in Colab](https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/02_train_memt_qwen4.ipynb)
4. **Stage 3 — Memory Benchmark Suite, Ablation & 40 MiB Snapshot Evaluation:**
   - [Open `03_eval_memt_qwen4.ipynb` in Colab](https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/03_eval_memt_qwen4.ipynb)

---

## Unified CLI Reference (`python -m memt_qwen4` / `memt-qwen4`)

All non-GPU commands run on pure Python 3.12 stdlib with zero ML dependencies:

```bash
# Validate canonical Qwen4-35B-A3B config & trap guards
PYTHONPATH=src python3 -m memt_qwen4 validate-config --config configs/qwen4_35b_a3b_memt.json --strict

# Plan Colab GPU VRAM / Host RAM / Disk across SKUs (T4, L4, A100_40GB, A100_80GB, G4_96GB, H100_80GB)
PYTHONPATH=src python3 -m memt_qwen4 plan-resources --config configs/qwen4_35b_a3b_memt.json --gpu G4_96GB --mode train --json

# Generate deterministic 5-category synthetic memory dataset (JSONL)
PYTHONPATH=src python3 -m memt_qwen4 prepare-data --output /tmp/memt_data.jsonl --num-samples 40 --seed 42

# CPU-safe Stage 1 CPT / Stage 2 Distillation dry-run
PYTHONPATH=src python3 -m memt_qwen4 train --config configs/qwen4_35b_a3b_memt.json --stage distill --dry-run

# CPU-safe evaluation & 40 MiB efficiency profiler dry-run
PYTHONPATH=src python3 -m memt_qwen4 eval --config configs/qwen4_35b_a3b_memt.json --dry-run --output /tmp/eval_report.json

# Inspect & identity-verify a memt-memory-v1 .safetensors snapshot
PYTHONPATH=src python3 -m memt_qwen4 inspect-snapshot --path /tmp/state.safetensors

# Convert 00_infra_benchmark.ipynb results into a concrete storage-split plan
PYTHONPATH=src python3 -m memt_qwen4 analyze-benchmark --input /tmp/benchmark_results.json --output /tmp/storage_plan.json

# Rebuild & strictly AST/compile/safety-verify all 4 Colab notebooks
PYTHONPATH=src python3 -m memt_qwen4 build-notebooks --output-dir notebooks --verify

# Inspect / sync Google Drive folders (supports --dry-run)
PYTHONPATH=src python3 -m memt_qwen4 sync-drive --action status --dry-run
```

---

## Local Verification & Testing

```bash
PYTHONPATH=src python3 -m compileall -q src scripts tests
ruff check src scripts tests
mypy --ignore-missing-imports src/memt_qwen4
PYTHONPATH=src pytest -q tests/unit
PYTHONPATH=src pytest -q tests/e2e
```

---

## Acknowledgements & Citation

This independent clean-room adaptation builds on the published algorithmic specification of MemT-1.0 and the open-source Qwen4 architecture:

- **MemT-1.0 Technical Report** (`arXiv:2610.26825v3`) & [`MemTensor/MemT-1.0`](https://github.com/MemTensor/MemT-1.0)
- **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, Apache 2.0)

Licensed under the [MIT License](LICENSE).
