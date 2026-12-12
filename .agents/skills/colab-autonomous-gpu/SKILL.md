---
name: colab-autonomous-gpu
description: Method 2A autonomous Google Colab GPU orchestration for Qwen4-35B-A3B MemT-1.0 via Colab Hosted MCP (https://colaboratory.googleapis.com/mcp) and google-colab-cli with strict local-PC zero-bloat rules, 300s-safe async launch/poll, 30 TB Google Drive storage, and double-layer GPU teardown.
---

# Autonomous Google Colab GPU Orchestration (Method 2A)

Follow every rule below strictly whenever operating on `CHEN-CR-JS/QWEN--MemT-1.0` from Local Desktop
Antigravity or Colab Terminal (`agy`).

## Rule 1 — Local Machine Zero-Bloat (HARD STOP)
- Keep ONLY the lightweight `git clone` repository (a few MB), lightweight `google-colab-cli`, and
  `mcp_config.json` on the local machine.
- **STRICTLY FORBIDDEN locally (no local weights / zero-bloat):** NEVER download `Qwen/Qwen4-35B-A3B`
  or `Qwen/Qwen4-35B-A3B-FP8` weights, NEVER install heavy PyTorch/CUDA/`transformers` stacks, and
  NEVER store datasets, `hf_cache/`, or ~902 MB `memt_block.safetensors` checkpoints on the local PC.
- All heavy data MUST flow exclusively between **Google Drive (30 TB) <-> Google Colab ephemeral `/content`**.
  Local Agent only dispatches remote control calls and reads small JSON/text summaries.

## Rule 2 — Method 2A Default Execution Path
- Default execution path: Local Desktop Antigravity (Local Mode — zero GPU burn during coding and
  analysis) + **Colab Hosted MCP** configured with exact case-sensitive key
  `"serverUrl": "https://colaboratory.googleapis.com/mcp"` (see `configs/colab_mcp_config.example.json`)
  and **`google-colab-cli`**.
- Require GCP API `colaboratory.googleapis.com` enabled and standalone **`colaboratory`** OAuth scope
  (`https://www.googleapis.com/auth/colaboratory` via `google-colab-cli`; NEVER use GCP ADC tokens).
- Secondary option: Colab Terminal with pre-installed `agy` CLI. Visual fallback: 4 checked-in `.ipynb`
  notebooks.

## Rule 3 — 300-Second MCP Timeout Bypass (Always Async)
- Colab MCP `execute_code` aborts at **300 seconds (`MCP_EXECUTE_CODE_TIMEOUT_SECONDS = 300`)**.
- NEVER run blocking installs, benchmarks, training, or eval commands synchronously inside `execute_code`.
- Always enforce `0 < mcp_call_budget_seconds < 300` (default `240s`) and dispatch via
  `memt_qwen4.colab.headless_runner` / `scripts/colab_headless_run.py`:
  1. `launch_async_job(spec)` -> detached `start_new_session=True`, returns in `< 5s` (`pid`, `status.json`, `events.jsonl`, `stdout.log`).
  2. `poll_async_job(job_dir, tail_lines=40)` -> non-blocking liveness, stall, and tail inspection every 20–60s.

## Rule 4 — Double-Layer GPU Quota-Leak Protection
- **Layer 1 (Inner Runtime):** Wrap every remote workload in `run_quota_safe_job` (or single-cell
  `subprocess.Popen` controller) with wall-clock & stall watchdogs, atomic `status.json` + `DONE.sha256`,
  explicit `google.colab.drive.flush_and_unmount()` (NEVER `os.sync()`!), optional Drive REST API commit
  when flush latency `>= 15s`, and unconditional `google.colab.runtime.unassign()` inside `finally:`.
- **Layer 2 (Outer Caller):** Wrap every `create_runtime` session in `run_with_outer_teardown` so
  `delete_runtime` (Colab MCP `delete_runtime` / `google-colab-cli runtime delete`) executes unconditionally
  in `finally:` on completion, failure, stall, timeout, or `KeyboardInterrupt`.

## Rule 5 — Verified 30 TB Google Drive Hierarchy
- Project folder `QWEN--MemT-1.0`: **`1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L`**
  - Canonical 10 subdirectories: `weights/`, `checkpoints/`, `datasets/`, `hf_cache/`, `wheels/`,
    `logs/`, `eval_reports/`, `snapshots/`, `benchmarks/`, `workspace_mirror/`.
- `Colab Notebooks` folder: **`1ecnariWpc19q9OFng30rHOs7dvMzGGu3`**
  - Always upload/update `.ipynb` files with `--mime-type application/vnd.google.colaboratory`.

## Rule 6 — `Qwen/Qwen4-35B-A3B` Hardware & Architectural Guards
- Escalate compute strictly in order:
  1. CPU (`< 0.01 CU`): `00_infra_benchmark` (Drive FUSE/API vs GitHub vs HF `hf_xet`/`hf_transfer`).
  2. Standard GPU (`L4` / `T4`): `01_verify_and_smoke_test` (`transformers>=5.27.1`, synthetic ~5M proxy, live `AutoConfig`).
  3. Premium GPU: `G4_96GB` (BF16), `A100_80GB` / `H100_80GB` (FP8 + FP8 CPU PLE), `A100_40GB` (INT4 + FP8 CPU PLE).
- Always enforce:
  - `transformers>=5.27.1` and `attn_implementation="sdpa"` (NEVER `flash_attention_2`).
  - `ple_device="cpu"` and `sharded_ple_loader=True` (prevents ~82 GB BF16 PLE concat host-RAM spike).
  - Strict `output_gate_type` separation: backbone GDN `"sigmoid"` vs MemT `"silu"` (`SoftCapSiLU(tau=2.0)`).
  - Persist modular ~902 MB BF16 `memt_block.safetensors` adapter checkpoints (450,931,360 trainable params) with `--resume-from`, and verify 40 MiB (`41,943,040` B) FP32 `memt-memory-v1` snapshots.

## Rule 7 — Quick Action Recipes
```bash
# Validate full Method 2A handoff kit & all 4 notebooks
python3 scripts/colab_headless_run.py validate-kit

# Plan GPU VRAM/RAM/disk resources for Qwen4-35B-A3B before provisioning
PYTHONPATH=src python3 -c "from memt_qwen4.config import MemTQwen4Config, plan_colab_resources; c = MemTQwen4Config.from_json_file('configs/qwen4_35b_a3b_fp8_memt.json'); print(plan_colab_resources(c, 'A100_80GB', mode='train'))"

# Generate 300s-safe Colab MCP snippets or google-colab-cli / agy commands
python3 scripts/colab_headless_run.py render-mcp --job-id bench-01 --work-dir /content/work --drive-output-dir /content/drive/MyDrive/QWEN--MemT-1.0/benchmarks --gpu-sku CPU -- python3 -V
python3 scripts/colab_headless_run.py render-cli --job-id train-01 --work-dir /content/work --drive-output-dir /content/drive/MyDrive/QWEN--MemT-1.0/checkpoints --gpu-sku A100_80GB -- python3 -m memt_qwen4 train --config configs/qwen4_35b_a3b_fp8_memt.json --stage cpt

# Rebuild & AST-validate all 4 fallback notebooks
python3 scripts/colab_headless_run.py build-notebooks --output-dir notebooks --verify

# Check Google Drive layout / sync plan safely (--dry-run)
python3 scripts/colab_headless_run.py sync-drive --action ensure-layout --dry-run
```
