# Autonomous Google Colab GPU Setup Guide (Method 2A — Local Desktop Antigravity + Colab MCP)

> **Clean-Room MIT Notice:** `CHEN-CR-JS/QWEN--MemT-1.0` is an independent clean-room MIT
> implementation of the MemT-1.0 parametric memory mathematical specification (`arXiv:2610.26825v3`,
> acknowledging `MemTensor/MemT-1.0`) adapted to `Qwen/Qwen4-35B-A3B` with `memt-memory-v1`
> snapshot compatibility, built independently from scratch without copying upstream code. Keep GitHub strictly clean; store working
> weights/checkpoints on your 30 TB Google Drive and publish final trained adapters to Hugging Face.

---

## 1. HARD CONSTRAINT — Local Machine Zero-Bloat Policy

Before configuring anything, enforce this strict Method 2A storage boundary:

- **Allowed on your local PC (lightweight, only a few MB total):**
  1. `git clone https://github.com/CHEN-CR-JS/QWEN--MemT-1.0.git`
  2. Lightweight `google-colab-cli` binary + your Antigravity `mcp_config.json`
  3. Lightweight JSON/text telemetry summaries fetched on demand
- **STRICTLY FORBIDDEN on your local PC (no local weights / zero-bloat):**
  - **NEVER** download `Qwen/Qwen4-35B-A3B` (~70 GB BF16) or `Qwen/Qwen4-35B-A3B-FP8` (~36 GB) weights locally.
  - **NEVER** install heavy PyTorch, CUDA, `transformers`, or `bitsandbytes` stacks locally (`scripts/colab_bootstrap.sh` refuses to run outside Colab by default).
  - **NEVER** store training datasets, Hugging Face caches, or ~902 MB `memt_block.safetensors` checkpoints locally.
- **Data Flow Boundary:** All heavy downloads, caches, datasets, and checkpoints flow strictly between
  **Google Drive (30 TB) <-> Google Colab ephemeral `/content` SSD**. Your Local Desktop Antigravity
  Agent sends lightweight control commands over Colab MCP / `google-colab-cli` and inspects compact
  JSON/text summaries while burning **0.00 GPU CU** during coding and analysis.

---

## 2. One-Time Method 2A Local Setup (Zero-Pitfall Step-by-Step)

Method 2A pairs **Local Desktop Antigravity (Local Mode)** with **Google Colab Hosted MCP**
(`https://colaboratory.googleapis.com/mcp`) and **`google-colab-cli`**.

### Step 1 — Enable the GCP Colaboratory API

Enable `colaboratory.googleapis.com` on the Google Cloud project you use for billing/quota headers:

```bash
gcloud services enable colaboratory.googleapis.com --project="${GOOGLE_CLOUD_QUOTA_PROJECT}"
```

### Step 2 — Install `google-colab-cli` & Obtain the `colaboratory` OAuth Scope

Install the lightweight CLI tool (uses only a few MB, no ML packages):

```bash
uv tool install google-colab-cli
# or: pipx install google-colab-cli
```

Authenticate specifically with the **`colaboratory`** OAuth scope (`https://www.googleapis.com/auth/colaboratory`):

```bash
google-colab-cli auth login --scope https://www.googleapis.com/auth/colaboratory
```

> **CRITICAL PITFALL WARNING:** Do **NOT** use `gcloud auth application-default login` tokens for
> Colab Hosted MCP! Standard GCP ADC tokens omit the standalone `colaboratory` OAuth scope and will
> be rejected with `403` / `ACCESS_TOKEN_SCOPE_INSUFFICIENT`. Always obtain and refresh
> `COLAB_OAUTH_ACCESS_TOKEN` (~1 hour lifetime) via `google-colab-cli` (or run `google-colab-cli`
> directly as the CLI companion).

### Step 3 — Configure Local Antigravity `mcp_config.json` (`serverUrl`)

Open Local Desktop Antigravity -> **Settings -> MCP Servers -> Edit raw config**
(typically `~/.gemini/antigravity/mcp_config.json` or `~/.gemini/config/mcp_config.json`) and merge
[`configs/colab_mcp_config.example.json`](../configs/colab_mcp_config.example.json):

```json
{
  "mcpServers": {
    "google-colab": {
      "serverUrl": "https://colaboratory.googleapis.com/mcp",
      "headers": {
        "Authorization": "Bearer ${COLAB_OAUTH_ACCESS_TOKEN}",
        "x-goog-user-project": "${GOOGLE_CLOUD_QUOTA_PROJECT}"
      }
    }
  }
}
```

> **Schema Note:** Antigravity's remote MCP schema requires the exact case-sensitive key
> **`"serverUrl"`** (NOT `"url"`). Never commit literal OAuth tokens into git.

Verify that the Colab MCP server exposes its lifecycle tools:
`create_runtime`, `list_runtimes`, `delete_runtime`, `create_session`, and `execute_code`.

### Step 4 — Lightweight Local Clone & Automatic Skill Discovery

```bash
git clone https://github.com/CHEN-CR-JS/QWEN--MemT-1.0.git
cd QWEN--MemT-1.0
python3 scripts/colab_headless_run.py validate-kit
```

Opening this repository in Local Desktop Antigravity automatically discovers
`.agents/skills/colab-autonomous-gpu/SKILL.md`, locking the Agent to the Method 2A zero-bloat,
300s-safe async, and double-teardown protocol.

---

## 3. Verified 30 TB Google Drive Asset Hierarchy

Both project Drive folders are verified active and owner-writable:

| Folder | Drive Folder ID | Purpose |
|---|---|---|
| `QWEN--MemT-1.0` | `1FoSfc9Ejw2gUTQPq1C8Yjf0OZpmHoq0L` | 30 TB operational asset store (all 10 subdirs below) |
| `Colab Notebooks` | `1ecnariWpc19q9OFng30rHOs7dvMzGGu3` | Synced `.ipynb` visual/fallback notebooks (`application/vnd.google.colaboratory`) |

Canonical 10 subdirectories under `MyDrive/QWEN--MemT-1.0/`:

| Subdirectory | Contents | Colab Staging Policy |
|---|---|---|
| `weights/` | Optional mirrored `Qwen4-35B-A3B` / `-FP8` raw shards or `.tar` | Stream to `/content/hf_cache` if HF Hub is throttled |
| `checkpoints/` | Modular ~902 MB BF16 `memt_block.safetensors` + `metrics.jsonl` | Copy to Drive + `drive.flush_and_unmount()` |
| `datasets/` | Uncompressed `.tar` / JSONL training & eval trajectories | Stream-extract `.tar` to `/content/work/datasets` |
| `hf_cache/` | Optional Hub mirror metadata | Keep active `HF_HOME=/content/hf_cache` on Colab SSD |
| `wheels/` | Cached PyTorch / `transformers>=5.27.1` / `tiktoken` `.whl` files | Used via `uv pip install --find-links` |
| `logs/` | `status.json`, `DONE.sha256`, `stdout.log`, smoke summaries | Flushed prior to every runtime teardown |
| `eval_reports/` | JSON evaluation, ablation & TTFT/VRAM reports | Safe to inspect locally (tiny JSON) |
| `snapshots/` | Verified 40 MiB `memt-memory-v1` `.safetensors` state snapshots | Stored on Drive; never downloaded locally |
| `benchmarks/` | `benchmark_results.json` from `00_infra_benchmark.ipynb` | Analyzed via `analyze-benchmark` |
| `workspace_mirror/` | Clean release mirrors & operational handoff bundles | Synced via `drive_sync.py` |

Initialize all 10 subdirectories idempotently (zero duplicates):

```bash
python3 scripts/colab_headless_run.py sync-drive --action ensure-layout --dry-run
```

---

## 4. 300-Second MCP Timeout Bypass & Double-Layer GPU Quota Protection

Colab Hosted MCP `execute_code` enforces a hard **300-second (`MCP_EXECUTE_CODE_TIMEOUT_SECONDS = 300`)**
streaming execution limit. Never run blocking training, dataset staging, or model downloads inside a
single `execute_code` call!

### 4.1 300s-Safe Async Launch & Non-Blocking Poll

`memt_qwen4.colab.headless_runner` enforces `0 < mcp_call_budget_seconds < 300` (default `240s`):

1. **Launch (< 5s):** `launch_async_job(spec)` spawns a detached background worker
   (`start_new_session=True`), immediately writes `pid`, `status.json`, `events.jsonl`, and
   `stdout.log`, and returns a handle in milliseconds.
2. **Poll (< 2s each):** `poll_async_job(job_dir, tail_lines=40)` checks PID liveness, stall
   thresholds, and log tails without blocking.

Generate exact AST-valid MCP snippets or CLI commands from your local repo:

```bash
python3 scripts/colab_headless_run.py render-mcp \
  --job-id qwen4-cpt-01 \
  --work-dir /content/work/jobs \
  --drive-output-dir /content/drive/MyDrive/QWEN--MemT-1.0/logs/qwen4-cpt-01 \
  --gpu-sku A100_80GB -- python3 -m memt_qwen4 train --config configs/qwen4_35b_a3b_fp8_memt.json --stage cpt

python3 scripts/colab_headless_run.py render-cli \
  --job-id qwen4-cpt-01 \
  --work-dir /content/work/jobs \
  --drive-output-dir /content/drive/MyDrive/QWEN--MemT-1.0/logs/qwen4-cpt-01 \
  --gpu-sku A100_80GB -- python3 -m memt_qwen4 train --config configs/qwen4_35b_a3b_fp8_memt.json --stage cpt
```

### 4.2 Double-Layer Teardown Closed Loop

Every GPU experiment runs inside a strict two-layer teardown envelope:

```text
create_runtime (Colab MCP / google-colab-cli)
  -> stage code (GitHub --depth 1) & heavy data (Drive / HF Hub -> /content)
  -> launch_async_job (<5s) -> poll_async_job loop
  -> Layer 1 (Inner Runtime finally:):
       write status.json + DONE.sha256
       -> google.colab.drive.flush_and_unmount()   (NEVER os.sync()!)
       -> optional Drive REST API HTTP-200 commit if flush latency >= 15s
       -> unconditional google.colab.runtime.unassign()
  -> Layer 2 (Outer Caller try/finally: run_with_outer_teardown):
       -> unconditional delete_runtime (Colab MCP / google-colab-cli runtime delete)
```

Even if PyTorch hits CUDA OOM, segfaults, stalls silently, hits `max_wall_minutes`, or you press
`Ctrl+C` (`KeyboardInterrupt`), BOTH Drive persistence and GPU release are guaranteed.

---

## 5. Staged Compute Escalation & `Qwen/Qwen4-35B-A3B` Hardware Matrix

Escalate compute strictly from cheapest to largest:

| Stage | Runtime / SKU | Workload | Key Qwen4-35B-A3B Guards |
|---|---|---|---|
| **Stage 0** | CPU (`< 0.01 CU`) | `00_infra_benchmark` (Drive FUSE/API vs GitHub vs HF `hf_xet`/`hf_transfer`) | Run on CPU first to measure real transfer speeds |
| **Stage 1** | Standard GPU (`L4` / `T4`) | `01_verify_and_smoke_test` (PyTorch unit tests + ~5M synthetic proxy + live `AutoConfig`) | `transformers>=5.27.1`, `attn_implementation="sdpa"`, `output_gate_type` split (`sigmoid` vs `silu`) |
| **Stage 2** | `G4_96GB` (96 GB VRAM, 176 GB RAM) | `02_train_memt_qwen4` (`configs/qwen4_35b_a3b_memt.json`, BF16 frozen backbone) | `ple_device="cpu"`, `sharded_ple_loader=True`, ~902 MB `memt_block.safetensors` |
| **Stage 2** | `A100_80GB` / `H100_80GB` (80 GB VRAM, 167 GB RAM) | `02_train_memt_qwen4` (`configs/qwen4_35b_a3b_fp8_memt.json`, FP8 backbone + FP8 CPU PLE) | Avoids BF16 OOM; `window_steps=1`, `--resume-from` |
| **Stage 2** | `A100_40GB` (40 GB VRAM, 83.5 GB RAM) | `02_train_memt_qwen4` (`backbone_precision="int4"` + `ple_device="cpu"` + `ple_precision="fp8"`) | `sharded_ple_loader=True` prevents ~82 GB BF16 PLE concat RAM spike |
| **Stage 3** | Premium GPU | `03_eval_memt_qwen4` (recall, update, rule, abstention, `memory_read=False` ablation, 40 MiB snapshot) | Verifies exact `41,943,040` B FP32 `[1,16,256,256]x10` state |

---

## 6. Secondary Option — Colab Terminal (`agy`)

If you prefer executing directly inside a Colab Pro/Pro+ Terminal (Ubuntu 24.04 / Python 3.13 / CUDA 13.0)
with the pre-installed Antigravity CLI `agy`:

```bash
git clone --depth 1 https://github.com/CHEN-CR-JS/QWEN--MemT-1.0.git /content/QWEN--MemT-1.0
cd /content/QWEN--MemT-1.0
bash scripts/colab_bootstrap.sh --repo-dir /content/QWEN--MemT-1.0 --extra colab,dev
agy run --job-id qwen4-smoke -- python3 scripts/colab_headless_run.py run-inner \
  --job-id qwen4-smoke --work-dir /content/work/jobs \
  --drive-output-dir /content/drive/MyDrive/QWEN--MemT-1.0/logs/qwen4-smoke \
  --gpu-sku L4 -- python3 -m pytest -q tests/unit
```

---

## 7. Fallback Visual Path — 4 One-Click `.ipynb` Notebooks

All 4 self-contained nbformat v4.5 notebooks are checked into `notebooks/` and synced to Google Drive
`Colab Notebooks` (`1ecnariWpc19q9OFng30rHOs7dvMzGGu3`, MIME `application/vnd.google.colaboratory`):

1. `00_infra_benchmark.ipynb` (CPU `<0.01 CU`):
   https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/00_infra_benchmark.ipynb
2. `01_verify_and_smoke_test.ipynb` (L4/T4 GPU):
   https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/01_verify_and_smoke_test.ipynb
3. `02_train_memt_qwen4.ipynb` (Auto-SKU G4/A100/H100):
   https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/02_train_memt_qwen4.ipynb
4. `03_eval_memt_qwen4.ipynb` (Eval + 40 MiB Snapshot):
   https://colab.research.google.com/github/CHEN-CR-JS/QWEN--MemT-1.0/blob/main/notebooks/03_eval_memt_qwen4.ipynb

---

## 8. Troubleshooting

| Symptom | Root Cause | Exact Fix |
|---|---|---|
| `403 ACCESS_TOKEN_SCOPE_INSUFFICIENT` on Colab MCP | Used GCP ADC token lacking `colaboratory` scope or `colaboratory.googleapis.com` disabled | Enable `colaboratory.googleapis.com` and refresh token with `google-colab-cli auth login --scope https://www.googleapis.com/auth/colaboratory` |
| `execute_code` aborted at 300s | Blocking long command run synchronously over MCP | Launch via `launch_async_job` (`mcp_call_budget_seconds=240 < 300`) and poll with `poll_async_job` |
| Files missing on Google Drive after `runtime.unassign()` | Relied on `os.sync()` instead of flushing DriveFS async upload queue | Always invoke `google.colab.drive.flush_and_unmount()` before `runtime.unassign()` (and enable `use_drive_api_commit=True` when `drive_flush_latency_s >= 15s`) |
| Host RAM OOM on `A100_40GB` (83.5 GB RAM) | Naive 128-shard BF16 PLE `Concatenate(dim=0)` spikes to ~82 GB | Keep `ple_device="cpu"`, `ple_precision="fp8"`, and `sharded_ple_loader=True` |
| `ValueError` on `flash_attention_2` | `Qwen4MoePreTrainedModel._supports_flash_attn = False` | Always use `attn_implementation="sdpa"` (or `"eager"`) |
| `google-colab-cli` rejects parallel SSH tunnels | Colab runtime permits only a single active SSH tunnel per session | Reuse one detached job runner (`launch`/`poll`) per runtime instead of opening multiple concurrent SSH tunnels |
