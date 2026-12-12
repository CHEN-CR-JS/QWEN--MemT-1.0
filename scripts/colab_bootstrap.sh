#!/usr/bin/env bash
# Fast, quota-aware Google Colab bootstrapper for QWEN--MemT-1.0 (Qwen/Qwen4-35B-A3B).
#
# Enforces the Method 2A Local Machine Zero-Bloat Hard Constraint: refuses to install
# heavy PyTorch/CUDA/transformers stacks on a local PC unless --dry-run or --allow-non-colab
# (or MEMT_ALLOW_NON_COLAB=1) is explicitly passed.

set -euo pipefail

REPO_URL="${MEMT_REPO_URL:-https://github.com/CHEN-CR-JS/QWEN--MemT-1.0.git}"
REPO_BRANCH="${MEMT_REPO_BRANCH:-main}"
REPO_DIR="${MEMT_REPO_DIR:-/content/QWEN--MemT-1.0}"
DRIVE_DIR="${MEMT_DRIVE_DIR:-/content/drive/MyDrive/QWEN--MemT-1.0}"
VENV_DIR="${MEMT_VENV_DIR:-/content/.venv-memt}"
PYTHON_VERSION="${MEMT_PYTHON_VERSION:-3.12}"
INSTALL_EXTRA="${MEMT_INSTALL_EXTRA:-colab}"
DRY_RUN="${MEMT_DRY_RUN:-0}"
ALLOW_NON_COLAB="${MEMT_ALLOW_NON_COLAB:-0}"

DRIVE_SUBDIRS=(
  "weights"
  "checkpoints"
  "datasets"
  "hf_cache"
  "wheels"
  "logs"
  "eval_reports"
  "snapshots"
  "benchmarks"
  "workspace_mirror"
)

usage() {
  cat <<'EOF'
Usage: colab_bootstrap.sh [OPTIONS]

Bootstrap a Google Colab runtime for QWEN--MemT-1.0 (Qwen/Qwen4-35B-A3B) using uv,
Google Drive cached wheelhouse, zero-duplicate HF_HOME=/content/hf_cache,
HF_XET_HIGH_PERFORMANCE=1, and transformers>=5.27.1.

Options:
  --help                  Show this help message and exit 0.
  --dry-run               Print planned commands without modifying disk or installing packages.
  --allow-non-colab       Explicit override to allow execution outside Google Colab.
  --python <version>      Python version for uv venv (default: 3.12).
  --extra <extra>         Package extra to install: colab | torch | none (default: colab).
  --repo-dir <dir>        Target repo directory (default: /content/QWEN--MemT-1.0).
  --drive-dir <dir>       Mounted Drive project dir (default: /content/drive/MyDrive/QWEN--MemT-1.0).
  --venv-dir <dir>        Target uv venv path (default: /content/.venv-memt).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --allow-non-colab)
      ALLOW_NON_COLAB=1
      shift
      ;;
    --python)
      [[ $# -ge 2 ]] || { echo "ERROR: --python requires a value" >&2; exit 2; }
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --extra)
      [[ $# -ge 2 ]] || { echo "ERROR: --extra requires a value" >&2; exit 2; }
      INSTALL_EXTRA="$2"
      shift 2
      ;;
    --repo-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --repo-dir requires a value" >&2; exit 2; }
      REPO_DIR="$2"
      shift 2
      ;;
    --drive-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --drive-dir requires a value" >&2; exit 2; }
      DRIVE_DIR="$2"
      shift 2
      ;;
    --venv-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --venv-dir requires a value" >&2; exit 2; }
      VENV_DIR="$2"
      shift 2
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${INSTALL_EXTRA}" != "none" ]]; then
  if [[ -z "${INSTALL_EXTRA}" || "${INSTALL_EXTRA}" == ,* || "${INSTALL_EXTRA}" == *, || "${INSTALL_EXTRA}" == *,,* ]]; then
    echo "ERROR: --extra must be 'none' or a comma-separated list of: colab, torch, dev (got '${INSTALL_EXTRA}')" >&2
    exit 2
  fi
  IFS=',' read -r -a _EXTRA_ITEMS <<< "${INSTALL_EXTRA}"
  for _extra_item in "${_EXTRA_ITEMS[@]}"; do
    case "${_extra_item}" in
      colab|torch|dev) ;;
      *)
        echo "ERROR: --extra item '${_extra_item}' invalid; allowed: colab, torch, dev, or none (got '${INSTALL_EXTRA}')" >&2
        exit 2
        ;;
    esac
  done
fi

is_colab_runtime() {
  if [[ ! -d "/content" ]]; then
    return 1
  fi
  if [[ -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" ]]; then
    return 0
  fi
  if command -v python3 >/dev/null 2>&1 && python3 -c "import google.colab" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

run_step() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    printf '[bootstrap] + %s\n' "$*"
    "$@"
  fi
}

# Method 2A Local Machine Zero-Bloat Hard Constraint guard
if ! is_colab_runtime && [[ "${ALLOW_NON_COLAB}" != "1" && "${DRY_RUN}" != "1" ]]; then
  cat >&2 <<'EOF'
ERROR (Method 2A Local Machine Zero-Bloat Guard):
  Refusing to install heavy PyTorch/CUDA/transformers stacks or create /content caches
  outside a Google Colab runtime!

  Per QWEN--MemT-1.0's Method 2A policy, your local PC must ONLY keep the lightweight
  git clone and google-colab-cli. All heavy packages, HF caches, datasets, and Qwen4
  weights belong strictly inside Google Colab (/content) and 30 TB Google Drive.

  To inspect planned steps safely without installing anything, pass --dry-run.
  To intentionally override on a dedicated cloud GPU VM, pass --allow-non-colab.
EOF
  exit 2
fi

echo "[bootstrap] === 1. VM & Disk Probe ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] uname -a && python3 --version && df -h /content && free -h && nvidia-smi"
else
  uname -a || true
  python3 --version || true
  free -h || true
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  else
    echo "[bootstrap] GPU: none detected (CPU runtime)"
  fi
  PROBE_DIR="/content"
  [[ -d "${PROBE_DIR}" ]] || PROBE_DIR="."
  df -h "${PROBE_DIR}" || true
  AVAIL_KB="$(df -Pk "${PROBE_DIR}" | awk 'NR==2 {print $4}')"
  AVAIL_GB="$(( AVAIL_KB / 1024 / 1024 ))"
  echo "[bootstrap] Available ephemeral disk on ${PROBE_DIR}: ${AVAIL_GB} GiB"
  if (( AVAIL_GB < 25 )); then
    echo "ERROR: Less than 25 GiB free on ${PROBE_DIR} (${AVAIL_GB} GiB); aborting." >&2
    exit 1
  elif (( AVAIL_GB < 110 )); then
    echo "[bootstrap] WARNING: ${AVAIL_GB} GiB free (<110 GiB); prefer Qwen/Qwen4-35B-A3B-FP8 or INT4 staging."
  fi
fi

echo "[bootstrap] === 2. Clone / Update Repository (shallow --depth 1) ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] git clone --depth 1 --branch ${REPO_BRANCH} ${REPO_URL} ${REPO_DIR}"
elif [[ -d "${REPO_DIR}/.git" ]]; then
  run_step git -C "${REPO_DIR}" fetch --depth 1 origin "${REPO_BRANCH}"
  run_step git -C "${REPO_DIR}" checkout -f FETCH_HEAD
else
  run_step git clone --depth 1 --branch "${REPO_BRANCH}" "${REPO_URL}" "${REPO_DIR}"
fi

echo "[bootstrap] === 3. Ensure Canonical 10-Subdir Google Drive Layout ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] mkdir -p ${DRIVE_DIR}/{weights,checkpoints,datasets,hf_cache,wheels,logs,eval_reports,snapshots,benchmarks,workspace_mirror}"
elif [[ -d "$(dirname "${DRIVE_DIR}")" ]]; then
  mkdir -p "${DRIVE_DIR}"
  for sub in "${DRIVE_SUBDIRS[@]}"; do
    mkdir -p "${DRIVE_DIR}/${sub}"
  done
  echo "[bootstrap] Verified 10 subdirectories under ${DRIVE_DIR}"
else
  echo "[bootstrap] Google Drive not mounted at $(dirname "${DRIVE_DIR}"); skipping Drive mkdir."
fi

echo "[bootstrap] === 4. Configure Zero-Duplicate HF / Xet / uv Environment ==="
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/content/hf_cache
export HUGGINGFACE_HUB_CACHE=/content/hf_cache/hub
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export UV_CACHE_DIR=/content/.cache/uv
export UV_LINK_MODE=copy

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/content/hf_cache HUGGINGFACE_HUB_CACHE=/content/hf_cache/hub UV_CACHE_DIR=/content/.cache/uv UV_LINK_MODE=copy"
  echo "[dry-run] write /content/memt_env.sh"
else
  mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${UV_CACHE_DIR}"
  cat > /content/memt_env.sh <<'EOF'
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=/content/hf_cache
export HUGGINGFACE_HUB_CACHE=/content/hf_cache/hub
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export UV_CACHE_DIR=/content/.cache/uv
export UV_LINK_MODE=copy
EOF
fi

echo "[bootstrap] === 5. Install uv & Create Python ${PYTHON_VERSION} Virtual Environment ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] command -v uv || python3 -m pip install --quiet uv"
  echo "[dry-run] uv venv --python ${PYTHON_VERSION} ${VENV_DIR}"
else
  if ! command -v uv >/dev/null 2>&1; then
    run_step python3 -m pip install --quiet uv
  fi
  if ! uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"; then
    echo "[bootstrap] WARNING: Python ${PYTHON_VERSION} unavailable via uv; falling back to system python3"
    run_step uv venv --python "$(command -v python3)" "${VENV_DIR}"
  fi
fi

echo "[bootstrap] === 6. Install memt_qwen4 (using Drive wheels/ cache if present, transformers>=5.27.1) ==="
WHEELHOUSE_DIR="${DRIVE_DIR}/wheels"
FIND_LINKS_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] check Drive wheelhouse: ${WHEELHOUSE_DIR} (*.whl -> --find-links)"
  FIND_LINKS_ARGS=(--find-links "${WHEELHOUSE_DIR}")
elif [[ -d "${WHEELHOUSE_DIR}" ]] && [[ -n "$(find "${WHEELHOUSE_DIR}" -maxdepth 1 -name '*.whl' -print -quit 2>/dev/null || true)" ]]; then
  echo "[bootstrap] Using cached Drive wheelhouse: ${WHEELHOUSE_DIR}"
  FIND_LINKS_ARGS=(--find-links "${WHEELHOUSE_DIR}")
fi

if [[ "${INSTALL_EXTRA}" == "none" ]]; then
  INSTALL_SPEC="${REPO_DIR}"
else
  INSTALL_SPEC="${REPO_DIR}[${INSTALL_EXTRA}]"
fi

run_step uv pip install --python "${VENV_DIR}/bin/python" "${FIND_LINKS_ARGS[@]}" -e "${INSTALL_SPEC}"

if [[ "${INSTALL_EXTRA}" == *colab* || "${INSTALL_EXTRA}" == *torch* ]]; then
  run_step uv pip install --python "${VENV_DIR}/bin/python" "${FIND_LINKS_ARGS[@]}" "transformers>=5.27.1"
fi

echo "[bootstrap] === 7. Smoke Verification ==="
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] ${VENV_DIR}/bin/python -c 'import memt_qwen4; print(memt_qwen4.__version__)'"
else
  "${VENV_DIR}/bin/python" -c "
import memt_qwen4
print('memt_qwen4:', memt_qwen4.__version__)
for pkg in ('torch', 'transformers', 'huggingface_hub'):
    try:
        mod = __import__(pkg)
        print(f'{pkg}:', getattr(mod, '__version__', 'installed'))
    except Exception:
        print(f'{pkg}: not installed')
"
fi

echo "[bootstrap] Bootstrap completed successfully."
