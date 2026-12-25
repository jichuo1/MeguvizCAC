#!/usr/bin/env bash
# MeguvizCAC-Omni v4.0 (Pack 1 Omni-AV Plugin) — CompShare 1x RTX PRO 6000 Blackwell (96GB, sm_120)
# Foreground Sequential 2-Wave Launcher (LF-only L24, L18 Triple Offline-Locked, Crash-Resumable & Cost-Guarded)
#
# Guardrails Enforced:
#   - STRICTLY SEQUENTIAL: Pre-Flight -> Stage-2 MCN Leak Audit -> Teacher Extract (NVMe mmap) ->
#     Wave 1a Audio (+ rm cache) -> Wave 1b Vision (Online SigLIP 2 + L8 BN Fold) -> Wave 2 E2E + Export
#   - Pure PyTorch BF16 + SDPA (ZERO dynamic FP8, ZERO custom Rust bridge rebuilds, ZERO /dev/shm caching)
#   - Atomic teacher snapshot pre-cache (`.download_complete` sentinel) via HF_ENDPOINT -> L18 TRIPLE OFFLINE LOCK!
#   - Permanently rejects `sv-isp3t` in both VPS_HOSTS and manually staged SHARDS_DIR
#   - Foreground execution ONLY (clears stale RUN_COMPLETE.json before run)
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/workspace/v400_omni_run}"
SHARDS_DIR="${SHARDS_DIR:-${WORK_DIR}/shards}"
SPLITS_JSON="${SPLITS_JSON:-${WORK_DIR}/curated_splits_v400.json}"
MUSAN_NPY="${MUSAN_NPY:-}"
TEACHER_DIR="${TEACHER_DIR:-${WORK_DIR}/teachers}"
HF_CACHE="${HF_CACHE:-${WORK_DIR}/hf_cache}"
PY="${PY:-python3}"

# Teacher Repo IDs (all verified 2026 Apache-2.0!)
QWEN3_ASR_REPO="${QWEN3_ASR_REPO:-Qwen/Qwen3-ASR-1.7B-hf}"
FIRERED_VAD_REPO="${FIRERED_VAD_REPO:-FireRedTeam/FireRedVAD}"
SIGLIP2_REPO="${SIGLIP2_REPO:-google/siglip2-so400m-patch16-naflex}"
FIRERED_GIT_URL="${FIRERED_GIT_URL:-https://github.com/FireRedTeam/FireRedVAD.git}"
FIRERED_GIT_MIRROR="${FIRERED_GIT_MIRROR:-https://ghfast.top/https://github.com/FireRedTeam/FireRedVAD.git}"

QWEN3_ASR_LOCAL="${QWEN3_ASR_LOCAL:-${TEACHER_DIR}/qwen3_asr_1p7b}"
FIRERED_VAD_LOCAL="${FIRERED_VAD_LOCAL:-${TEACHER_DIR}/firered_vad}"
SIGLIP2_LOCAL="${SIGLIP2_LOCAL:-${TEACHER_DIR}/siglip2_naflex}"

# Training knobs (PRO 6000 96GB Blackwell defaults)
PLAN_NAME="${PLAN_NAME:-auto}"
WIN_SEC="${WIN_SEC:-60}"
BATCH_W1A="${BATCH_W1A:-24}"
BATCH_W1B="${BATCH_W1B:-64}"
BATCH_W2="${BATCH_W2:-16}"
NUM_WORKERS="${NUM_WORKERS:-8}"
MIN_NVME_GB="${MIN_NVME_GB:-120}"
MAX_STEPS="${MAX_STEPS:-}"
QAT_STEPS="${QAT_STEPS:-}"
PULL_VPS_SHARDS="${PULL_VPS_SHARDS:-0}"
VPS_HOSTS="${VPS_HOSTS:-sv sv-cn2 la gc}"
VPS_REMOTE_SHARD_DIR="${VPS_REMOTE_SHARD_DIR:-/opt/meguviz_collector/media_shards}"

# Hard guardrail #1: sv-isp3t MUST NEVER appear in any host list!
for h in ${VPS_HOSTS}; do
  if [[ "${h,,}" == *"sv-isp3t"* ]]; then
    echo "[FATAL] sv-isp3t is permanently excluded from all media sync / collection!" >&2
    exit 91
  fi
done

if [[ -n "${MUSAN_NPY}" && ! -f "${MUSAN_NPY}" ]]; then
  echo "[FATAL] MUSAN_NPY was specified (${MUSAN_NPY}) but file does not exist!" >&2
  exit 90
fi

mkdir -p "${WORK_DIR}" "${SHARDS_DIR}" "${TEACHER_DIR}" "${HF_CACHE}"
rm -f "${WORK_DIR}/RUN_COMPLETE.json"
cd "${REPO_DIR}"

export HF_HOME="${HF_CACHE}"
export HF_HUB_CACHE="${HF_CACHE}/hub"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

echo "================================================================================"
echo "[Omni-v4.0 PRO6000] REPO_DIR=${REPO_DIR}"
echo "[Omni-v4.0 PRO6000] WORK_DIR=${WORK_DIR}  SHARDS_DIR=${SHARDS_DIR}"
echo "[Omni-v4.0 PRO6000] PLAN_NAME=${PLAN_NAME}  BS(w1a/w1b/w2)=${BATCH_W1A}/${BATCH_W1B}/${BATCH_W2}  WORKERS=${NUM_WORKERS}"
echo "================================================================================"

# ------------------------------------------------------------------------------
# 0. Hardware & Portable NVMe Pre-Check (NEVER store caches in /dev/shm!)
# ------------------------------------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

AVAIL_GB="$("${PY}" -c "import shutil; print(int(shutil.disk_usage('${WORK_DIR}').free // (1024**3)))")"
echo "[Omni-v4.0 PRO6000] NVMe free at ${WORK_DIR}: ${AVAIL_GB} GB (min=${MIN_NVME_GB} GB)"
if [[ -z "${AVAIL_GB}" ]] || (( AVAIL_GB < MIN_NVME_GB )); then
  echo "[FATAL] Insufficient NVMe free space (${AVAIL_GB:-EMPTY} GB < ${MIN_NVME_GB} GB)!" >&2
  exit 92
fi

# ------------------------------------------------------------------------------
# 1. Safe Dependency Bootstrap (NEVER clobber torch / numpy ABI / onnxruntime-gpu!)
# ------------------------------------------------------------------------------
if ! "${PY}" -c "
import av, PIL, onnx, onnxruntime, safetensors, scipy, transformers, huggingface_hub, hf_transfer
import kaldi_native_fbank, kaldiio, soundfile
v = tuple(int(x) for x in transformers.__version__.split('.')[:2])
assert v >= (5, 24), f'Need transformers >= 5.24 for Qwen3ASR + SigLIP2 NaFlex, got {transformers.__version__}'
" >/dev/null 2>&1; then
  echo "[Omni-v4.0 PRO6000] Installing/upgrading Python dependencies (preserving torch & numpy ABI)..."
  "${PY}" -m pip install -q -U "transformers>=5.24.0" "huggingface_hub>=0.29.0" hf_transfer safetensors \
    onnx Pillow av scipy kaldi-native-fbank kaldiio soundfile textgrid
  if ! "${PY}" -c "import onnxruntime" >/dev/null 2>&1; then
    "${PY}" -m pip install -q onnxruntime
  fi
fi

# Gate HF_HUB_ENABLE_HF_TRANSFER cleanly on actual importability!
if "${PY}" -c "import hf_transfer" >/dev/null 2>&1; then
  export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
else
  export HF_HUB_ENABLE_HF_TRANSFER=0
fi

# Ensure FireRedVAD Python wrapper is importable (DO NOT run FireRedVAD requirements.txt which pins torch 2.1!)
FIRERED_CODE_DIR="${TEACHER_DIR}/FireRedVAD_src"
if ! "${PY}" -c "from fireredvad import FireRedAed" >/dev/null 2>&1 && ! "${PY}" -c "from fireredasr2s.fireredvad import FireRedAed" >/dev/null 2>&1; then
  if [[ ! -f "${FIRERED_CODE_DIR}/fireredvad/__init__.py" ]]; then
    rm -rf "${FIRERED_CODE_DIR}"
    echo "[Omni-v4.0 PRO6000] Cloning FireRedTeam/FireRedVAD wrapper..."
    git clone --depth 1 "${FIRERED_GIT_URL}" "${FIRERED_CODE_DIR}" || \
      git clone --depth 1 "${FIRERED_GIT_MIRROR}" "${FIRERED_CODE_DIR}"
  fi
  export PYTHONPATH="${FIRERED_CODE_DIR}:${PYTHONPATH}"
  "${PY}" -c "from fireredvad import FireRedAed; print('[Omni-v4.0 PRO6000] FireRedAed import OK')"
fi

# ------------------------------------------------------------------------------
# 2. Optional 4-VPS WebDataset `.tar` Pull (strictly sv / sv-cn2 / la / gc, atomic partial dir)
# ------------------------------------------------------------------------------
if [[ "${PULL_VPS_SHARDS}" == "1" ]]; then
  command -v rsync >/dev/null 2>&1 || { echo "[FATAL] rsync not installed!" >&2; exit 96; }
  echo "[Omni-v4.0 PRO6000] Pulling staged .tar shards from allowed VPS fleet: ${VPS_HOSTS}"
  for h in ${VPS_HOSTS}; do
    echo "  -> rsync ${h}:${VPS_REMOTE_SHARD_DIR}/*.tar"
    rsync -av --partial-dir=.rsync-partial --include='*.tar' --exclude='*' \
      -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new" \
      "${h}:${VPS_REMOTE_SHARD_DIR}/" "${SHARDS_DIR}/"
  done
fi

# Hard guardrail #2: reject any manually staged shard originating from sv-isp3t!
if [[ -n "$(find "${SHARDS_DIR}" -maxdepth 2 -iname '*sv-isp3t*' -print -quit)" ]]; then
  echo "[FATAL] Detected sv-isp3t shard inside ${SHARDS_DIR}! Remove immediately." >&2
  exit 91
fi

SHARD_COUNT="$(find "${SHARDS_DIR}" -maxdepth 1 -name '*.tar' | wc -l | tr -d ' ')"
echo "[Omni-v4.0 PRO6000] Detected ${SHARD_COUNT} WebDataset .tar shard(s) in ${SHARDS_DIR}"
if (( SHARD_COUNT == 0 )); then
  echo "[FATAL] No .tar shards found in ${SHARDS_DIR}. Stage shards or set PULL_VPS_SHARDS=1." >&2
  exit 93
fi
if [[ ! -f "${SPLITS_JSON}" ]]; then
  echo "[FATAL] Splits manifest not found at ${SPLITS_JSON}!" >&2
  exit 94
fi

# ------------------------------------------------------------------------------
# 3. Atomic Pre-Cache of All 3 Apache-2.0 Teachers onto NVMe -> L18 TRIPLE OFFLINE LOCK!
# ------------------------------------------------------------------------------
echo "[Omni-v4.0 PRO6000] Pre-caching Apache-2.0 teachers onto NVMe (${TEACHER_DIR}) via ${HF_ENDPOINT}..."
"${PY}" - <<PYEOF
from pathlib import Path
from huggingface_hub import snapshot_download

jobs = [
    ("${QWEN3_ASR_REPO}", Path("${QWEN3_ASR_LOCAL}")),
    ("${FIRERED_VAD_REPO}", Path("${FIRERED_VAD_LOCAL}")),
    ("${SIGLIP2_REPO}", Path("${SIGLIP2_LOCAL}")),
]
for repo_id, dst in jobs:
    done_flag = dst / ".download_complete"
    if done_flag.is_file():
        print(f"  [cache-hit] {repo_id} -> {dst}", flush=True)
        continue
    print(f"  [downloading] {repo_id} -> {dst}", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(dst))
    done_flag.write_text("ok\n", encoding="utf-8")
print("[Omni-v4.0 PRO6000] All 3 Apache-2.0 teachers atomically cached on NVMe!", flush=True)
PYEOF

# Mandatory L18 Triple Offline Lock: remove `kernels` Hub auto-puller + freeze HF_HUB_OFFLINE=1!
"${PY}" -m pip uninstall -y kernels >/dev/null 2>&1 || true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
"${PY}" -c "
import transformers.utils.import_utils as iu
if hasattr(iu, 'is_kernels_available'):
    assert not iu.is_kernels_available(), 'L18 VIOLATION: kernels package still available!'
print('[Omni-v4.0 PRO6000] L18 Triple Offline Lock VERIFIED (HF_HUB_OFFLINE=1, kernels=False)')
"

# ------------------------------------------------------------------------------
# 4. Run Sequential Orchestrator STRICTLY IN FOREGROUND
# ------------------------------------------------------------------------------
CMD=(
  "${PY}" "${REPO_DIR}/meguviz_cac/run_v400_omni_pipeline.py"
  --work-dir "${WORK_DIR}"
  --shards-dir "${SHARDS_DIR}"
  --splits-json "${SPLITS_JSON}"
  --qwen3-asr-dir "${QWEN3_ASR_LOCAL}"
  --firered-vad-dir "${FIRERED_VAD_LOCAL}"
  --siglip2-dir "${SIGLIP2_LOCAL}"
  --plan-name "${PLAN_NAME}"
  --min-nvme-gb "${MIN_NVME_GB}"
  --win-sec "${WIN_SEC}"
  --batch-size-w1a "${BATCH_W1A}"
  --batch-size-w1b "${BATCH_W1B}"
  --batch-size-w2 "${BATCH_W2}"
  --num-workers "${NUM_WORKERS}"
)

if [[ -n "${MUSAN_NPY}" ]]; then
  CMD+=(--musan-npy "${MUSAN_NPY}")
fi
if [[ -n "${MAX_STEPS}" ]]; then
  CMD+=(--max-steps "${MAX_STEPS}")
fi
if [[ -n "${QAT_STEPS}" ]]; then
  CMD+=(--qat-steps "${QAT_STEPS}")
fi

echo "[Omni-v4.0 PRO6000] Executing foreground pipeline:"
printf '  %q' "${CMD[@]}"
echo ""

"${CMD[@]}" 2>&1 | tee -a "${WORK_DIR}/train_v400_omni.log"

# ------------------------------------------------------------------------------
# 5. Final Sentinel Verification & Immediate Cost-Stop Reminder (L24)
# ------------------------------------------------------------------------------
if [[ ! -f "${WORK_DIR}/RUN_COMPLETE.json" ]]; then
  echo "[FATAL] RUN_COMPLETE.json sentinel missing after pipeline exit!" >&2
  exit 95
fi

echo "================================================================================"
echo "[Omni-v4.0 PRO6000] RUN COMPLETE! Deliverables ready:"
ls -lh "${WORK_DIR}/release_pack1_omni_av/" "${WORK_DIR}/RUN_COMPLETE.json" "${WORK_DIR}/wave2_summary.json"
echo ""
echo "[L24 COST GUARD] Download release_pack1_omni_av/ & logs locally, verify zip/gates,"
echo "                 then IMMEDIATELY run: compshare instance stop <INSTANCE_ID>"
echo "================================================================================"
