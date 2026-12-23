#!/usr/bin/env bash
# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

# MeguvizCAC v1.8.0-MesospherePrime 3-Track Runner on Colab G4 (NVIDIA RTX PRO 6000 Blackwell 96 GB)
#
#   Track 1 (`v1.8.0-Base`):  Born-Again R0-Turbo v2 (H=160) + H=256/FFN=640/d_kv=128 + B2b + H7 + DynaSeam-v2
#   Track 2 (`v1.8.0-Prime`): Flagship! Born-Again R0-Turbo v2 (H=160) + H=288/FFN=640/d_kv=128 + B2b + H7 + DynaSeam-v2
#   Track 3 (`v1.8.0-R0Max`): R0-Heavy Ablation! R0-Turbo Max (H=192, 64K/32K) + H=256/FFN=640/d_kv=128 + B2b + H7
#
# Zero `nohup`, pure LF, reuses content-hash-keyed Rust v4 wheel cache + `v180_superteacher/` + `v180_data/`.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/MeguvizCAC}"
V11_DATA_DIR="${V11_DATA_DIR:-/content/v11_data}"
V123_BUNDLE_DIR="${V123_BUNDLE_DIR:-/content/v123_bundle}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/MeguvizCAC}"
V07_DRIVE_DIR="${V07_DRIVE_DIR:-$DRIVE_ROOT/v070_omniveritas}"
V11_DRIVE_DIR="${V11_DRIVE_DIR:-$DRIVE_ROOT/v110_omniguard}"
V161_DATA_DIR="${V161_DATA_DIR:-$DRIVE_ROOT/v161_data}"
V161_DRIVE_OUT="${V161_DRIVE_OUT:-$DRIVE_ROOT/v161_production}"
V180_DATA_DIR="${V180_DATA_DIR:-$DRIVE_ROOT/v180_data}"
V180_ST_DIR="${V180_ST_DIR:-$DRIVE_ROOT/v180_superteacher}"
VERSION_PREFIX="${VERSION_PREFIX:-v1.8.3}"
V180_DRIVE_OUT="${V180_DRIVE_OUT:-$DRIVE_ROOT/v183_production}"
WHEEL_DIR="${WHEEL_DIR:-$DRIVE_ROOT/wheels}"

WORK_ROOT="${WORK_ROOT:-/content/out_v183}"
OUT_RTD6="$WORK_ROOT/${VERSION_PREFIX}-RTD6"
OUT_RTD="$WORK_ROOT/${VERSION_PREFIX}-RTD"
OUT_BASE="$WORK_ROOT/${VERSION_PREFIX}-Base"
OUT_PRIME="$WORK_ROOT/${VERSION_PREFIX}-Prime"
OUT_R0MAX="$WORK_ROOT/${VERSION_PREFIX}-R0Max"
SHARED_R0_V180="${SHARED_R0_V180:-$V180_DRIVE_OUT/shared_r0_${VERSION_PREFIX}_turbo.pt}"
SHARED_CHARLM="${SHARED_CHARLM:-$V161_DRIVE_OUT/shared_oof_charlm_v161.pkl}"
RTD_TOK_CACHE="${RTD_TOK_CACHE:-$V180_DRIVE_OUT/electra_rtd_wordpiece_8k.json}"
RTD6_TOK_CACHE="${RTD6_TOK_CACHE:-$V180_DRIVE_OUT/electra_rtd_wordpiece_7k.json}"
LOG_DRIVER="${LOG_DRIVER:-/content/log_${VERSION_PREFIX}_student_driver.txt}"

BS="${BS:-256}"
EVAL_BS="${EVAL_BS:-1024}"
P1_STEPS="${P1_STEPS:-4000}"
P2_STEPS="${P2_STEPS:-6000}"
P2_LR="${P2_LR:-8.0e-4}"
RTD_P2_LR="${RTD_P2_LR:-5.0e-4}"
RTD_FREEZE_STEPS="${RTD_FREEZE_STEPS:-200}"
RTD_LR_MULT="${RTD_LR_MULT:-0.30}"
RTD_LLRD="${RTD_LLRD:-0.85}"
RTD_VOCAB_SIZE="${RTD_VOCAB_SIZE:-8192}"
RTD6_VOCAB_SIZE="${RTD6_VOCAB_SIZE:-7168}"
REAL_AI_UPSAMPLE="${REAL_AI_UPSAMPLE:-1}"
SHORT_REAL_AI_UPSAMPLE="${SHORT_REAL_AI_UPSAMPLE:-2}"
EN_SYNTH_RESERVE="${EN_SYNTH_RESERVE:-1500}"
DEEP_NATURAL_FRAC="${DEEP_NATURAL_FRAC:-0.65}"
EBA_MIN_W_R0="${EBA_MIN_W_R0:-0.35}"
EBA_MIN_W_DEEP="${EBA_MIN_W_DEEP:-0.40}"
P3_QAT_STEPS="${P3_QAT_STEPS:-450}"
QAT_LR="${QAT_LR:-2.0e-5}"
SEED="${SEED:-20261231}"
RUN_TRACK_RTD6="${RUN_TRACK_RTD6:-1}"
RUN_TRACK_RTD="${RUN_TRACK_RTD:-1}"
RUN_TRACK_BASE="${RUN_TRACK_BASE:-0}"
RUN_TRACK_PRIME="${RUN_TRACK_PRIME:-0}"
RUN_TRACK_R0MAX="${RUN_TRACK_R0MAX:-0}"
MPS_PARALLEL="${MPS_PARALLEL:-0}"
USE_COMPILE="${USE_COMPILE:-0}"
COMPILE_MODE="${COMPILE_MODE:-default}"
COMPILE_DYNAMIC="${COMPILE_DYNAMIC:-1}"
AMP_BF16="${AMP_BF16:-1}"
PREFETCH_WORKERS="${PREFETCH_WORKERS:-4}"

mkdir -p "$WORK_ROOT" "$OUT_RTD6" "$OUT_RTD" "$OUT_BASE" "$OUT_PRIME" "$OUT_R0MAX" \
  "$V180_DRIVE_OUT/${VERSION_PREFIX}-RTD6" "$V180_DRIVE_OUT/${VERSION_PREFIX}-RTD" \
  "$V180_DRIVE_OUT/${VERSION_PREFIX}-Base" "$V180_DRIVE_OUT/${VERSION_PREFIX}-Prime" \
  "$V180_DRIVE_OUT/${VERSION_PREFIX}-R0Max" "$WHEEL_DIR"
cd "$REPO_DIR"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

# 0. Ensure Python export/runtime deps on fresh Colab VM
if ! python3 -c "import onnx, onnxruntime, onnxscript, tokenizers, scipy, sklearn" >/dev/null 2>&1; then
  echo "[$(date +%H:%M:%S)] Installing missing Python deps..." | tee -a "$LOG_DRIVER"
  pip install -q onnx onnxruntime onnxscript tokenizers
fi

# 1. Content-hash-keyed Rust `_meguviz_rs` v4 wheel cache
RUST_SHA8="$(cat "$REPO_DIR/meguviz_native/Cargo.toml" "$REPO_DIR/meguviz_native/src/lib.rs" | sha256sum | cut -c1-8)"
PY_TAG="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
RUST_CACHE_DIR="$WHEEL_DIR/$RUST_SHA8"
CUR_RS_SHA="$(cat /tmp/.meguviz_rs_sha8 2>/dev/null || true)"
if [ "$CUR_RS_SHA" != "$RUST_SHA8" ] || ! python3 -c "import _meguviz_rs; assert hasattr(_meguviz_rs, 'extract_v170_uisr_and_surf_batch_rs') and hasattr(_meguviz_rs.RustOOFCharLMSet, 'extract_v170_ph16_batch')" >/dev/null 2>&1; then
  mkdir -p "$RUST_CACHE_DIR"
  CACHED_WHL="$(ls -1t "$RUST_CACHE_DIR"/meguviz_native-*-"${PY_TAG}"-*x86_64.whl 2>/dev/null | head -n 1 || true)"
  if [ -n "$CACHED_WHL" ]; then
    echo "[$(date +%H:%M:%S)] Installing cached Rust wheel (sha8=$RUST_SHA8): $CACHED_WHL" | tee -a "$LOG_DRIVER"
    pip install -q --no-deps --force-reinstall "$CACHED_WHL"
  else
    echo "[$(date +%H:%M:%S)] Building Rust _meguviz_rs v4 wheel (sha8=$RUST_SHA8)..." | tee -a "$LOG_DRIVER"
    if ! command -v cargo >/dev/null 2>&1; then
      curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
      export PATH="$HOME/.cargo/bin:$PATH"
    fi
    pip install -q maturin
    TMP_WHL_DIR="$(mktemp -d)"
    maturin build --release --manifest-path "$REPO_DIR/meguviz_native/Cargo.toml" -i "$(which python3)" -o "$TMP_WHL_DIR"
    BUILT_WHL="$(ls -1t "$TMP_WHL_DIR"/meguviz_native-*-"${PY_TAG}"-*x86_64.whl | head -n 1)"
    cp -f "$BUILT_WHL" "$RUST_CACHE_DIR/"
    rm -rf "$TMP_WHL_DIR"
    pip install -q --no-deps --force-reinstall "$RUST_CACHE_DIR/$(basename "$BUILT_WHL")"
  fi
  echo "$RUST_SHA8" > /tmp/.meguviz_rs_sha8
fi

# 2. Stage local fast SSD copies of bundles & v1.8.0 Super-Teacher pool + 40K Video-Guarded Cal pack
V11_BUNDLE_ZIP="${V11_BUNDLE_ZIP:-$V11_DRIVE_DIR/v11_omniguard_all_data_bundle.zip}"
if [ ! -f "$V11_DATA_DIR/v11_wave2_longform_gold_1200.jsonl.gz" ] && [ -f "$V11_BUNDLE_ZIP" ]; then
  mkdir -p "$V11_DATA_DIR"
  python3 -c "import zipfile; zipfile.ZipFile('$V11_BUNDLE_ZIP').extractall('$V11_DATA_DIR')"
fi

for zcand in "$V161_DATA_DIR/v123_all_gold_sibling_and_delta_bundle.zip" "$DRIVE_ROOT/v123_all_gold_sibling_and_delta_bundle.zip"; do
  if [ -f "$zcand" ] && [ ! -d "$V123_BUNDLE_DIR/sibling" ]; then
    mkdir -p "$V123_BUNDLE_DIR"
    python3 -c "import zipfile; zipfile.ZipFile('$zcand').extractall('$V123_BUNDLE_DIR')"
    break
  fi
done

LOCAL_ST_POOL="/content/v180_superteacher_distill_pool.jsonl.gz"
LOCAL_CAL_40K="/content/v180_cal_vidguard_40k.jsonl.gz"
if [ -f "$V180_ST_DIR/v183_superteacher_14t_takd_pool.jsonl.gz" ]; then
  echo "[$(date +%H:%M:%S)] Staging v1.8.3 14T+TAKD-102M pool -> $LOCAL_ST_POOL" | tee -a "$LOG_DRIVER"
  ls -lh "$V180_ST_DIR/v183_superteacher_14t_takd_pool.jsonl.gz" | tee -a "$LOG_DRIVER"
  cp -f "$V180_ST_DIR/v183_superteacher_14t_takd_pool.jsonl.gz" "$LOCAL_ST_POOL"
elif [ -f "$V180_ST_DIR/v182_superteacher_14t_mined_pool.jsonl.gz" ]; then
  echo "[$(date +%H:%M:%S)] Staging v1.8.2 14T+Aux15 mined pool -> $LOCAL_ST_POOL" | tee -a "$LOG_DRIVER"
  ls -lh "$V180_ST_DIR/v182_superteacher_14t_mined_pool.jsonl.gz" | tee -a "$LOG_DRIVER"
  cp -f "$V180_ST_DIR/v182_superteacher_14t_mined_pool.jsonl.gz" "$LOCAL_ST_POOL"
elif [ -f "$V180_ST_DIR/v181_superteacher_12t_mined_pool.jsonl.gz" ]; then
  echo "[$(date +%H:%M:%S)] Staging v1.8.1 12T+Aux13 mined pool -> $LOCAL_ST_POOL" | tee -a "$LOG_DRIVER"
  ls -lh "$V180_ST_DIR/v181_superteacher_12t_mined_pool.jsonl.gz" | tee -a "$LOG_DRIVER"
  cp -f "$V180_ST_DIR/v181_superteacher_12t_mined_pool.jsonl.gz" "$LOCAL_ST_POOL"
elif [ -f "$V180_ST_DIR/v180_superteacher_distill_pool.jsonl.gz" ]; then
  cp -f "$V180_ST_DIR/v180_superteacher_distill_pool.jsonl.gz" "$LOCAL_ST_POOL"
fi
if [ -f "$V180_DATA_DIR/v180_cal_vidguard_40k.jsonl.gz" ]; then cp -u "$V180_DATA_DIR/v180_cal_vidguard_40k.jsonl.gz" "$LOCAL_CAL_40K"; fi

TOK_PATH="$V07_DRIVE_DIR/v0.7.0-r2-omniveritas-b4_bili_picky_bpe_12k.json"
[ ! -f "$TOK_PATH" ] && TOK_PATH="$V11_DRIVE_DIR/bili_picky_bpe_12k.json"
[ ! -f "$TOK_PATH" ] && TOK_PATH="$V07_DRIVE_DIR/bili_picky_bpe_12k.json"
[ ! -f "$TOK_PATH" ] && TOK_PATH="$REPO_DIR/scratch/v160_r1_smoke/bili_picky_bpe_12k.json"

COMMON_ARGS=(
  --sibling-dir "$V123_BUNDLE_DIR/sibling"
  --gold-v2-dir "$V123_BUNDLE_DIR/gold_v2"
  --wave3-dir "$V123_BUNDLE_DIR/gold_v2"
  --v11-data-dir "$V11_DATA_DIR"
  --delta-dir "$V123_BUNDLE_DIR/delta"
  --v07-tokenizer "$TOK_PATH"
  --charlm-cache "$SHARED_CHARLM"
  --batch-size "$BS"
  --eval-batch-size "$EVAL_BS"
  --p1-steps "$P1_STEPS"
  --p2-steps "$P2_STEPS"
  --p2-lr "$P2_LR"
  --p3-qat-steps "$P3_QAT_STEPS"
  --qat-lr "$QAT_LR"
  --real-ai-upsample "$REAL_AI_UPSAMPLE"
  --short-real-ai-upsample "$SHORT_REAL_AI_UPSAMPLE"
  --en-synth-reserve "$EN_SYNTH_RESERVE"
  --deep-natural-frac "$DEEP_NATURAL_FRAC"
  --eba-min-w-r0 "$EBA_MIN_W_R0"
  --eba-min-w-deep "$EBA_MIN_W_DEEP"
  --freeze-r0
  --auto-ship-gate
  --use-b2b-hopfield
  --use-m6-ph
  --use-m7-cnma-uisr
  --use-discourse-ops
  --lardo-w8-core
  --use-tcbr-r
  --use-er-dro-r
  --use-eba-h
  --fit-titanguard
  --iut-alpha-max 0.015
  --iut-max-fnr-stratum 0.015
  --prefetch-workers "$PREFETCH_WORKERS"
  --seed "$SEED"
)
[ -f "$LOCAL_ST_POOL" ] && COMMON_ARGS+=(--v180-distill-pool "$LOCAL_ST_POOL")
[ -f "$LOCAL_CAL_40K" ] && COMMON_ARGS+=(--v180-cal-pack "$LOCAL_CAL_40K")
[ "$USE_COMPILE" = "1" ] && COMMON_ARGS+=(--compile --compile-mode "$COMPILE_MODE")
[ "$COMPILE_DYNAMIC" = "1" ] && COMMON_ARGS+=(--compile-dynamic) || COMMON_ARGS+=(--no-compile-dynamic)
[ "$AMP_BF16" = "1" ] && COMMON_ARGS+=(--amp-bf16) || COMMON_ARGS+=(--no-amp-bf16)

sync_track() {
  local ver="$1"
  local src="$2"
  local dst="$V180_DRIVE_OUT/$ver"
  mkdir -p "$dst"
  cp -f "$src/metrics-${ver}.json" "$dst/" || true
  cp -f "$src/${ver}_fp16_master.pt" "$dst/" || true
  cp -f "$src/meguvizcac-${ver}-bootable-v10-prime.zip" "$dst/" || true
  cp -f "$src/meguvizcac-${ver}-4stage-onnx-fp32exact.zip" "$dst/" || true
  # Package single-file full archive for 1-click download & local blind showdown
  python3 - "$src" "$dst/meguvizcac-${ver}-full.zip" <<'PYZIP'
import sys, zipfile
from pathlib import Path
src, out_z = Path(sys.argv[1]), Path(sys.argv[2])
keep = (".mgvz", ".json", ".bin", ".onnx")
with zipfile.ZipFile(out_z, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in sorted(src.iterdir()):
        if p.is_file() and p.suffix in keep:
            zf.write(p, arcname=p.name)
PYZIP
  echo "[$(date +%H:%M:%S)] Synced $ver -> $dst (incl. meguvizcac-${ver}-full.zip)" | tee -a "$LOG_DRIVER"
}

run_track() {
  local ver="$1"
  local arch="$2"
  local out_d="$3"
  shift 3
  echo "[$(date +%H:%M:%S)] === Launching $ver (arch=$arch) ===" | tee -a "$LOG_DRIVER"
  TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_${ver}" python3 -u -m meguviz_cac.train_v180_mesosphere_prime \
    "${COMMON_ARGS[@]}" \
    --version "$ver" \
    --arch "$arch" \
    --out "$out_d" \
    --checkpoint-dir "$out_d" \
    "$@" 2>&1 | tee "$WORK_ROOT/log_${ver}.txt"
  sync_track "$ver" "$out_d"
}

# Phase 1 Shared `R0-Turbo v2` (`H=160`) trained ONCE (~2 min)
if [ ! -f "$SHARED_R0_V180" ] && ( [ "$RUN_TRACK_RTD" = "1" ] || [ "$RUN_TRACK_BASE" = "1" ] || [ "$RUN_TRACK_PRIME" = "1" ] ); then
  echo "[$(date +%H:%M:%S)] === Pre-training Shared Born-Again R0-Turbo v2 -> $SHARED_R0_V180 ===" | tee -a "$LOG_DRIVER"
  python3 -u -m meguviz_cac.train_v180_mesosphere_prime \
    "${COMMON_ARGS[@]}" \
    --version "${VERSION_PREFIX}-R0Shared" \
    --arch "base" \
    --out "$WORK_ROOT/r0_shared" \
    --checkpoint-dir "$WORK_ROOT/r0_shared" \
    --save-r0-ckpt "$SHARED_R0_V180" \
    --p1-only 2>&1 | tee "$WORK_ROOT/log_r0_shared.txt"
fi

RTD_EXTRA_ARGS=(
  --init-r0-ckpt "$SHARED_R0_V180"
  --p2-lr "$RTD_P2_LR"
  --rtd-freeze-steps "$RTD_FREEZE_STEPS"
  --rtd-lr-mult "$RTD_LR_MULT"
  --rtd-llrd "$RTD_LLRD"
  --rtd-vocab-size "$RTD_VOCAB_SIZE"
  --rtd-tokenizer-cache "$RTD_TOK_CACHE"
)
RTD6_EXTRA_ARGS=(
  --p2-lr "$RTD_P2_LR"
  --rtd-freeze-steps "$RTD_FREEZE_STEPS"
  --rtd-lr-mult "$RTD_LR_MULT"
  --rtd-llrd "$RTD_LLRD"
  --rtd-vocab-size "$RTD6_VOCAB_SIZE"
  --rtd-tokenizer-cache "$RTD6_TOK_CACHE"
)

# Launch ALL enabled student tracks
if [ "$MPS_PARALLEL" = "1" ]; then
  echo "[$(date +%H:%M:%S)] Starting CUDA MPS & launching enabled ${VERSION_PREFIX} student tracks in PARALLEL..." | tee -a "$LOG_DRIVER"
  nvidia-cuda-mps-control -d 2>/dev/null || true
  PIDS=()
  [ "$RUN_TRACK_RTD6" = "1" ] && { run_track "${VERSION_PREFIX}-RTD6" "rtd6" "$OUT_RTD6" "${RTD6_EXTRA_ARGS[@]}" & PIDS+=($!); }
  [ "$RUN_TRACK_RTD" = "1" ] && { run_track "${VERSION_PREFIX}-RTD" "rtd" "$OUT_RTD" "${RTD_EXTRA_ARGS[@]}" & PIDS+=($!); }
  [ "$RUN_TRACK_PRIME" = "1" ] && { run_track "${VERSION_PREFIX}-Prime" "prime" "$OUT_PRIME" --init-r0-ckpt "$SHARED_R0_V180" & PIDS+=($!); }
  [ "$RUN_TRACK_BASE" = "1" ] && { run_track "${VERSION_PREFIX}-Base" "base" "$OUT_BASE" --init-r0-ckpt "$SHARED_R0_V180" & PIDS+=($!); }
  [ "$RUN_TRACK_R0MAX" = "1" ] && { run_track "${VERSION_PREFIX}-R0Max" "r0max" "$OUT_R0MAX" & PIDS+=($!); }
  FAIL=0
  for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=1
  done
  [ "$FAIL" = "0" ] || { echo "[ERROR] One or more parallel ${VERSION_PREFIX} tracks failed!"; exit 1; }
else
  [ "$RUN_TRACK_RTD6" = "1" ] && run_track "${VERSION_PREFIX}-RTD6" "rtd6" "$OUT_RTD6" "${RTD6_EXTRA_ARGS[@]}"
  [ "$RUN_TRACK_RTD" = "1" ] && run_track "${VERSION_PREFIX}-RTD" "rtd" "$OUT_RTD" "${RTD_EXTRA_ARGS[@]}"
  [ "$RUN_TRACK_BASE" = "1" ] && run_track "${VERSION_PREFIX}-Base" "base" "$OUT_BASE" --init-r0-ckpt "$SHARED_R0_V180"
  [ "$RUN_TRACK_PRIME" = "1" ] && run_track "${VERSION_PREFIX}-Prime" "prime" "$OUT_PRIME" --init-r0-ckpt "$SHARED_R0_V180"
  [ "$RUN_TRACK_R0MAX" = "1" ] && run_track "${VERSION_PREFIX}-R0Max" "r0max" "$OUT_R0MAX"
fi

# Combined Scoreboard
python3 - <<'PY' "$V180_DRIVE_OUT" "$VERSION_PREFIX"
import json, sys
from pathlib import Path
root, pfx = Path(sys.argv[1]), sys.argv[2]
board = {}
for ver in (f"{pfx}-RTD6", f"{pfx}-RTD", f"{pfx}-Base", f"{pfx}-Prime", f"{pfx}-R0Max"):
    mp = root / ver / f"metrics-{ver}.json"
    if mp.is_file():
        d = json.loads(mp.read_text(encoding="utf-8"))
        board[ver] = {
            "arch": d.get("arch"), "params": d.get("total_params"),
            "bootable_mib": d.get("export", {}).get("bootable_mib"),
            "forb_ops": d.get("export", {}).get("forbidden_ops_total"),
            "ci": f"{d.get('v180_ci_gates', {}).get('passed_count')}/{d.get('v180_ci_gates', {}).get('total_count')}",
            "r0_obj": d.get("phase1_r0_best_obj"), "p2_val": d.get("phase2_best_val"),
            "winner": d.get("v180_config", {}).get("auto_ship_winner"),
            "elapsed_s": d.get("elapsed_seconds"),
        }
(root / f"{pfx}_comparison.json").write_text(json.dumps(board, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[{pfx} Scoreboard]", json.dumps(board, ensure_ascii=False, indent=2))
PY
