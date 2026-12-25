#!/usr/bin/env bash
set -euo pipefail

# MeguvizCAC v2.1.0-ApexPrism-V2 Colab A100 Foreground Training & Packaging Launcher
# Trains BOTH `v2.1.0-Nano-Prism8` (<=4.85 MiB) and `v2.1.0-Pro-Prism12` (<=9.50 MiB)
# Auto-prefers v2.0.4-Pro-RTD12 teacher master if present in `/content/v204_work/`,
# otherwise warm-starts seamlessly from `v2.0.3-Pro-RTD12`.

unset PYTORCH_CUDA_ALLOC_CONF || true
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true

REPO_DIR="${REPO_DIR:-/content/MeguvizCAC}"
PACK_DIR="${PACK_DIR:-/content/v210_pack}"
WORK_DIR="${WORK_DIR:-/content/v210_work}"
V204_WORK_DIR="${V204_WORK_DIR:-/content/v204_work}"
DRIVE_OUT="${DRIVE_OUT:-/content/drive/MyDrive/MeguvizCAC/v210_production}"
SEED="${SEED:-20262100}"

mkdir -p "$WORK_DIR"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_DIR"

GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]' || echo 16000)"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || echo UnknownGPU)"
if ! [[ "$GPU_MEM_MIB" =~ ^[0-9]+$ ]]; then
  GPU_MEM_MIB=16000
fi

if (( GPU_MEM_MIB >= 40000 )); then
  DEF_BS=128
  DEF_EVAL_BS=384
elif (( GPU_MEM_MIB >= 20000 )); then
  DEF_BS=128
  DEF_EVAL_BS=256
else
  DEF_BS=96
  DEF_EVAL_BS=192
fi

BS="${BS:-$DEF_BS}"
EVAL_BS="${EVAL_BS:-$DEF_EVAL_BS}"
R0_STEPS="${R0_STEPS:-500}"
LP_STEPS="${LP_STEPS:-400}"
P2A_STEPS_NANO="${P2A_STEPS_NANO:-3600}"
QAT_STEPS_NANO="${QAT_STEPS_NANO:-800}"
P2A_STEPS_PRO="${P2A_STEPS_PRO:-4200}"
QAT_STEPS_PRO="${QAT_STEPS_PRO:-900}"
LR="${LR:-2.0e-4}"
QAT_LR="${QAT_LR:-2.0e-5}"
NEW_BATCH_FRAC="${NEW_BATCH_FRAC:-0.44}"
SKIP_IF_DONE="${SKIP_IF_DONE:-1}"

DATA_DIR="$PACK_DIR/data"
BASE_DIR="$PACK_DIR/base_models"
V204_BASE_DIR="/content/v204_pack/base_models"

# Prefer v2.0.4 Pro master & release dir on same Colab VM if v2.0.4 completed,
# otherwise resolve from $PACK_DIR/base_models or /content/v204_pack/base_models
if [[ -f "$BASE_DIR/v2.0.3-Pro-RTD12/v2.0.3-Pro-RTD12_fp16_master.pt" ]]; then
  TEACHER_PRO="$BASE_DIR/v2.0.3-Pro-RTD12/v2.0.3-Pro-RTD12_fp16_master.pt"
  TEACHER_REL="$BASE_DIR/v2.0.3-Pro-RTD12"
else
  TEACHER_PRO="$V204_BASE_DIR/v2.0.3-Pro-RTD12/v2.0.3-Pro-RTD12_fp16_master.pt"
  TEACHER_REL="$V204_BASE_DIR/v2.0.3-Pro-RTD12"
fi

if [[ -f "$V204_WORK_DIR/v2.0.4-Pro-RTD12/v2.0.4-Pro-RTD12_fp16_master.pt" ]]; then
  TEACHER_PRO="$V204_WORK_DIR/v2.0.4-Pro-RTD12/v2.0.4-Pro-RTD12_fp16_master.pt"
  if [[ -f "$V204_WORK_DIR/v2.0.4-Pro-RTD12/bili_picky_bpe_12k.json" ]]; then
    TEACHER_REL="$V204_WORK_DIR/v2.0.4-Pro-RTD12"
  fi
fi

R0_INIT_ARG=()
if [[ -f "$V204_WORK_DIR/v2.0.4-Nano-RTD6-Pro/v2.0.4-Nano-RTD6-Pro_fp16_master.pt" ]]; then
  R0_INIT_ARG=(--r0-fp16-master "$V204_WORK_DIR/v2.0.4-Nano-RTD6-Pro/v2.0.4-Nano-RTD6-Pro_fp16_master.pt")
elif [[ -f "$BASE_DIR/v2.0.3-Nano-RTD6-Pro/v2.0.3-Nano-RTD6-Pro_fp16_master.pt" ]]; then
  R0_INIT_ARG=(--r0-fp16-master "$BASE_DIR/v2.0.3-Nano-RTD6-Pro/v2.0.3-Nano-RTD6-Pro_fp16_master.pt")
elif [[ -f "$V204_BASE_DIR/v2.0.3-Nano-RTD6-Pro/v2.0.3-Nano-RTD6-Pro_fp16_master.pt" ]]; then
  R0_INIT_ARG=(--r0-fp16-master "$V204_BASE_DIR/v2.0.3-Nano-RTD6-Pro/v2.0.3-Nano-RTD6-Pro_fp16_master.pt")
fi

META_V2_ARG=()
if [[ -f "$DATA_DIR/v210_meta_v2_train.jsonl.gz" ]]; then
  META_V2_ARG=(--meta-v2-train-jsonl "$DATA_DIR/v210_meta_v2_train.jsonl.gz")
fi

SHARED_R0="$WORK_DIR/shared_r0_v2.1.0_turbo.pt"
TEACHER_CACHE="${TEACHER_CACHE:-$WORK_DIR/teacher_v204_cache.npz}"

echo "=== [v2.1.0-ApexPrism-V2 Colab A100] GPU=$GPU_NAME (${GPU_MEM_MIB} MiB) | BS=$BS EVAL_BS=$EVAL_BS ==="
echo "    Teacher Pro  : $TEACHER_PRO"
echo "    Teacher Rel  : $TEACHER_REL"
echo "    Teacher Cache: $TEACHER_CACHE"
echo "    Budgets      : R0=$R0_STEPS LP=$LP_STEPS Nano=($P2A_STEPS_NANO,$QAT_STEPS_NANO) Pro=($P2A_STEPS_PRO,$QAT_STEPS_PRO) LR=$LR QAT_LR=$QAT_LR NewFrac=$NEW_BATCH_FRAC SkipDone=$SKIP_IF_DONE"

is_track_done() {
  local track_dir="$1"
  local ver="$2"
  local mjson="$track_dir/metrics-$ver.json"
  [ -f "$mjson" ] || return 1
  python3 - "$mjson" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    m = json.load(f)
rg = m.get("release_gates") or {}
ok = bool(rg) and all(bool(v) for v in rg.values())
sys.exit(0 if ok else 1)
PY
}

COMMON_DATA_ARGS=(
  --teacher-fp16-master "$TEACHER_PRO"
  --teacher-release-dir "$TEACHER_REL"
  --teacher-score-cache "$TEACHER_CACHE"
  --targeted-pack "$DATA_DIR/v210_targeted_pack.jsonl.gz"
  --replay-pool "$DATA_DIR/v210_replay_clean_64k.jsonl.gz"
  --targeted-emb64-npy "$DATA_DIR/v210_targeted_emb64.npy"
  --replay-emb64-npy "$DATA_DIR/v210_replay_emb64.npy"
  --cf-pairs-jsonl "$DATA_DIR/v210_cf_pairs.jsonl.gz"
  --cal-vidguard "$DATA_DIR/v180_cal_vidguard_40k.jsonl.gz"
  --meta11-train-jsonl "$DATA_DIR/v210_meta11_train.jsonl.gz"
  "${META_V2_ARG[@]}"
  --r0-steps "$R0_STEPS"
  --lp-steps "$LP_STEPS"
  --lr "$LR"
  --qat-lr "$QAT_LR"
  --new-batch-frac "$NEW_BATCH_FRAC"
  --batch-size "$BS"
  --eval-batch-size "$EVAL_BS"
  --seed "$SEED"
)

echo ""
if [ "$SKIP_IF_DONE" = "1" ] && [ -f "$SHARED_R0" ] && is_track_done "$WORK_DIR/v2.1.0-Nano-Prism8" "v2.1.0-Nano-Prism8"; then
  echo "=== [Track 1/2] v2.1.0-Nano-Prism8 already passed all release_gates; skipping ==="
else
  echo "=== [Track 1/2] v2.1.0-Nano-Prism8 (Zero-UNK + NF4 + 8L->L4 Exit + SkipReadout + <=4.85 MiB) ==="
  python3 -u -m meguviz_cac.train_v210_apex_prism_v2 \
    --arch nano_prism8 \
    --version v2.1.0-Nano-Prism8 \
    --max-bootable-mib 4.85 \
    "${COMMON_DATA_ARGS[@]}" \
    "${R0_INIT_ARG[@]}" \
    --tune-r0 \
    --save-r0-ckpt "$SHARED_R0" \
    --p2a-steps "$P2A_STEPS_NANO" \
    --qat-steps "$QAT_STEPS_NANO" \
    --out "$WORK_DIR/v2.1.0-Nano-Prism8"
fi

echo ""
if [ "$SKIP_IF_DONE" = "1" ] && is_track_done "$WORK_DIR/v2.1.0-Pro-Prism12" "v2.1.0-Pro-Prism12"; then
  echo "=== [Track 2/2] v2.1.0-Pro-Prism12 already passed all release_gates; skipping ==="
else
  echo "=== [Track 2/2] v2.1.0-Pro-Prism12 (Zero-UNK + W8/NF4 + 12L->L4 Exit + SkipReadout + <=9.50 MiB) ==="
  python3 -u -m meguviz_cac.train_v210_apex_prism_v2 \
    --arch pro_prism12 \
    --version v2.1.0-Pro-Prism12 \
    --max-bootable-mib 9.50 \
    "${COMMON_DATA_ARGS[@]}" \
    --init-r0-ckpt "$SHARED_R0" \
    --no-tune-r0 \
    --p2a-steps "$P2A_STEPS_PRO" \
    --qat-steps "$QAT_STEPS_PRO" \
    --out "$WORK_DIR/v2.1.0-Pro-Prism12"
fi

echo ""
echo "=== [Packaging] Creating & Verifying v2.1.0 Colab Release Archive ==="
RELEASE_ZIP="$WORK_DIR/meguvizcac-v2.1.0-ApexPrismV2-ColabRelease.zip"
python3 - <<PY
import json, pathlib, zipfile

work = pathlib.Path("$WORK_DIR")
out_zip = work / "meguvizcac-v2.1.0-ApexPrismV2-ColabRelease.zip"
tmp_zip = work / "meguvizcac-v2.1.0-ApexPrismV2-ColabRelease.zip.tmp"
if tmp_zip.exists():
    tmp_zip.unlink()

items = []
r0 = work / "shared_r0_v2.1.0_turbo.pt"
assert r0.is_file(), f"Missing {r0}"
items.append((r0, "stage5_edge/shared_r0_v2.1.0_turbo.pt"))

for m in ("v2.1.0-Nano-Prism8", "v2.1.0-Pro-Prism12"):
    d = work / m
    assert d.is_dir(), f"Missing {d}"
    mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    mt = json.loads((d / f"metrics-{m}.json").read_text(encoding="utf-8"))
    assert mf.get("rung0_pr_ltt_policy", {}).get("enabled") is True, f"rung0_pr_ltt_policy disabled in {m}"
    assert mf.get("tier1_exit_policy", {}).get("enabled") is True, f"tier1_exit_policy disabled in {m}"
    assert all(mt["release_gates"].values()), f"Release gates failed in {m}: {mt['release_gates']}"
    for p in sorted(d.iterdir()):
        if p.is_file():
            items.append((p, f"stage5_edge/{m}/{p.name}"))

with zipfile.ZipFile(tmp_zip, "w") as zf:
    for src, arc in items:
        if src.suffix.lower() == ".zip":
            zf.write(src, arcname=arc, compress_type=zipfile.ZIP_STORED)
        else:
            zf.write(src, arcname=arc, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

tmp_zip.replace(out_zip)
with zipfile.ZipFile(out_zip, "r") as zf:
    bad = zf.testzip()
    assert bad is None, f"Corrupt member in archive: {bad}"
    names = zf.namelist()

sz_mb = out_zip.stat().st_size / 1048576.0
print(f"OK v2.1.0 Release ZIP: {out_zip} ({sz_mb:.2f} MiB, {len(names)} files, testzip=PASS)")
PY

if [[ -d "/content/drive/MyDrive" ]]; then
  mkdir -p "$DRIVE_OUT"
  cp -f "$RELEASE_ZIP" "$DRIVE_OUT/"
  cp -f "$WORK_DIR/v2.1.0-Nano-Prism8/metrics-v2.1.0-Nano-Prism8.json" "$DRIVE_OUT/"
  cp -f "$WORK_DIR/v2.1.0-Pro-Prism12/metrics-v2.1.0-Pro-Prism12.json" "$DRIVE_OUT/"
  echo "Synced release archive to Google Drive: $DRIVE_OUT/$(basename "$RELEASE_ZIP")"
fi
