#!/usr/bin/env bash
set -euo pipefail

# MeguvizCAC v2.0.4 Colab Foreground Deep Post-Training Launcher (~25-30 min on A100-80GB)
# Warm-starts from v2.0.3 Base + v2.0.2 Dual-Anchor WiSE-FT + Hard-Human Armored R0
# + CP95 IUT Promo R0 Early-Exit (cures Ghost R0 Early-Exit!) + Zero-PII Meta11 Head

unset PYTORCH_CUDA_ALLOC_CONF || true
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true

REPO_DIR="${REPO_DIR:-/content/MeguvizCAC}"
PACK_DIR="${PACK_DIR:-/content/v204_pack}"
WORK_DIR="${WORK_DIR:-/content/v204_work}"
DRIVE_OUT="${DRIVE_OUT:-/content/drive/MyDrive/MeguvizCAC/v204_production}"
PRO_W8_LAYERS="${PRO_W8_LAYERS:-4}"
SEED="${SEED:-20262040}"

mkdir -p "$WORK_DIR"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_DIR"

GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]' || echo 16000)"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || echo UnknownGPU)"
if ! [[ "$GPU_MEM_MIB" =~ ^[0-9]+$ ]]; then
  GPU_MEM_MIB=16000
fi

if (( GPU_MEM_MIB >= 40000 )); then
  DEF_BS=256
  DEF_EVAL_BS=512
elif (( GPU_MEM_MIB >= 20000 )); then
  DEF_BS=192
  DEF_EVAL_BS=384
else
  DEF_BS=128
  DEF_EVAL_BS=256
fi

BS="${BS:-$DEF_BS}"
EVAL_BS="${EVAL_BS:-$DEF_EVAL_BS}"
R0_STEPS="${R0_STEPS:-320}"
P2A_STEPS="${P2A_STEPS:-800}"
P2B_STEPS="${P2B_STEPS:-280}"
QAT_STEPS="${QAT_STEPS:-450}"

echo "=== [v2.0.4 Colab Deep Post-Train] GPU=$GPU_NAME (${GPU_MEM_MIB} MiB) | BS=$BS EVAL_BS=$EVAL_BS | PRO_W8_LAYERS=$PRO_W8_LAYERS ==="

DATA_DIR="$PACK_DIR/data"
BASE_DIR="$PACK_DIR/base_models"
SHARED_R0="$WORK_DIR/shared_r0_v2.0.4_turbo.pt"

COMMON_DATA_ARGS=(
  --targeted-pack "$DATA_DIR/v204_targeted_pack.jsonl.gz"
  --replay-pool "$DATA_DIR/v204_replay_clean_64k.jsonl.gz"
  --targeted-emb64-npy "$DATA_DIR/v204_targeted_emb64.npy"
  --replay-emb64-npy "$DATA_DIR/v204_replay_emb64.npy"
  --cf-pairs-jsonl "$DATA_DIR/v204_cf_pairs.jsonl.gz"
  --cal-vidguard "$DATA_DIR/v180_cal_vidguard_40k.jsonl.gz"
  --meta11-train-jsonl "$DATA_DIR/v204_meta11_train.jsonl.gz"
  --r0-steps "$R0_STEPS"
  --p2a-steps "$P2A_STEPS"
  --p2b-steps "$P2B_STEPS"
  --qat-steps "$QAT_STEPS"
  --fp-tail-weight 0.24
  --r0-fp-tail-weight 0.28
  --eba-min-w-r0 0.15
  --eba-min-w-deep 0.55
  --promo-iut-alpha-max 0.005
  --ai-iut-alpha-max 0.015
  --batch-size "$BS"
  --eval-batch-size "$EVAL_BS"
  --seed "$SEED"
)

echo ""
echo "=== [Track 1/2] v2.0.4-Nano-RTD6-Pro (<= 5.00 MiB + Dual-Anchor WiSE-FT + Hard-Human R0 + Ghost-Exit Cure + Meta11) ==="
python3 -u -m meguviz_cac.posttrain_v204_deep \
  "${COMMON_DATA_ARGS[@]}" \
  --base-fp16-master "$BASE_DIR/v2.0.3-Nano-RTD6-Pro/v2.0.3-Nano-RTD6-Pro_fp16_master.pt" \
  --base-release-dir "$BASE_DIR/v2.0.3-Nano-RTD6-Pro" \
  --alt-anchor-fp16-master "$BASE_DIR/v2.0.2-Nano-RTD6-Pro/v2.0.2-Nano-RTD6-Pro_fp16_master.pt" \
  --tune-r0 \
  --save-r0-ckpt "$SHARED_R0" \
  --rtd-w8-top-layers 0 \
  --max-bootable-mib 5.0 \
  --version v2.0.4-Nano-RTD6-Pro \
  --out "$WORK_DIR/v2.0.4-Nano-RTD6-Pro"

echo ""
echo "=== [Track 2/2] v2.0.4-Pro-RTD12 (top-$PRO_W8_LAYERS W8 Layers, <= 9.50 MiB + Dual-Anchor WiSE-FT + Ghost-Exit Cure + Meta11) ==="
python3 -u -m meguviz_cac.posttrain_v204_deep \
  "${COMMON_DATA_ARGS[@]}" \
  --base-fp16-master "$BASE_DIR/v2.0.3-Pro-RTD12/v2.0.3-Pro-RTD12_fp16_master.pt" \
  --base-release-dir "$BASE_DIR/v2.0.3-Pro-RTD12" \
  --alt-anchor-fp16-master "$BASE_DIR/v2.0.2-Pro-RTD12/v2.0.2-Pro-RTD12_fp16_master.pt" \
  --init-r0-ckpt "$SHARED_R0" \
  --no-tune-r0 \
  --rtd-w8-top-layers "$PRO_W8_LAYERS" \
  --max-bootable-mib 9.5 \
  --version v2.0.4-Pro-RTD12 \
  --out "$WORK_DIR/v2.0.4-Pro-RTD12"

echo ""
echo "=== [Packaging] Creating & testzip()-verifying v2.0.4 Colab Release Bundle ==="
RELEASE_ZIP="$WORK_DIR/meguvizcac-v2.0.4-ApexPrism-DeepPost-ColabRelease.zip"
python3 - <<PY
import json, pathlib, zipfile

work = pathlib.Path("$WORK_DIR")
out_zip = work / "meguvizcac-v2.0.4-ApexPrism-DeepPost-ColabRelease.zip"
tmp_zip = work / "meguvizcac-v2.0.4-ApexPrism-DeepPost-ColabRelease.zip.tmp"
if tmp_zip.exists():
    tmp_zip.unlink()

items = []
r0 = work / "shared_r0_v2.0.4_turbo.pt"
assert r0.is_file(), f"Missing {r0}"
items.append((r0, "stage5_edge/shared_r0_v2.0.4_turbo.pt"))

for m in ("v2.0.4-Nano-RTD6-Pro", "v2.0.4-Pro-RTD12"):
    d = work / m
    assert d.is_dir(), f"Missing {d}"
    mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert mf.get("rung0_pr_ltt_policy", {}).get("enabled") is True, f"Ghost R0 Exit not cured in {m}!"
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
print(f"OK Release ZIP: {out_zip} ({sz_mb:.2f} MiB, {len(names)} files, testzip=PASS)")
PY

if [[ -d "/content/drive/MyDrive" ]]; then
  mkdir -p "$DRIVE_OUT"
  cp -f "$RELEASE_ZIP" "$DRIVE_OUT/"
  cp -f "$WORK_DIR/v2.0.4-Nano-RTD6-Pro/metrics-v2.0.4-Nano-RTD6-Pro.json" "$DRIVE_OUT/"
  cp -f "$WORK_DIR/v2.0.4-Pro-RTD12/metrics-v2.0.4-Pro-RTD12.json" "$DRIVE_OUT/"
  echo "Synced release archive to Google Drive: $DRIVE_OUT/$(basename "$RELEASE_ZIP")"
fi
