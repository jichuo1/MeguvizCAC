"""Read-only architecture probes for the XtremeLoop plan. Outputs aggregates only."""

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meguviz_cac.train_student import CODE_LIST, PRAG_TAGS
from meguviz_cac.v07_features import BiliPickyBPETokenizer, make_engram_bigram_ids, make_engram_trigram_ids
from meguviz_cac.v10_apexloop import ENGRAM_BIGRAM_BUCKETS_V10, ENGRAM_TRIGRAM_BUCKETS_V10
from meguviz_cac.v11_features import extract_style_features_56d
from meguviz_cac.v11_omniguard import CBM_AI_CONCEPTS_V11
from meguviz_cac.v12_apexnano import MeguvizV12ApexNanoModel, extract_rung0_charhash_batch, load_bundle_v7_v12_into_model
from meguviz_cac.v121_apexnano import MeguvizV121ApexNanoModel, load_bundle_v7_v121_into_model


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_slice(database, n_per_pack):
    sql = """
        SELECT s.text_sha, s.text, s.video_id, h.ai_score, h.promo_score
        FROM label_history h JOIN samples s ON s.sample_id = h.sample_id
        WHERE h.label_layer = ? AND s.split = 'train' AND s.is_eval_frozen = 0
          AND h.ai_score IS NOT NULL AND h.promo_score IS NOT NULL
        ORDER BY s.text_sha, s.sample_id LIMIT ?
    """
    rows = []
    seen = set()
    fingerprint = hashlib.sha256()
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        for pack in range(1, 7):
            layer = f"v13_hl_v2_pack{pack:02d}_gold"
            part = db.execute(sql, (layer, n_per_pack)).fetchall()
            if len(part) != n_per_pack:
                raise ValueError(f"{layer} returned {len(part)} rows, expected {n_per_pack}")
            for digest, text, video_id, ai, promo in part:
                if digest in seen:
                    raise ValueError(f"duplicate sample hash in the selected slice of {layer}")
                seen.add(digest)
                rows.append((text, f"v:{video_id}" if video_id else f"t:{digest}", ai, promo, pack))
                fingerprint.update(f"{layer}|{digest}|{ai}|{promo}\n".encode())
    return rows, fingerprint.hexdigest()


def load_model(directory, model_type, unpack, device):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok_path = directory / manifest["tokenizer_file"]
    weights = directory / manifest["bundle_v7_mgvz"]
    tok = BiliPickyBPETokenizer(tok_path)
    model = model_type(vocab_size=tok.vocab_size, num_codes=len(CODE_LIST), num_prag=len(PRAG_TAGS))
    model.eval()
    model.set_quant_mode("fp16")  # repo name for unpacked weights, no fake quantization
    unpack(model, weights)
    signature = {"version": manifest["version"], "manifest_sha256": sha256(manifest_path),
                 "mgvz_sha256": sha256(weights), "tokenizer_sha256": sha256(tok_path)}
    return model.to(device), tok, signature, manifest["fusion_weights"]


def inputs(texts, tokenizer, device, padded_length=None):
    features = [extract_style_features_56d(t) for t in texts]
    enc = [tokenizer.encode_ids(clean, max_len=256) for clean, _, _ in features]
    length = max(map(len, enc))
    width = padded_length or (length + length % 2)
    if width < length:
        raise ValueError("requested padding would truncate the sample")
    ids = np.full((len(enc), width), tokenizer.pad_id, np.int64)
    mask, bigram, trigram = (np.zeros_like(ids) for _ in range(3))
    for i, tokens in enumerate(enc):
        end = len(tokens)
        ids[i, :end] = tokens
        mask[i, :end] = 1
        bigram[i, :end] = make_engram_bigram_ids(tokens, ENGRAM_BIGRAM_BUCKETS_V10)
        trigram[i, :end] = make_engram_trigram_ids(tokens, ENGRAM_TRIGRAM_BUCKETS_V10)
    c1, c3, cm, cf, _ = extract_rung0_charhash_batch(texts)
    arrays = dict(input_ids=ids, attention_mask=mask, style_feats=np.stack([f[1] for f in features]),
                  engram_ids=bigram, trigram_ids=trigram, r0_c1=c1, r0_c3=c3, r0_mask=cm, r0_feats=cf)
    return {key: torch.from_numpy(value).to(device) for key, value in arrays.items()}


def logits(model, batch, outer_steps=2):
    out = model(**batch, outer_steps=outer_steps, return_aux=True)
    first = out["exit1_out"]
    return {key: value.detach().cpu().numpy() for key, value in {
        "r0_ai": out["logit_ai_r0"], "r0_promo": out["logit_promo_r0"],
        "r1_ai": out["logit_r1"], "r1_promo": out["logit_promo_r1"],
        "t1_ai": first["logit"], "t1_promo": first["logit_promo"],
        f"t{outer_steps}_ai": out["logit"], f"t{outer_steps}_promo": out["logit_promo"],
        "ebt": out["ebt_margin"], "mil": out["mil_peak"],
    }.items()}


def binary_metrics(labels, scores, low, high):
    valid = (labels <= low) | (labels >= high)
    y = labels[valid] >= high
    result = {"n": int(y.size), "positives": int(y.sum())}
    if np.unique(y).size == 2:
        result["auroc"] = round(float(roc_auc_score(y, scores[valid])), 6)
        result["ap"] = round(float(average_precision_score(y, scores[valid])), 6)
    return result


def promo_difference_ci(rows, labels, candidate, baseline):
    valid = (labels <= 25) | (labels >= 65)
    y, a, b = labels[valid] >= 65, candidate[valid], baseline[valid]
    groups, index = np.unique(np.asarray([row[1] for row in rows])[valid], return_inverse=True)
    gen = np.random.default_rng(1300)
    differences = []
    for _ in range(400):
        counts = np.bincount(gen.integers(len(groups), size=len(groups)), minlength=len(groups))
        w = counts[index]
        keep = w > 0
        if np.unique(y[keep]).size == 2:
            gain = (average_precision_score(y[keep], a[keep], sample_weight=w[keep])
                    - average_precision_score(y[keep], b[keep], sample_weight=w[keep]))
            differences.append(gain)
    return {"clusters": len(groups), "draws": len(differences), "seed": 1300,
            "ap_delta_percentile_95": np.quantile(differences, [0.025, 0.975]).round(6).tolist()}


def score_training_rows(model, tokenizer, device, rows, fusion):
    # Keep length sorting local to prospective inference. Restore the original row order before scoring.
    order = sorted(range(len(rows)), key=lambda i: (len(rows[i][0]), i))
    chunks = {}
    for start in range(0, len(order), 16):
        subset = order[start:start + 16]
        batch = inputs([rows[i][0] for i in subset], tokenizer, device)
        values_by_head = logits(model, batch)
        # Probe the unmodified parent's extra iteration. No third-step-specific training or calibration.
        third = logits(model, batch, outer_steps=3)
        values_by_head.update(t3_ai=third["t3_ai"], t3_promo=third["t3_promo"])
        for key, values in values_by_head.items():
            chunks.setdefault(key, []).append(values)
    inverse = np.argsort(order)
    z = {key: np.concatenate(values)[inverse] for key, values in chunks.items()}
    z["ai_parent_fused"] = fusion["w_t1"] * z["t1_ai"] + fusion["w_t2"] * z["t2_ai"] + fusion["w_ebt"] * z["ebt"]
    z["promo_half_logits"] = (z["r0_promo"] + z["t2_promo"]) / 2
    ai = np.asarray([row[2] for row in rows])
    promo = np.asarray([row[3] for row in rows])
    pack_no = np.asarray([row[4] for row in rows])
    promo_names = ("r0_promo", "t2_promo", "promo_half_logits")
    return {
        "ai": {k: binary_metrics(ai, z[k], 30, 70) for k in ("r0_ai", "t1_ai", "t2_ai", "t3_ai", "ai_parent_fused")},
        "promo": {k: binary_metrics(promo, z[k], 25, 65) for k in (*promo_names, "t3_promo")},
        "promo_by_pack": {str(p): {k: binary_metrics(promo[pack_no == p], z[k][pack_no == p], 25, 65)
                                   for k in promo_names} for p in range(1, 7)},
        "half_minus_t2": promo_difference_ci(rows, promo, z["promo_half_logits"], z["t2_promo"]),
    }


PROBES = ["确实", "这个更新我等了很久。", "这个配色我试过两次，还是上一版读起来舒服。",
          "求时间轴，后半段想回去再看一下。", "我把长评的优缺点各记了三条，明天再补实际体验。",
          "用了才知道，续航和屏幕亮度设置有关系。", "这个转场笑死我了[doge]", "这几段看完，字幕和配乐印象最深。"]


def structural_probes(model, tokenizer, device):
    pad_max = {}
    for name in ("parent", "l0_mask", "l0_l1_masks"):
        deltas = {}
        for text in PROBES:
            outputs = []
            for width in (None, 256):
                batch = inputs([text], tokenizer, device, width)
                with ExitStack() as hooks:
                    valid = batch["attention_mask"][:, None, :].float()
                    if name != "parent":
                        hooks.enter_context(model.prelude_l0.lin_dw.register_forward_pre_hook(
                            lambda module, args: (args[0] * valid,)))
                    if name == "l0_l1_masks":
                        pooled = torch.nn.functional.max_pool1d(valid, 2, 2, ceil_mode=True)
                        hooks.enter_context(model.prelude_l1.attn.lin_dw.register_forward_pre_hook(
                            lambda module, args: (args[0] * pooled,)))
                    outputs.append(logits(model, batch))
            for k, v in outputs[0].items():
                deltas[k] = max(deltas.get(k, 0.0), float(np.max(np.abs(v - outputs[1][k]))))
        pad_max[name] = {k: round(v, 8) for k, v in deltas.items()}

    batch = inputs(PROBES, tokenizer, device)
    reference = logits(model, batch)
    checks = {}
    probes = [("r1_promo_bias_plus4", model.r1_promo_head[-1].bias, 4.0),
              ("governance_concept_bias_plus12", model.cbm_enc.bias[CBM_AI_CONCEPTS_V11:], 12.0)]
    for name, parameter, amount in probes:
        saved = parameter.clone()
        try:
            parameter.add_(amount)
            modified = logits(model, batch)
        finally:
            parameter.copy_(saved)
        restored = logits(model, batch)
        checks[name] = {k: round(float(np.max(np.abs(modified[k] - reference[k]))), 8)
                        for k in ("r0_ai", "r1_ai", "t1_ai", "t2_ai", "ebt", "r1_promo", "t2_promo")}
        checks[name]["restored_max"] = round(max(float(np.max(abs(restored[k] - reference[k]))) for k in reference), 8)
    return {"n_synthetic": len(PROBES), "padding_logit_max": pad_max, "forced_full_interventions": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "master-db/meguviz_unified_corpus.sqlite3")
    parser.add_argument("--v120", type=Path, default=ROOT / "scratch/v120_r1_release")
    parser.add_argument("--v121", type=Path, default=ROOT / "scratch/v121_smoke_w3")
    parser.add_argument("--per-pack", type=int, default=1024)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.per_pack < 1:
        parser.error("--per-pack must be positive")
    torch.manual_seed(1300)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    rows, fingerprint = training_slice(args.database, args.per_pack)
    report = {"protocol": 1, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
              "torch": str(torch.__version__), "dtype": "FP32", "tf32": False, "batch": 16,
              "python": sys.version.split()[0], "cuda_build": torch.version.cuda,
              "numpy": np.__version__, "scikit_learn": version("scikit-learn"),
              "label_cutoffs": {"ai_low_high": [30, 70], "promo_low_high": [25, 65]},
              "v13_rows": len(rows), "rows_per_pack": args.per_pack, "sample_labels_sha256": fingerprint}
    with torch.inference_mode():
        m, t, report["quality_parent"], f = load_model(args.v120, MeguvizV12ApexNanoModel, load_bundle_v7_v12_into_model, args.device)
        report["train_diagnostic"] = score_training_rows(m, t, args.device, rows, f)
        del m
        m, t, report["structure_parent"], _ = load_model(args.v121, MeguvizV121ApexNanoModel, load_bundle_v7_v121_into_model, args.device)
        report["structural_probes"] = structural_probes(m, t, args.device)
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
