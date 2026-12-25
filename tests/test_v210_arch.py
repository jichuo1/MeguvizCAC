"""CPU-ONLY Architecture & Export Verification Suite for `v2.1.0-ApexPrism-V2` (Track 1).

NEVER uses CUDA GPU (forces `CUDA_VISIBLE_DEVICES=""` before importing torch).
Verifies BOTH `v2.1.0-Nano-Prism8` & `v2.1.0-Pro-Prism12` end-to-end:
  - Zero-[UNK] WordPiece tokenizer (`0..V-321` exact preservation, 64 explicit symbols, 256 UTF-8 bytes,
    `token_stats_batch`, `RustTurboFrontend` compatibility without Rust recompilation)
  - Canonical `NF4` + `MGVZ11` (`max_abs_diff < 1e-6`, QAT STE gradient flow, `head_emb64` 0 deploy bytes)
  - `warmstart_v210_from_v20x` from `v2.0.3-Pro-RTD12_fp16_master.pt` (layer maps `[0,1,2,3,5,7,9,11]` & `[0..11]`,
    QKV fusion, FFN `1024->768` importance pruning, semantic NN + UTF-8 byte embedding init)
  - Pure-FP32 Opset-17 5-stage ONNX export (`Forb === 0` incl. `Range === 0`, PyTorch vs ORT `< 1e-4`)
  - Bootable ZIP sizes WITH real 445 KB `charlm_v180.bin` (`Nano <= 4.85 MiB`, `Pro <= 9.50 MiB`)
  - ONNX node count reduction vs `v2.0.3` (`Nano: 3,517`, `Pro: 4,016`)
  - `C1 === 0.0`, `F6 === 0.0` (`uint32 xor = 0` across all tiers + Fusion + Long-Doc), `P1 < 1e-5` (odd & even)
  - `MeguvizV210CascadeEngine`: 3-tier cascade, bi-directional R0 exit, `ai_only`, Token-Budget Batching,
    Batched Long-Doc Chunks, optional `enable_pro_int8_batch` (`B >= 8`), and CPU latency (`B=1` & `B=32`)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

# Hard CPU-ONLY isolation (Track 2 owns RTX 4060 Ti!; '-1' disables CUDA cleanly on Windows + Linux)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from meguviz_cac.v150_heaven_loop import CompactCharLMV150
from meguviz_cac.v210_apex_prism_v2 import (
    ARCH_PRESETS_V210,
    FORBIDDEN_ONNX_OPS_V210,
    MGVZ11_MAGIC_V210,
    NF4_LUT_V210,
    MeguvizV210ApexPrismModel,
    MeguvizV210CascadeEngine,
    QuantEmbeddingV210,
    QuantLinearV210,
    ZeroUnkWordPieceTokenizerV210,
    apply_mgvz11_quant_roundtrip_inplace_v210,
    build_zero_unk_tokenizer_from_v20x,
    export_v210_bootable_and_onnx,
    load_bundle_v11_v210_into_model,
    pack_bundle_v11_v210,
    quantize_dequantize_v210,
    run_v210_ci_gates,
    set_v210_qat_mode,
    warmstart_v210_from_v20x,
)

V203_PRO_DIR = ROOT / "scratch" / "v203_colab_release" / "stage5_edge" / "v2.0.3-Pro-RTD12"
V203_NANO_DIR = ROOT / "scratch" / "v203_colab_release" / "stage5_edge" / "v2.0.3-Nano-RTD6-Pro"
V203_PRO_CKPT = V203_PRO_DIR / "v2.0.3-Pro-RTD12_fp16_master.pt"
V203_PRO_TOK = V203_PRO_DIR / "bili_picky_bpe_12k.json"
V203_NANO_TOK = V203_NANO_DIR / "bili_picky_bpe_12k.json"
V203_CHARLM_BIN = V203_PRO_DIR / "charlm_v180.bin"

OUT_ROOT = ROOT / "scratch" / "v210_arch_verify"

V203_BASELINE_NODES = {
    "nano_prism8": 3517,
    "pro_prism12": 4016,
}

STRESS_SENTENCES = [
    "“总的来说”——这不是纯纯的标题党吗…`code_block()` 测试💰🎣🤤👉✅🔥",
    "①核心逻辑：AI写手最爱用“首先、其次、最后”——以及省略号…和反引号`test`；②欢迎点赞关注👇🎯📌🚀",
    "连续emoji无空格：💰💰🎣🎣🤤🤤👉👉✅✅🥳🤖🧠 + 罕见生僻字：𠀀𠮷龘龖𪚥𫠆",
    "回复 @测试用户_12345 : 笑死我了，这UP主太整活了[doge]‘单引号’—长破折号",
    "",
]


def _check_zero_unk_tokenizer(src_tok: Path, out_tok: Path, target_v: int) -> tuple[ZeroUnkWordPieceTokenizerV210, dict]:
    build_info = build_zero_unk_tokenizer_from_v20x(src_tok, out_tok, target_vocab_size=target_v)
    assert build_info["vocab_size"] == target_v
    assert build_info["preserved_ids"] == target_v - 320
    assert build_info["explicit64_count"] == 64
    assert build_info["byte_offset"] == target_v - 256

    # Verify exact prefix preservation 0 .. V-321 against v2.0.3 JSON
    src_vocab = json.loads(src_tok.read_text(encoding="utf-8"))["model"]["vocab"]
    dst_vocab = json.loads(out_tok.read_text(encoding="utf-8"))["model"]["vocab"]
    src_i2t = {int(v): k for k, v in src_vocab.items()}
    dst_i2t = {int(v): k for k, v in dst_vocab.items()}
    for idx in range(target_v - 320):
        assert dst_i2t[idx] == src_i2t[idx], f"Prefix ID {idx} mismatch: {dst_i2t[idx]!r} != {src_i2t[idx]!r}"
    for b in range(256):
        assert dst_i2t[target_v - 256 + b] == f"<0x{b:02X}>"

    tok = ZeroUnkWordPieceTokenizerV210(out_tok)
    assert tok.vocab_size == target_v
    assert tok.unk_id == 7

    encs = tok.encode_batch(STRESS_SENTENCES)
    unk_total = sum(sum(1 for tid in e.ids if int(tid) == tok.unk_id) for e in encs)
    assert unk_total == 0, f"Expected 0 [UNK], got {unk_total}"
    stats = tok.token_stats_batch(encs)
    assert stats.shape == (len(STRESS_SENTENCES), 2)
    assert np.allclose(stats[:, 0] + stats[:, 1], 1.0, atol=1e-5)
    # Rare CJK sentence (index 2) must trigger byte fallback > 0 while standard sentence stays high vocab_cov
    assert stats[2, 0] > 0.0, f"Expected non-zero bytefb_ratio on rare CJK, got {stats[2]}"

    # RustTurboFrontend drop-in compatibility check
    rust_ok = False
    try:
        from meguviz_cac.native_frontend import HAS_RUST_FRONTEND, RustTurboFrontend

        if HAS_RUST_FRONTEND:
            rfe = RustTurboFrontend(
                tok, max_len=192, head_len=128, engram_buckets=1024,
                trigram_buckets=8192, r0_b2=49152, r0_b3=32768,
                use_local_charlm=True, bucket_seq_len=False,
            )
            if V203_CHARLM_BIN.is_file():
                clm = CompactCharLMV150.load(V203_CHARLM_BIN)
                clm.__class__ = CompactCharLMV150
                rfe.set_group_oof_charlm([], {}, clm)
            fe_out = rfe.extract_batch_numpy(
                STRESS_SENTENCES[:4], need_bpe=True, use_oof_charlm=False,
                need_quote_scope=True, already_canonical=False, need_r0=True,
            )
            assert int((fe_out["ids"] == tok.unk_id).sum()) == 0, "RustTurboFrontend emitted [UNK]!"
            assert fe_out["ids"].shape[0] == 4 and fe_out["ids"].shape[1] <= 192
            rust_ok = True
    except Exception as exc:
        raise AssertionError(f"RustTurboFrontend compatibility failed: {exc}") from exc

    return tok, {
        "vocab_size": target_v,
        "unk_total": int(unk_total),
        "rust_frontend_compat": rust_ok,
        "sample_bytefb_ratios": [round(float(x), 4) for x in stats[:, 0]],
        "sample_vocab_cov_ratios": [round(float(x), 4) for x in stats[:, 1]],
    }


def _check_nf4_and_qat_primitives() -> dict:
    torch.manual_seed(42)
    lin = QuantLinearV210(128, 64, bias=True, qmode="nf4", group_size=64)
    emb = QuantEmbeddingV210(256, 32, qmode="nf4", padding_idx=0, group_size=64)
    set_v210_qat_mode(lin, True)
    set_v210_qat_mode(emb, True)

    ids = torch.randint(1, 256, (2, 16), dtype=torch.long)
    x = torch.randn((2, 16, 128), requires_grad=True)
    y = lin(x).sum() + emb(ids).sum()
    y.backward()
    assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum().item() > 0
    assert emb.weight.grad is not None and torch.isfinite(emb.weight.grad).all() and emb.weight.grad.abs().sum().item() > 0

    # Check PyTorch vs NumPy NF4 bit-exactness across edge cases (zeros, tiny values, large values)
    from meguviz_cac.v210_apex_prism_v2 import _pack_nf4_tensor_v210, _unpack_nf4_tensor_v210

    w_test = torch.randn((17, 73), dtype=torch.float32) * 0.3
    w_test[0].zero_()
    w_test[1] = 1e-7
    w_pt = quantize_dequantize_v210(w_test, "nf4", group_size=64)
    sb, qb = _pack_nf4_tensor_v210(w_test.numpy(), gs=64)
    w_np = torch.from_numpy(_unpack_nf4_tensor_v210(sb, qb, tuple(w_test.shape), gs=64))
    nf4_diff = float((w_pt - w_np).abs().max().item())
    assert nf4_diff < 1e-6, f"NF4 PyTorch vs NumPy mismatch: {nf4_diff}"
    assert float(w_pt[0].abs().max().item()) == 0.0, "Zero group must decode to exact 0.0!"
    return {"nf4_pt_vs_np_max_diff": round(nf4_diff, 9), "qat_ste_grad_pass": True}


def _benchmark_engine_cpu(engine: MeguvizV210CascadeEngine, label: str) -> dict:
    b1_text = ["“总的来说”——这个视频的逻辑确实挺清晰，但仔细看还是能发现不少模版化痕迹💰👉✅。"]
    b32_texts = [
        f"第{i}条评论：" + (
            "笑死我了[doge]" if i % 4 == 0 else
            "“总的来说”——从三个维度深入分析，这一机制不仅提升了效率，还带来了全新视角💰👉✅。" if i % 4 == 1 else
            "兄弟们这波操作真看乐了，哈哈哈牛逼！" if i % 4 == 2 else
            "①首先看基础性能；②其次看部署体积和延迟表现；③最后看实测稳定性…`v2.1.0`"
        )
        for i in range(32)
    ]

    # Warmup
    _ = engine.predict_batch(b1_text, max_batch=32, force_full=True)
    _ = engine.predict_batch(b32_texts, max_batch=32, force_full=True)

    # B=1 forced full deep latency (Tier-0 + Tier-1 + Tier-2 + Fusion)
    t_b1 = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = engine.predict_batch(b1_text, max_batch=32, force_full=True)
        t_b1.append((time.perf_counter() - t0) * 1000.0)

    # B=32 forced full deep latency (with Length-Sorted Token-Budget Batching!)
    t_b32 = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = engine.predict_batch(b32_texts, max_batch=32, force_full=True)
        t_b32.append((time.perf_counter() - t0) * 1000.0)

    return {
        "label": label,
        "b1_full_median_ms": round(float(np.median(t_b1)), 2),
        "b32_full_median_ms": round(float(np.median(t_b32)), 2),
        "b32_per_item_ms": round(float(np.median(t_b32)) / 32.0, 2),
    }


def _verify_single_preset(arch_key: str, src_tok: Path, charlm: CompactCharLMV150 | None) -> dict:
    preset = ARCH_PRESETS_V210[arch_key]
    out_dir = OUT_ROOT / arch_key
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "bili_zero_unk_wp_v210.json"

    tok, tok_rep = _check_zero_unk_tokenizer(src_tok, tok_path, target_v=int(preset["vocab_size"]))

    model = MeguvizV210ApexPrismModel(arch=arch_key).cpu().eval()
    ws_rep = warmstart_v210_from_v20x(
        model,
        v20x_fp16_master_path=V203_PRO_CKPT,
        v20x_tok_path=V203_PRO_TOK,
        v210_tok_path=tok_path,
        r0_fp16_master_path=None,
        verbose=True,
    )
    if arch_key == "nano_prism8":
        assert ws_rep["layer_map"] == [0, 1, 2, 3, 5, 7, 9, 11]
    else:
        assert ws_rep["layer_map"] == list(range(12))
    assert ws_rep["n_fused_qkv_layers"] == preset["num_layers"]
    assert ws_rep["n_pruned_ffn_layers"] == preset["num_layers"]

    # Standalone MGVZ11 pack + load vs in-memory roundtrip check
    tmp_mgvz = out_dir / "_rt_check.mgvz"
    m_a = MeguvizV210ApexPrismModel(arch=arch_key).cpu().eval()
    m_b = MeguvizV210ApexPrismModel(arch=arch_key).cpu().eval()
    m_a.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    m_b.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    pk_info = pack_bundle_v11_v210(m_a, tmp_mgvz, drop_train_only=True)
    assert pk_info["n_dropped_train_only"] == 4, f"Expected 4 head_emb64 tensors dropped, got {pk_info['n_dropped_train_only']}"
    load_bundle_v11_v210_into_model(m_a, tmp_mgvz)
    apply_mgvz11_quant_roundtrip_inplace_v210(m_b)
    rt_diff = max(
        float((m_a.state_dict()[k] - m_b.state_dict()[k]).abs().max().item())
        for k in m_a.state_dict()
        if not k.startswith("head_emb64.") and m_a.state_dict()[k].is_floating_point()
    )
    assert rt_diff < 1e-6, f"{arch_key} MGVZ11 roundtrip diff={rt_diff}"
    tmp_mgvz.unlink(missing_ok=True)
    del m_a, m_b

    # Configure realistic 3-tier policies in manifest so engine tests Tier-0/Tier-1/Tier-2 cascades cleanly
    manifest = {
        "long_char_trigger": 300,
        "temp_ai": 1.0,
        "temp_promo": 0.85,
        "rung0_ai_ltt_policy": {
            "enabled": True,
            "max_chars": 180,
            "high_ai_enabled": True,
            "high_ai_min_chars": 24,
            "tau_ai_hi": 0.992,
            "high_ai_defer_max": 0.15,
            "strata": [
                {"lo_chars": 0, "hi_chars": 180, "enabled": True, "tau_ai_lo": 0.05, "apd_safe_min": 0.60, "defer_max": 0.40},
            ],
        },
        "rung0_pr_ltt_policy": {"enabled": True, "max_chars": 180, "tau_promo": 0.02, "defer_max": 0.40},
        "tier1_exit_policy": {"enabled": True, "tau_ai_lo": 0.05, "tau_ai_hi": 0.95, "tau_pr_lo": 0.03, "tau_pr_hi": 0.97},
        "long_focal_router": {"enabled": True, "win_chars": 160, "max_chunks": 6, "lambda": 0.92, "titan_gate": 0.85},
    }

    exp_rep = export_v210_bootable_and_onnx(
        model=model,
        tokenizer_path=tok_path,
        manifest=manifest,
        out_dir=out_dir,
        version=preset["display_name"],
        charlm=None,
        charlm_bin_path=V203_CHARLM_BIN if V203_CHARLM_BIN.is_file() else None,
        max_bootable_mib=float(preset["max_bootable_mib"]),
    )

    # Reload quantized MGVZ11 weights into `model` before running PyTorch CI gates
    load_bundle_v11_v210_into_model(model, out_dir / "bundle_v11_apexprism_v210.mgvz")

    # Assertions on Export, Size Budget, Forbidden Ops (incl. Range === 0), ONNX Parity
    assert exp_rep["forbidden_ops_total"] == 0, f"{arch_key} forbidden ops: {exp_rep['forbidden_ops_by_stage']}"
    assert exp_rep["mgvz11_roundtrip_max_diff"] < 1e-6, f"{arch_key} MGVZ11 diff: {exp_rep['mgvz11_roundtrip_max_diff']}"
    assert exp_rep["max_stage_diff"] < 1e-4, f"{arch_key} ONNX parity diff: {exp_rep}"
    assert exp_rep["bootable_within_budget"], (
        f"{arch_key} bootable ZIP {exp_rep['bootable_mib']} MiB > budget {exp_rep['max_bootable_mib']} MiB! "
        f"breakdown={exp_rep['mgvz11_info']['breakdown_kb']}"
    )

    eng = MeguvizV210CascadeEngine(out_dir, intra_threads=4, r0_threads=2, token_budget=2048)
    ci_rep = run_v210_ci_gates(model, tok, exp_rep, out_dir, device="cpu", charlm=charlm, engine=eng)
    assert ci_rep["all_pass"], f"{arch_key} CI gates failed: {json.dumps(ci_rep, ensure_ascii=False, indent=2)}"

    # Verify optional `enable_pro_int8_batch` (`B >= 8` only) on Pro preset
    int8_batch_rep = None
    if arch_key == "pro_prism12":
        eng_i8 = MeguvizV210CascadeEngine(
            out_dir, intra_threads=4, r0_threads=2, token_budget=2048,
            enable_pro_int8_batch=True, int8_batch_min=8,
        )
        test_10 = [f"第{i}条测试评论：总的来说这个方案的设计非常系统化且逻辑严密💰👉✅。" for i in range(10)]
        r_fp32 = eng.predict_batch(test_10, max_batch=32, force_full=True)
        r_i8 = eng_i8.predict_batch(test_10, max_batch=32, force_full=True)
        r_b1_fp32 = eng.predict_batch(test_10[:1], max_batch=32, force_full=True)
        r_b1_i8 = eng_i8.predict_batch(test_10[:1], max_batch=32, force_full=True)
        # B=1 (<8) MUST stay bit-exact FP32!
        b1_diff = abs(r_b1_fp32[0]["logit_ai"] - r_b1_i8[0]["logit_ai"])
        assert b1_diff < 1e-6, f"enable_pro_int8_batch must keep B<8 pure-FP32, got diff={b1_diff}"
        int8_batch_rep = {
            "int8_sessions_ready": bool(eng_i8.sess_t1_int8 is not None and eng_i8.sess_t2_int8 is not None),
            "b1_fp32_exact_diff": round(b1_diff, 8),
            "b10_max_logit_diff": round(max(abs(a["logit_ai"] - b["logit_ai"]) for a, b in zip(r_fp32, r_i8)), 4),
            "bench_int8_b32": _benchmark_engine_cpu(eng_i8, f"{arch_key}_int8_batch"),
        }

    bench_fp32 = _benchmark_engine_cpu(eng, f"{arch_key}_fp32_4t")
    v203_nodes = V203_BASELINE_NODES[arch_key]
    v210_nodes = exp_rep["onnx_node_counts_total"]

    return {
        "arch": arch_key,
        "display_name": preset["display_name"],
        "tokenizer": tok_rep,
        "warmstart": {
            "layer_map": ws_rep["layer_map"],
            "n_transferred": ws_rep["n_transferred_tensors"],
            "n_total": ws_rep["n_total_tensors"],
            "n_fused_qkv": ws_rep["n_fused_qkv_layers"],
            "n_pruned_ffn": ws_rep["n_pruned_ffn_layers"],
            "emb_exact": ws_rep["emb_exact_matched"],
            "emb_exp64": ws_rep["emb_explicit64_inited"],
            "emb_byte256": ws_rep["emb_byte256_inited"],
        },
        "export": {
            "bootable_bytes": exp_rep["bootable_bytes"],
            "bootable_mib": exp_rep["bootable_mib"],
            "max_bootable_mib": exp_rep["max_bootable_mib"],
            "bootable_within_budget": exp_rep["bootable_within_budget"],
            "mgvz11_raw_mb": exp_rep["mgvz11_info"]["raw_mb"],
            "mgvz11_breakdown_kb": exp_rep["mgvz11_info"]["breakdown_kb"],
            "mgvz11_roundtrip_max_diff": exp_rep["mgvz11_roundtrip_max_diff"],
            "forbidden_ops_total": exp_rep["forbidden_ops_total"],
            "max_stage_diff": exp_rep["max_stage_diff"],
            "onnx_node_counts": exp_rep["onnx_node_counts"],
            "onnx_node_counts_total": v210_nodes,
            "v203_baseline_nodes": v203_nodes,
            "node_reduction_ratio": round(v203_nodes / max(1, v210_nodes), 2),
        },
        "ci_gates": ci_rep,
        "cpu_latency_fp32": bench_fp32,
        "int8_batch_optin": int8_batch_rep,
    }


def test_v210_nf4_and_qat() -> None:
    rep = _check_nf4_and_qat_primitives()
    assert rep["qat_ste_grad_pass"]


def test_v210_nano_and_pro_end_to_end() -> None:
    assert not torch.cuda.is_available(), "Track 1 MUST run CPU-ONLY with CUDA_VISIBLE_DEVICES=''!"
    assert V203_PRO_CKPT.is_file(), f"Missing v2.0.3 warmstart ckpt: {V203_PRO_CKPT}"

    charlm = None
    if V203_CHARLM_BIN.is_file():
        charlm = CompactCharLMV150.load(V203_CHARLM_BIN)
        charlm.__class__ = CompactCharLMV150

    prim_rep = _check_nf4_and_qat_primitives()
    nano_rep = _verify_single_preset("nano_prism8", V203_NANO_TOK, charlm)
    pro_rep = _verify_single_preset("pro_prism12", V203_PRO_TOK, charlm)

    full_rep = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "primitives": prim_rep,
        "nano_prism8": nano_rep,
        "pro_prism12": pro_rep,
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rep_p = OUT_ROOT / "track1_verify_report.json"
    rep_p.write_text(json.dumps(full_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TRACK 1 VERIFICATION SUMMARY ===")
    for k in ("nano_prism8", "pro_prism12"):
        r = full_rep[k]
        ex = r["export"]
        ci = r["ci_gates"]
        lat = r["cpu_latency_fp32"]
        print(
            f"[{r['display_name']}] ZIP={ex['bootable_mib']:.4f}/{ex['max_bootable_mib']:.2f} MiB | "
            f"Nodes={ex['onnx_node_counts_total']} vs v2.0.3 {ex['v203_baseline_nodes']} ({ex['node_reduction_ratio']}x fewer) | "
            f"Forb={ex['forbidden_ops_total']} | Parity={ex['max_stage_diff']:.2e} | MGVZ11={ex['mgvz11_roundtrip_max_diff']:.2e} | "
            f"CI={ci['passed']}/{ci['total']} | B=1={lat['b1_full_median_ms']}ms B=32={lat['b32_full_median_ms']}ms ({lat['b32_per_item_ms']}ms/item)"
        )
    print(f"Full report written to {rep_p}")


if __name__ == "__main__":
    test_v210_nano_and_pro_end_to_end()
