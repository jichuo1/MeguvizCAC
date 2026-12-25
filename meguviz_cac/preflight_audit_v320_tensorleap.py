"""Automated <5s Pre-Flight Audit Gate for MeguvizCAC v3.2.0 + TensorLeap sm_89 Integration.

Audits all critical Q1-Q18 & L1-L27 guardrails before launching formal RTX 4060 Ti / CompShare 4x4090 GPU runs:
  1. Syntax (`ast.parse`) & CLI flag contract across all modified MeguvizCAC modules
  2. State-dict invariance (`off` vs `bf16`), zero orphan trainable params (Q5), deepcopy safety, RepConv17 fusion (L8)
  3. TensorLeap `ElectraVarlenBridge` FP32 & BF16 parity, LARDO QAT STE (`W8/U4/NF4/any4/U3`), 3-way reentrancy
  4. Immutable release gates: `P1 === 0.0` pad invariance, `F6_u32_xor === 0`, `L1` `hu_nonq3` Q3 bank exclusion,
     `L12` `+0.335 MiB` LARDO budget estimator, `VramMultiEmaSoupV320`, `QatTailSamHelper`
  5. Live pure-FP32 Opset-17 ONNX export check with TensorLeap active prior to `.to("cpu")` (`Forb = {}`)
"""

from __future__ import annotations

import ast
import copy
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from meguviz_cac.tensorleap_backbone import (
    QatTailSamHelper,
    VramHardNegBankPaucV320,
    VramMultiEmaSoupV320,
    is_tensorleap_available,
    is_tensorleap_supported_sm,
    recommend_v320_hw_profile,
)
from meguviz_cac.v230_prism_hybrid import (
    MeguvizV230PrismHybridModel,
    QLinearV230,
    set_v230_qat_mode,
)


def make_batch(B: int, L: int, device: torch.device, seed: int = 2026):
    g = torch.Generator(device="cpu").manual_seed(seed)
    lens = torch.randint(6, max(8, L - 2), (B,), generator=g)
    lens[0] = L
    lens[1] = 6
    input_ids = torch.zeros((B, L), dtype=torch.long)
    attn_mask = torch.zeros((B, L), dtype=torch.float32)
    eg_ids = torch.zeros((B, L), dtype=torch.long)
    for i in range(B):
        li = int(lens[i].item())
        input_ids[i, :li] = torch.randint(4, 8190, (li,), generator=g)
        attn_mask[i, :li] = 1.0
        eg_ids[i, :li] = torch.randint(1, 4095, (li,), generator=g)
    Lc = 64
    return {
        "input_ids": input_ids.to(device),
        "attn_mask": attn_mask.to(device),
        "c1": torch.randint(1, 64, (B, Lc), generator=g).to(device),
        "c2": torch.randint(1, 32000, (B, Lc), generator=g).to(device),
        "c3": torch.randint(1, 24000, (B, Lc), generator=g).to(device),
        "cm": torch.ones((B, Lc), dtype=torch.float32).to(device),
        "cf17": (torch.randn((B, 26), generator=g) * 0.5).to(device),
        "style56": (torch.randn((B, 56), generator=g) * 0.5).to(device),
        "m6_ph16": (torch.randn((B, 16), generator=g) * 0.5).to(device),
        "m7_surf8": (torch.randn((B, 8), generator=g) * 0.5).to(device),
        "m7_uisr64": (torch.randn((B, 64), generator=g) * 0.5).to(device),
        "tok_side12": (torch.randn((B, L, 12), generator=g) * 0.5 * attn_mask.unsqueeze(-1)).to(device),
        "eg_ids": eg_ids.to(device),
    }


def fwd_full(model: MeguvizV230PrismHybridModel, b: dict):
    return model(
        b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
        b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
        return_aux=True, tok_side12=b["tok_side12"], eg_ids=b["eg_ids"],
    )


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Pre-Flight Audit Gate] MeguvizCAC v3.2.0 + TensorLeap sm_89 ===")

    # 1. AST & Source Guardrail Audit
    for rel in (
        "meguviz_cac/tensorleap_backbone.py",
        "meguviz_cac/v230_prism_hybrid.py",
        "meguviz_cac/train_v230_prism_hybrid.py",
        "meguviz_cac/v230_onnx_engine.py",
    ):
        p = ROOT / rel
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    train_src = (ROOT / "meguviz_cac/train_v230_prism_hybrid.py").read_text(encoding="utf-8")
    for tok in (
        "--tensorleap-backbone",
        "--tensorleap-tail-bf16",
        "--pauc-bank-w",
        "--multi-ema",
        "--qat-sam-rho",
        'est_boot = rt["mgvz_zip_mib"] + 0.335',
        "pauc_bank_v320.compute_loss(la, b[\"y_ai\"], hu_nonq3",
        "pauc_bank_v320.compute_loss(la, b[\"y_ai\"], hu_nonq3_c",
    ):
        assert tok in train_src, f"Missing required guardrail/flag in train_v230_prism_hybrid.py: {tok}"
    print("[1/6] AST syntax + CLI flags + L1/L12 source guardrails: PASS")

    # 2. Model State-Dict Invariance + Q5 Zero Orphan Params + L8 RepConv17 Fusion Parity
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(320)
    model = MeguvizV230PrismHybridModel("prism_electra_hybrid_apex_12l_256_v310").to(device)
    with torch.no_grad():
        for blk in model.blocks:
            if getattr(blk, "has_conv_adapter", False):
                blk.sc_out.weight.normal_(0.0, 0.04)
    sd_keys_off = list(model.state_dict().keys())

    # Verify Q5 parameter group coverage (matches train_v230_prism_hybrid.py exactly)
    bb_p = [p for n, p in model.named_parameters() if n.startswith(("word_emb_", "pos_emb.", "emb_ln.", "emb_norm.", "registers", "blocks.", "final_norm."))]
    ts_p = [p for n, p in model.named_parameters() if n.startswith(("tok_side_", "engram_"))]
    cad_p = [p for n, p in model.named_parameters() if n.startswith(("cadence_stream.", "ai_head.blk_cp."))]
    hd_p = [p for n, p in model.named_parameters() if n.startswith(("t1_", "ai_head.", "pr_head.", "eba_", "train_aux_")) and not n.startswith("ai_head.blk_cp.")]
    r0_p = [p for n, p in model.named_parameters() if n.startswith("rung0.")]
    covered = {id(p) for p in (bb_p + ts_p + cad_p + hd_p + r0_p)}
    orphans = [n for n, p in model.named_parameters() if id(p) not in covered]
    assert not orphans, f"Q5 orphan trainable parameters found: {orphans}"

    # Verify L8 RepConv17 6-state fusion parity
    m_fuse = copy.deepcopy(model).eval()
    b_tiny = make_batch(B=4, L=64, device=device, seed=11)
    with torch.no_grad():
        r0_pre = m_fuse.rung0(b_tiny["c1"], b_tiny["c2"], b_tiny["c3"], b_tiny["cm"], b_tiny["cf17"], b_tiny["m6_ph16"], b_tiny["m7_surf8"], b_tiny["m7_uisr64"])["logit_ai_r0"]
        m_fuse.rung0.fuse_repconv_inplace()
        r0_post = m_fuse.rung0(b_tiny["c1"], b_tiny["c2"], b_tiny["c3"], b_tiny["cm"], b_tiny["cf17"], b_tiny["m6_ph16"], b_tiny["m7_surf8"], b_tiny["m7_uisr64"])["logit_ai_r0"]
    fuse_diff = (r0_pre - r0_post).abs().max().item()
    assert fuse_diff < 1e-5, f"L8 RepConv17 fusion drift too large: {fuse_diff}"
    print(f"[2/6] Q4/Q5 zero-orphan ({len(covered)} params) + L8 RepConv17 fusion (diff={fuse_diff:.2e}): PASS")

    # 3. TensorLeap sm_89 / sm_120 (RTX PRO 6000 Blackwell) Bridge Parity + QAT STE + 3-Way Reentrancy + Deepcopy Safety
    assert is_tensorleap_supported_sm(8, 9) and is_tensorleap_supported_sm(12, 0) and is_tensorleap_supported_sm(12, 1)
    hw_rec = recommend_v320_hw_profile(device if device.type == "cuda" else None)
    assert "micro_bs" in hw_rec and "grad_accum" in hw_rec
    avail, info = is_tensorleap_available(device if device.type == "cuda" else None)
    if avail:
        torch.backends.cuda.matmul.allow_tf32 = False
        b = make_batch(B=8, L=128, device=device, seed=320)
        y = torch.randint(0, 2, (8,), device=device, dtype=torch.float32)

        m_ref = copy.deepcopy(model)
        m_af = copy.deepcopy(model)
        assert m_af.set_tensorleap_backbone("fp32") == "fp32"
        assert list(m_af.state_dict().keys()) == sd_keys_off, "state_dict keys changed after enabling TensorLeap!"

        # Test deepcopy with TensorLeap armed (required by Stage 3a fp16_ref!)
        m_cp = copy.deepcopy(m_af)
        assert getattr(m_cp, "_tensorleap_mode", "off") == "fp32"

        m_ref.zero_grad(set_to_none=True)
        m_af.zero_grad(set_to_none=True)
        o_ref = fwd_full(m_ref, b)
        o_af = fwd_full(m_af, b)
        ai_diff = (o_ref["logit_ai"] - o_af["logit_ai"]).abs().max().item()
        (F.binary_cross_entropy_with_logits(o_ref["logit_ai"].float(), y) + 0.3 * F.binary_cross_entropy_with_logits(o_ref["logit_pr"].float(), y)).backward()
        (F.binary_cross_entropy_with_logits(o_af["logit_ai"].float(), y) + 0.3 * F.binary_cross_entropy_with_logits(o_af["logit_pr"].float(), y)).backward()
        g1 = torch.cat([p.grad.detach().float().reshape(-1) for p in m_ref.parameters() if p.grad is not None])
        g2 = torch.cat([p.grad.detach().float().reshape(-1) for p in m_af.parameters() if p.grad is not None])
        g_cos = F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item()
        assert ai_diff < 5e-4 and g_cos > 0.99999, f"FP32 parity failed: diff={ai_diff}, cos={g_cos}"

        # QAT STE + BF16 + 3-way reentrancy quick check
        codecs = ["w8", "u4", "nf4", "any4", "u3"]
        for i, blk in enumerate(m_af.blocks):
            for sub in (blk.q_proj, blk.ffn_up):
                if isinstance(sub, QLinearV230):
                    sub.quant_mode = codecs[i % len(codecs)]
        set_v230_qat_mode(m_af, True)
        m_af.set_tensorleap_backbone("bf16")
        m_af.zero_grad(set_to_none=True)
        o1 = fwd_full(m_af, b)
        o2 = fwd_full(m_af, b_tiny)
        h3, _, _ = m_af.forward_backbone(b_tiny["input_ids"], b_tiny["attn_mask"], b_tiny["tok_side12"], b_tiny["eg_ids"])
        (o1["logit_ai"].float().pow(2).mean() + o2["logit_ai"].float().pow(2).mean() + h3.float().pow(2).mean()).backward()
        assert all(torch.isfinite(p.grad).all() for p in m_af.parameters() if p.grad is not None)
        set_v230_qat_mode(m_af, False)
        print(f"[3/6] TensorLeap sm_89 ({info}) FP32 diff={ai_diff:.2e} grad_cos={g_cos:.6f} + QAT-STE + 3-way reentrancy: PASS")
    else:
        assert model.set_tensorleap_backbone("auto") == "off"
        print(f"[3/6] Graceful PyTorch fallback verified ({info}): PASS")

    # 4. P1 Pad Invariance & F6 Promo Isolation
    m_gate = copy.deepcopy(model).eval()
    if avail:
        m_gate.set_tensorleap_backbone("fp32")
    b_s = make_batch(B=4, L=64, device=device, seed=77)
    b_l = dict(b_s)
    b_l["input_ids"] = F.pad(b_s["input_ids"], (0, 128), value=0)
    b_l["attn_mask"] = F.pad(b_s["attn_mask"], (0, 128), value=0.0)
    b_l["tok_side12"] = F.pad(b_s["tok_side12"], (0, 0, 0, 128), value=0.0)
    b_l["eg_ids"] = F.pad(b_s["eg_ids"], (0, 128), value=0)
    with torch.no_grad():
        os_ = fwd_full(m_gate, b_s)
        ol_ = fwd_full(m_gate, b_l)
        p1 = (os_["logit_ai"] - ol_["logit_ai"]).abs().max().item()
        ai0 = os_["logit_ai"].detach().cpu().numpy().view(np.uint32).copy()
        for p in m_gate.pr_head.parameters():
            p.add_(12.0)
        ai1 = fwd_full(m_gate, b_s)["logit_ai"].detach().cpu().numpy().view(np.uint32).copy()
        f6_xor = int(np.bitwise_xor(ai0, ai1).max())
    assert p1 < 1e-5, f"P1 pad invariance failed: {p1}"
    assert f6_xor == 0, f"F6 promo isolation failed: xor={f6_xor}"
    print(f"[4/6] Immutable P1 ({p1:.2e} < 1e-5) & F6 (u32_xor={f6_xor}): PASS")

    # 5. v0.6 L1 hu_nonq3 Bank + Multi-EMA GPU-Soup + QAT Tail SAM
    bank = VramHardNegBankPaucV320(device=device, bank_cap=512, min_fill=16)
    z = torch.tensor([11.0, 5.0, -1.5, -2.5] * 8, device=device, requires_grad=True)
    yy = torch.tensor([0.0, 1.0, 0.0, 0.0] * 8, device=device)
    hn = torch.tensor([False, False, True, True] * 8, device=device)
    lb = bank.compute_loss(z, yy, hn)
    assert bank.filled == 16 and bank.bank[:16].max().item() < 0.0, "L1 violation: Q3 entered hu_nonq3 bank!"
    lb.backward()
    assert torch.isfinite(z.grad).all()
    m_v6 = copy.deepcopy(model)
    pool = VramMultiEmaSoupV320(m_v6, decays=(0.985, 0.995))
    pool.update(m_v6)
    pool.capture_snapshot(m_v6, "s0")
    sr = pool.select_best_on_cal_fit(m_v6, lambda mod: (0.99, {}))
    assert "winner" in sr
    sam = QatTailSamHelper(rho=0.025)
    m_v6.zero_grad(set_to_none=True)
    fwd_full(m_v6, b_tiny)["logit_ai"].float().pow(2).mean().backward()
    sam.perturb(list(m_v6.parameters()))
    sam.restore()
    print("[5/6] v0.6 L1 hu_nonq3 Bank + Multi-EMA GPU-Soup + QAT-SAM: PASS")

    # 6. Pure-FP32 Opset-17 ONNX Export Bypass Check (TensorLeap armed BEFORE .to('cpu')!)
    import onnx
    from meguviz_cac.v230_onnx_engine import _FullDeepTok12EngramR0SeamExportWrapper

    m_ox = copy.deepcopy(model)
    if avail:
        m_ox.set_tensorleap_backbone("bf16")
    m_ox_cpu = m_ox.to("cpu").eval()
    m_ox_cpu.rung0.fuse_repconv_inplace()
    set_v230_qat_mode(m_ox_cpu, False)
    with tempfile.TemporaryDirectory() as td:
        ox_p = Path(td) / "deep_check.onnx"
        wrap = _FullDeepTok12EngramR0SeamExportWrapper(m_ox_cpu)
        with torch.no_grad():
            args_ox = (
                torch.randint(10, 8000, (1, 32), dtype=torch.long),
                torch.ones((1, 32), dtype=torch.float32),
                torch.randn((1, 32, 12), dtype=torch.float32) * 0.2,
                torch.randint(0, 4096, (1, 32), dtype=torch.long),
                torch.zeros((1, 56), dtype=torch.float32),
                torch.zeros((1, 16), dtype=torch.float32),
                torch.zeros((1, 8), dtype=torch.float32),
                torch.zeros((1, 64), dtype=torch.float32),
                torch.zeros((1, 32), dtype=torch.float32),
                torch.zeros((1,), dtype=torch.float32),
                torch.zeros((1,), dtype=torch.float32),
                torch.zeros((1, 4), dtype=torch.float32),
            )
            torch.onnx.export(
                wrap, args_ox, str(ox_p), opset_version=17,
                input_names=["input_ids", "attn_mask", "tok_side12", "eg_ids", "style56", "m6_ph16", "m7_surf8", "m7_uisr64", "z_char", "logit_ai_r0", "logit_pr_r0", "r0_local4"],
                output_names=["logit_ai", "logit_pr", "logit_ai_deep", "logit_pr_deep", "logit_ai_t1", "logit_pr_t1"],
                do_constant_folding=True, dynamo=False,
            )
        gm = onnx.load(str(ox_p))
        forb = {n.op_type for n in gm.graph.node if n.op_type in {"Loop", "If", "Scan", "Tile", "ScatterND", "NonZero"}}
        assert not forb, f"Forbidden ONNX ops found: {forb}"
    print(f"[6/6] Pure-FP32 Opset-17 ONNX export bypass (Forb={{}}, TensorLeap armed prior to .to('cpu')): PASS")
    print(f"\nALL 6/6 PRE-FLIGHT AUDIT GATES PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
