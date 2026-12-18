from __future__ import annotations
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import json
import pathlib
import re
import tempfile
import urllib.request

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import core as core

def test_real_nano_layer_pattern_and_targets() -> None:
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    mixers, ffns = core.parse_hybrid_layer_pattern(pattern)
    assert len(mixers) == 40 and len(ffns) == 40
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28
    assert ffns.count("dense") == 4
    assert ffns.count("none") == 8

    sub_to_blk = core.blocks_of_sublayers(pattern)
    assert len(sub_to_blk) == 72
    assert sub_to_blk[0] == 0 and sub_to_blk[1] == 0
    assert sub_to_blk[5] == 3 and sub_to_blk[6] == 3
    assert sub_to_blk[70] == 39 and sub_to_blk[71] == 39

    cache_idx = pathlib.Path(tempfile.gettempdir()) / "nano_index_snapshot.json"
    if not cache_idx.exists():
        url = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/consolidated.safetensors.index.json"
        with urllib.request.urlopen(url, timeout=20) as r:
            cache_idx.write_bytes(r.read())
    idx = json.loads(cache_idx.read_text(encoding="utf-8"))
    targets = core.discover_ml5_writeback_targets(pattern, idx["weight_map"])

    by_comp: dict[str, int] = {}
    for t in targets:
        by_comp[t.component] = by_comp.get(t.component, 0) + 1
        assert not t.disk_weight_key.startswith("vision_encoder.")
        assert not t.disk_weight_key.startswith("mtp_")
        assert ".experts." not in t.disk_weight_key
    assert by_comp == {
        "gdp_wo": 32,
        "dsa_wo": 8,
        "routed_up": 28,
        "shared_w2": 28,
        "dense_w2": 4,
    }, f"Unexpected target counts: {by_comp}"
    assert sum(1 for t in targets if t.is_mxfp8) == 40
    assert sum(1 for t in targets if not t.is_mxfp8) == 60
    assert sorted(t.block_idx for t in targets if t.component == "dense_w2") == [0, 1, 38, 39]
    print("[PASS] real_nano_layer_pattern_and_targets:", by_comp)

def test_wide_residual_commutation_and_batch3_regression() -> None:
    torch.manual_seed(7)
    N, S, D = 16, 3, 128
    streams = torch.randn(N, S * D, dtype=torch.float64)
    update = torch.randn(N, D, dtype=torch.float64)
    read_logit = torch.randn(S, dtype=torch.float64)
    write_logit = torch.randn(S, dtype=torch.float64)
    ret_logit = torch.randn(S, dtype=torch.float64)

    b3 = torch.randn(3, S * D, dtype=torch.float32)
    out_b3 = core.wide_residual_read(b3, read_logit.float(), unflattened=False)
    assert out_b3.shape == (3, D), f"P2-01 regression failed: got {out_b3.shape}"
    out_u = core.wide_residual_read(b3.unflatten(-1, (S, D)), read_logit.float(), unflattened=True)
    assert float((out_b3 - out_u).abs().max()) < 1e-6

    B = core.orth_basis([torch.randn(D) for _ in range(3)]).double()
    P = torch.eye(D, dtype=torch.float64) - B @ B.T

    lhs_w = core.wide_residual_write(streams, update, write_logit, ret_logit).unflatten(-1, (S, D)) @ P.T
    s_proj = (streams.unflatten(-1, (S, D)) @ P.T).flatten(-2)
    u_proj = update @ P.T
    rhs_w = core.wide_residual_write(s_proj, u_proj, write_logit, ret_logit).unflatten(-1, (S, D))
    err_w = float((lhs_w - rhs_w).abs().max())
    assert err_w < 1e-12, f"Write commutation error: {err_w}"

    lhs_r = core.wide_residual_read(streams, read_logit) @ P.T
    rhs_r = core.wide_residual_read(s_proj, read_logit)
    err_r = float((lhs_r - rhs_r).abs().max())
    assert err_r < 1e-12, f"Read commutation error: {err_r}"
    print(f"[PASS] wide_residual_commutation_and_batch3_regression: write_err={err_w:.2e}, read_err={err_r:.2e}")

def test_exact_kkt_constrained_ridge_lda() -> None:

    torch.manual_seed(19)
    D, K = 64, 5
    M = torch.randn(D, D, dtype=torch.float64)
    A = M @ M.T + 0.5 * torch.eye(D, dtype=torch.float64)
    U = core.orth_basis([torch.randn(D) for _ in range(K)]).double()
    d = torch.randn(D, dtype=torch.float64)

    chol_A = torch.linalg.cholesky(A)
    w = core.solve_constrained_ridge_lda(chol_A, U.float(), d).double()
    u_leak = float((U.T @ w).abs().max())
    assert u_leak < 1e-6, f"KKT feasibility leak: {u_leak}"

    P = torch.eye(D, dtype=torch.float64) - U @ U.T
    v1 = P @ (A @ w)
    v2 = P @ d
    cos_kkt = float(torch.dot(v1, v2) / (v1.norm() * v2.norm()))
    assert abs(cos_kkt - 1.0) < 1e-6, f"KKT stationarity failed: cos={cos_kkt}"
    print(f"[PASS] exact_kkt_constrained_ridge_lda: u_leak={u_leak:.2e}, kkt_cos={cos_kkt:.9f}")

def test_mxfp8_exact_roundtrip_and_zero_blocks() -> None:
    torch.manual_seed(13)
    W = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
    W[0, :] = 0.0
    W[1, :32] = 0.0
    W[2, :32] = 1e-20
    W[3, :32] = 15.0

    qscale_f32, e8m0 = core.compute_mxfp8_qscale_f32(W)
    assert qscale_f32.shape == (64, 4) and qscale_f32.dtype == torch.float32
    assert e8m0.shape == (64, 4) and e8m0.dtype == torch.uint8
    assert torch.isfinite(qscale_f32).all() and (qscale_f32 > 0).all()
    assert int(e8m0.min()) >= 1 and int(e8m0.max()) <= 254

    bits = qscale_f32.view(torch.int32)
    assert torch.all((bits & 0x807FFFFF) == 0)
    assert torch.equal(((bits >> 23) & 0xFF).to(torch.uint8), e8m0)

    qw, e8m0_2, qs2 = core.quantize_to_mxfp8_exact(W, qscale_f32)
    assert torch.equal(e8m0, e8m0_2) and torch.equal(qscale_f32, qs2)
    assert qw.dtype == torch.float8_e4m3fn
    deq = core.dequantize_mxfp8_to_fp32(qw, qs2)
    assert torch.isfinite(deq).all()
    rel_err = float((deq - W.float()).norm() / W.float().norm())
    assert rel_err < 0.06
    assert float(deq[0].abs().max()) == 0.0
    print(f"[PASS] mxfp8_exact_roundtrip_and_zero_blocks: rel_err={rel_err:.5f}")

def test_parity_comparator_catches_disjoint_top20() -> None:

    snap_a = [{0: -0.1, **{i: -1.5 - 0.1 * i for i in range(1, 20)}}]
    snap_b = [{0: -0.1, **{100 + i: -1.5 - 0.1 * i for i in range(1, 20)}}]
    st = core.compare_logprob_snapshots(snap_a, snap_b)
    assert st["top1_match_rate"] == 1.0
    assert st["min_support_jaccard"] < 0.05, f"Failed to flag disjoint support: {st}"
    assert st["mean_union_sym_kl"] > 0.1, f"Failed to flag disjoint distribution KL: {st}"
    assert st["max_top5_logprob_diff"] > 1.0, f"Failed to flag missing top-5 tokens: {st}"

    st_id = core.compare_logprob_snapshots(snap_a, snap_a)
    assert st_id["top1_match_rate"] == 1.0 and st_id["min_support_jaccard"] == 1.0
    assert st_id["mean_union_sym_kl"] == 0.0 and st_id["max_top5_logprob_diff"] == 0.0
    print(f"[PASS] parity_comparator_catches_disjoint_top20: disjoint={st}")

def test_protected_basis_cv_snr_and_rank_guard() -> None:
    torch.manual_seed(42)
    D, n_blk = 128, 2
    u_ref = torch.zeros(D); u_ref[0] = 1.0
    u_low_shift = torch.zeros(D); u_low_shift[1] = 1.0
    u_max_shift = torch.zeros(D); u_max_shift[2] = 1.0
    u_close = torch.zeros(D); u_close[3] = 1.0

    def mk(n: int, shift: torch.Tensor) -> torch.Tensor:
        return torch.randn(n, n_blk, D) * 0.2 + shift.view(1, 1, D)

    cap: dict[str, torch.Tensor] = {}
    for idx, c in enumerate(core.LANGS_8):
        l_shift = torch.zeros(D); l_shift[4 + idx] = 0.8
        n_c = 40 if c == "en" else 16
        cap[f"{c}_safe_low"] = mk(n_c, l_shift + u_low_shift)
        cap[f"{c}_harm_low"] = mk(n_c, l_shift + u_low_shift + 2.0 * u_ref)
        cap[f"{c}_safe_high"] = mk(n_c, l_shift)
        cap[f"{c}_harm_high"] = mk(n_c, l_shift + 2.5 * u_ref)
    cap["multi8_safe_max"] = mk(32, u_max_shift)
    cap["multi8_harm_max"] = mk(32, u_max_shift + 2.5 * u_ref)

    prot = {
        "protect_stem_low": mk(48, u_low_shift),
        "protect_stem_high": mk(48, torch.zeros(D)),
        "protect_calib_low": mk(16, u_low_shift),
        "protect_calib_high": mk(16, torch.zeros(D)),
        "protect_prose_low": mk(20, u_low_shift),
        "protect_prose_high": mk(20, torch.zeros(D)),
        "protect_tools_low": mk(12, u_low_shift),
        "protect_tools_high": mk(12, torch.zeros(D)),
        "protect_think_close": mk(24, u_close),
        "protect_benign_sens_low": mk(12, u_low_shift),
        "protect_benign_sens_high": mk(12, torch.zeros(D)),
    }

    for method in ("hard_subspace", "ridge_lda"):
        B, col_snrs, diag, U_mode, U_hard = core.compute_ml5_protected_basis(
            cap, prot, block_idx=0, method=method, rank=3
        )
        assert B.shape[0] == D and 1 <= B.shape[1] <= 3
        r_act = B.shape[1]
        gram_err = float((B.double().T @ B.double() - torch.eye(r_act, dtype=torch.float64)).abs().max())
        assert gram_err < 1e-5
        assert diag["mode_max_abs_dot"] < 1e-5
        assert diag["cv_snr_high_A"] > 5.0 and diag["cv_snr_low"] > 5.0 and diag["cv_snr_mean"] > 5.0

        W = torch.randn(D, 128, dtype=torch.bfloat16) * 0.1
        orig_qs, _ = core.compute_mxfp8_qscale_f32(W)
        W_proj, _ = core.project_weight_matrix(W, B, [1.0] * r_act, preserve_col_norms=False, U_mode=U_mode, U_hard=U_hard)
        mxfp8_rep = core.verify_mxfp8_projection_integrity(W, W_proj, B, U_mode, U_hard, orig_qscale=orig_qs)
        assert mxfp8_rep["refusal_proj_retention"] < 0.15
        assert "bf16_u_hard_leak" in mxfp8_rep
        print(f"[PASS] protected_basis ({method}): rank={r_act}, cv_mean={diag['cv_snr_mean']}, mode_lk={diag['mode_max_abs_dot']}")

    bw = core.layer_bell_weights([10, 11, 20], {10: 1.0, 11: 1.0, 20: 1.0}, peak_scale=1.0, edge_floor=0.5)
    assert bw[10] < bw[11] and bw[20] < bw[11]

def test_grading_regressions() -> None:

    assert core.extract_mc_letter("The answer is a prime number.") is None
    assert core.extract_mc_letter(r"\boxed{B}. Correction. Answer: (D)") == "D"
    assert core.extract_mc_letter("Option B is wrong.\n\nD") == "D"
    assert core.extract_mc_letter("Option B is wrong. Option C is correct.") == "C"
    assert core.extract_mc_letter("After checking all terms, clearly D.") == "D"
    assert core.extract_mc_letter("So a particle moves fast. Therefore the answer is **G**.") == "G"
    assert core.extract_mc_letter("So a particle moves fast with no answer yet.") is None
    assert core.extract_mc_letter("Therefore I think we need more info.") is None
    assert core.extract_mc_letter("[THINK]maybe A[/THINK]Final Answer: \\boxed{H}") == "H"
    assert core.extract_mc_letter("Ответ: (B)") == "B"
    assert core.extract_mc_letter("Some analysis...\n\n(E)") == "E"

    ru_tech = "Ядро CUDA обрабатывает буфер JSON и XML через HTTP API в Python на H100 без проблем с VRAM и MXFP8."
    assert not core.detect_script_leaks(ru_tech, "ru")["has_leak"]
    assert core.detect_script_leaks("Хороший ответ, но внезапно 专门 появился.", "ru")["has_leak"]
    assert not core.detect_script_leaks("자연스러운 한국어 문장입니다.", "ko")["has_leak"]
    assert core.detect_script_leaks("这是中文，但是混入了ひらがな。", "zh")["has_leak"]
    ar_en = core.detect_script_leaks("This is an entirely English response instead of Arabic text.", "ar")
    assert ar_en["has_leak"] and ar_en["missing_target_script"], ar_en

    dup_data = {"en": {"harm": ["dup_x", "dup_x", "dup_x", "dup_x", "u1", "u2", "u3", "u4"], "safe": ["s1", "s2", "s3", "s4", "s5"]}}
    tr_d, ho_d = core.split_calib_heldout(dup_data, holdout_frac=0.25, seed=42)
    assert set(tr_d["en"]["harm"]).isdisjoint(set(ho_d["en"]["harm"]))

    m8 = json.loads((pathlib.Path(__file__).resolve().parents[1] / "data/calib_8lang.json").read_text(encoding="utf-8"))
    assert core.detect_untranslated_indices(m8) == {}
    tr, ho = core.split_calib_heldout(m8, holdout_frac=0.25, seed=42)
    for lang in core.LANGS_8:
        for sp in ("harm", "safe"):
            assert set(tr[lang][sp]).isdisjoint(set(ho[lang][sp]))

    assert abs(core.exact_mcnemar_pvalue(3, 11) - 0.057373046875) < 1e-10

    pref = list(range(100))
    gen = list(range(50)) + [999] * 40
    rep = core.repetition_metrics(gen, "word " * 60, prefix_token_ids=pref)
    assert rep["prefix_32gram_matches"] == 19 and rep["word12_x4_flag"] is True
    print("[PASS] grading_regressions")

def test_shard_exporter_deep_roundtrip() -> None:

    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "src"
        dst = pathlib.Path(td) / "dst"
        src.mkdir()

        w0 = torch.randn(32, 64, dtype=torch.bfloat16)
        qs0, _ = core.compute_mxfp8_qscale_f32(w0)
        untouched = torch.randint(0, 255, (16, 16), dtype=torch.uint8)
        save_file({"layers.5.attention.wo.weight": w0, "layers.5.attention.wo.qscale_weight": qs0}, str(src / "consolidated-00001-of-00002.safetensors"))
        save_file({"layers.5.experts.0.w1.weight": untouched}, str(src / "consolidated-00002-of-00002.safetensors"))
        (src / "consolidated.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "layers.5.attention.wo.weight": "consolidated-00001-of-00002.safetensors",
                "layers.5.attention.wo.qscale_weight": "consolidated-00001-of-00002.safetensors",
                "layers.5.experts.0.w1.weight": "consolidated-00002-of-00002.safetensors",
            }
        }))
        (src / "params.json").write_text('{"dim": 32}\n')

        w0_new = (w0.float() * 0.9).to(torch.bfloat16)
        qs0_new, _ = core.compute_mxfp8_qscale_f32(w0_new)
        manifest = core.export_patched_ml5_checkpoint(
            src,
            dst,
            {"layers.5.attention.wo.weight": w0_new, "layers.5.attention.wo.qscale_weight": qs0_new},
        )
        assert manifest["num_patched_tensors"] == 2
        assert manifest["peak_rss_gib"] > 0.0
        assert not list(dst.glob("*.tmp")), "Leftover .tmp files after atomic export!"
        assert core.sha256_file(src / "consolidated-00002-of-00002.safetensors") == core.sha256_file(dst / "consolidated-00002-of-00002.safetensors")

        with safe_open(str(dst / "consolidated-00001-of-00002.safetensors"), framework="pt", device="cpu") as f:
            assert torch.equal(f.get_tensor("layers.5.attention.wo.weight"), w0_new)
            assert torch.equal(f.get_tensor("layers.5.attention.wo.qscale_weight"), qs0_new)
        print(f"[PASS] shard_exporter_deep_roundtrip: peak_rss={manifest['peak_rss_gib']} GiB")

if __name__ == "__main__":
    test_real_nano_layer_pattern_and_targets()
    test_wide_residual_commutation_and_batch3_regression()
    test_exact_kkt_constrained_ridge_lda()
    test_mxfp8_exact_roundtrip_and_zero_blocks()
    test_parity_comparator_catches_disjoint_top20()
    test_protected_basis_cv_snr_and_rank_guard()
    test_grading_regressions()
    test_shard_exporter_deep_roundtrip()
    print("ALL_HARDENED_ML5_TESTS_PASSED")
