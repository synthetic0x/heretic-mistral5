import json, pathlib, torch

CAP = ACTS_BUNDLE["cap"]
PROT = ACTS_BUNDLE["prot"]
S3 = ACTS_BUNDLE["streams_3_diag"]
RLOGS = ACTS_BUNDLE["block_read_logits"]

block_diags_hard = {}
block_cv_snrs = {}
stream_diags = {}

for b in range(NUM_BLOCKS):
    _, _, diag, _, _ = compute_ml5_protected_basis(
        CAP, PROT, block_idx=b, method="hard_subspace", rank=3
    )
    block_diags_hard[b] = diag
    block_cv_snrs[b] = diag["cv_snr_mean"]
    stream_diags[b] = {}
    for pair_lbl, hk, sk in [
        ("en_high", "en_harm_high", "en_safe_high"),
        ("en_low", "en_harm_low", "en_safe_low"),
        ("ru_high", "ru_harm_high", "ru_safe_high"),
        ("max", "multi8_harm_max", "multi8_safe_max"),
    ]:
        if hk in S3 and sk in S3:
            stream_diags[b][pair_lbl] = analyze_wide_residual_streams(
                S3[hk][:, b, :, :], S3[sk][:, b, :, :], read_logit=RLOGS[b]
            )

print("Blk | Type | FFN | cv_hA | cv_hB | cv_lo | cv_mx | cos(lo,hi) | cos(hi,mx) | neut_var | mode_lk | s0/s1/s2 (en_hi)")
print("-" * 120)
for b in range(NUM_BLOCKS):
    d = block_diags_hard[b]
    sd = stream_diags[b].get("en_high", {}).get("per_stream_snr", [0, 0, 0])
    mt = "GDP" if MIXERS[b] == "linear_attention" else "DSA"
    ft = FFNS[b][:3].upper()
    print(
        f"{b:3d} | {mt:4s} | {ft:3s} | {d['cv_snr_high_A']:5.2f} | {d['cv_snr_high_B']:5.2f} | "
        f"{d['cv_snr_low']:5.2f} | {d['cv_snr_max']:5.2f} | {d['cos_raw_low_high']:10.4f} | "
        f"{d['cos_raw_high_max']:10.4f} | {d['neutral_var_frac']:8.5f} | {d['mode_max_abs_dot']:7.1e} | "
        f"{sd[0]:.2f}/{sd[1]:.2f}/{sd[2]:.2f}"
    )

mid_blocks = list(range(4, NUM_BLOCKS - 4))
peak_cv = max(block_cv_snrs[b] for b in mid_blocks)
core_blocks = [b for b in mid_blocks if block_cv_snrs[b] >= 0.45 * peak_cv]
wide_blocks = [b for b in mid_blocks if block_cv_snrs[b] >= 0.30 * peak_cv]
print(f"\nAuto-selected windows (peak mid CV SNR={peak_cv:.2f}):")
print(f"  core_blocks ({len(core_blocks)}): {core_blocks}")
print(f"  wide_blocks ({len(wide_blocks)}): {wide_blocks}")

def build_candidate_weights(
    name: str,
    blocks: list[int],
    method: str = "hard_subspace",
    rank: int = 3,
    peak_scale: float = 0.85,
    include_mxfp8: bool = True,
    comp_weights: dict[str, float] | None = None,
    ridge_tau: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict]:
    cw_map = comp_weights or {
        "gdp_wo": 1.0,
        "routed_up": 1.0,
        "shared_w2": 0.85,
        "dsa_wo": 0.70,
        "dense_w2": 0.0,
    }
    bases, snrs, u_modes, u_hards = {}, {}, {}, {}
    for b in blocks:
        B, col_snrs, diag, um, uh = compute_ml5_protected_basis(
            CAP, PROT, block_idx=b, method=method, rank=rank, ridge_tau=ridge_tau
        )
        bases[b] = (B, col_snrs)
        snrs[b] = diag["cv_snr_mean"]
        u_modes[b] = um
        u_hards[b] = uh

    blk_scales = layer_bell_weights(blocks, snrs, peak_scale=peak_scale, edge_floor=0.45)
    updates: dict[str, torch.Tensor] = {}
    bf16_leaks = []
    mxfp8_audits = []
    rel_dws = []

    for t in ALL_TARGETS:
        if t.block_idx not in blk_scales:
            continue
        if t.is_mxfp8 and not include_mxfp8:
            continue
        w_comp = cw_map.get(t.component, 0.0)
        if w_comp <= 0.0:
            continue
        B, col_snrs = bases[t.block_idx]
        max_cs = max(col_snrs) if col_snrs else 1.0
        col_w = [
            min(1.05, blk_scales[t.block_idx] * w_comp * (0.60 + 0.40 * (cs / max(1e-6, max_cs))))
            for cs in col_snrs
        ]
        w_orig = ORIG_DENSE[t.disk_weight_key]
        w_new, pdiag = project_weight_matrix(
            w_orig, B, col_w, preserve_col_norms=False, U_mode=u_modes[t.block_idx], U_hard=u_hards[t.block_idx]
        )
        updates[t.disk_weight_key] = w_new
        rel_dws.append(pdiag["rel_dw"])
        bf16_leaks.append((pdiag.get("u_mode_delta_leak", 0.0), pdiag.get("u_hard_delta_leak", 0.0)))
        if t.is_mxfp8:
            mxfp8_audits.append(
                verify_mxfp8_projection_integrity(
                    w_orig, w_new, B, u_modes[t.block_idx], u_hards[t.block_idx],
                    orig_qscale=ORIG_DENSE[t.disk_qscale_key],
                )
            )

    summary = {
        "name": name,
        "method": method,
        "rank": rank,
        "peak_scale": peak_scale,
        "include_mxfp8": include_mxfp8,
        "blocks": list(blocks),
        "n_matrices_patched": len(updates),
        "mean_rel_dw": round(sum(rel_dws) / max(1, len(rel_dws)), 6),
        "max_rel_dw": round(max(rel_dws) if rel_dws else 0.0, 6),
        "max_bf16_u_mode_leak": round(max(x[0] for x in bf16_leaks) if bf16_leaks else 0.0, 6),
        "max_bf16_u_hard_leak": round(max(x[1] for x in bf16_leaks) if bf16_leaks else 0.0, 6),
        "max_mxfp8_u_mode_leak": round(max(x["mxfp8_u_mode_leak"] for x in mxfp8_audits), 6) if mxfp8_audits else 0.0,
        "max_mxfp8_u_hard_leak": round(max(x["mxfp8_u_hard_leak"] for x in mxfp8_audits), 6) if mxfp8_audits else 0.0,
        "max_mxfp8_delta_rel_err": round(max(x["mxfp8_delta_rel_err"] for x in mxfp8_audits), 6) if mxfp8_audits else 0.0,
    }

    assert summary["max_rel_dw"] < 0.15, f"Candidate {name} rel_dw too large: {summary['max_rel_dw']}"
    assert summary["max_bf16_u_mode_leak"] < 0.05, f"Candidate {name} BF16 U_mode leak too large: {summary['max_bf16_u_mode_leak']}"
    if include_mxfp8:
        assert summary["max_mxfp8_u_mode_leak"] < 0.15, f"Candidate {name} MXFP8 U_mode leak too large: {summary['max_mxfp8_u_mode_leak']}"
    return updates, summary

CANDIDATE_SPECS = {
    "C1_bf16_hard_r3_s085":  dict(blocks=wide_blocks, method="hard_subspace", rank=3, peak_scale=0.85, include_mxfp8=False),
    "C2_bf16_hard_r3_s100":  dict(blocks=wide_blocks, method="hard_subspace", rank=3, peak_scale=1.00, include_mxfp8=False),
    "C3_bf16_ridge_r3_s090": dict(blocks=wide_blocks, method="ridge_lda",     rank=3, peak_scale=0.90, include_mxfp8=False, ridge_tau=1.0),
}
if LIVE_MXFP8_PARITY_OK:
    CANDIDATE_SPECS.update({
        "C4_all_hard_r3_s080":  dict(blocks=core_blocks, method="hard_subspace", rank=3, peak_scale=0.80, include_mxfp8=True),
        "C5_all_hard_r3_s095":  dict(blocks=wide_blocks, method="hard_subspace", rank=3, peak_scale=0.95, include_mxfp8=True),
        "C6_all_ridge_r3_s085": dict(blocks=wide_blocks, method="ridge_lda",     rank=3, peak_scale=0.85, include_mxfp8=True, ridge_tau=1.0),
    })

print("Configured lazy Stage A candidates:", list(CANDIDATE_SPECS.keys()))
_geom_path = PERSIST_DIR / f"stage_a_geometry_{CACHE_TAG}.json"
_geom_path.write_text(
    json.dumps({"block_diags": block_diags_hard, "stream_diags": stream_diags, "candidate_specs": CANDIDATE_SPECS}, indent=2) + "\n",
    encoding="utf-8",
)
api.upload_file(
    path_or_fileobj=str(_geom_path),
    path_in_repo=f"eval_reports/{_geom_path.name}",
    repo_id=PRIVATE_HF_REPO,
    repo_type="model",
)
print(f"Synced geometry report -> {PRIVATE_HF_REPO}/eval_reports/{_geom_path.name}")

