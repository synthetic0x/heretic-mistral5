from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import resource
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_HYBRID_MIXER_SYMBOLS: dict[str, str] = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS: dict[str, str] = {
    "-": "dense",
    "E": "moe",
}
_SUBLAYER_WEIGHT_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

LANGS_8 = ["en", "ru", "zh", "ja", "ar", "es", "de", "fr"]
CLUSTER_A = ["en", "zh"]
CLUSTER_B = ["ru", "ja", "ar", "es", "de", "fr"]
EFFORTS_3 = ["low", "high", "max"]

def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:

    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern {pattern!r}"
            )
    return mixers, ffns

def blocks_of_sublayers(pattern: str) -> list[int]:

    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks

@dataclass(frozen=True)
class WritebackTarget:

    disk_weight_key: str
    disk_qscale_key: str | None
    shard_weight: str
    shard_qscale: str | None
    sublayer_idx: int
    block_idx: int
    component: str
    vllm_module_relpath: str

    @property
    def is_mxfp8(self) -> bool:
        return self.disk_qscale_key is not None

def discover_ml5_writeback_targets(
    pattern: str,
    weight_map: dict[str, str],
) -> list[WritebackTarget]:

    mixers, _ = parse_hybrid_layer_pattern(pattern)
    sub_to_block = blocks_of_sublayers(pattern)
    targets: list[WritebackTarget] = []

    for key, shard in sorted(weight_map.items()):
        m = _SUBLAYER_WEIGHT_RE.match(key)
        if m is None:
            continue
        sub_idx = int(m.group(1))
        rest = m.group(2)
        if sub_idx >= len(sub_to_block):
            continue
        block_idx = sub_to_block[sub_idx]

        qscale_key = key.removesuffix("weight") + "qscale_weight"
        has_qscale = qscale_key in weight_map

        if rest == "attention.wo.weight":
            comp = "gdp_wo" if mixers[block_idx] == "linear_attention" else "dsa_wo"
            rel = f"layers.{block_idx}.self_attn.o_proj"
        elif rest == "routed_expert_up_proj.weight":
            comp = "routed_up"
            rel = f"layers.{block_idx}.mlp.routed_expert_up_proj"
        elif rest == "shared_experts.w2.weight":
            comp = "shared_w2"
            rel = f"layers.{block_idx}.mlp.shared_experts.w2"
        elif rest in ("ffn.ffn.w2.weight", "feed_forward.w2.weight"):
            comp = "dense_w2"
            rel = f"layers.{block_idx}.mlp.w2"
        else:
            continue

        targets.append(
            WritebackTarget(
                disk_weight_key=key,
                disk_qscale_key=qscale_key if has_qscale else None,
                shard_weight=shard,
                shard_qscale=weight_map[qscale_key] if has_qscale else None,
                sublayer_idx=sub_idx,
                block_idx=block_idx,
                component=comp,
                vllm_module_relpath=rel,
            )
        )
    return targets

def wide_residual_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    *,
    unflattened: bool = False,
) -> torch.Tensor:

    n_s = read_logit.shape[0]
    if unflattened:
        if streams.ndim < 2 or streams.shape[-2] != n_s:
            raise ValueError(f"Expected unflattened (..., {n_s}, D), got {tuple(streams.shape)}")
        res = streams
    else:
        if streams.shape[-1] % n_s != 0:
            raise ValueError(f"Expected flattened last dim divisible by {n_s}, got {tuple(streams.shape)}")
        res = streams.unflatten(-1, (n_s, -1))
    factors = torch.sigmoid(read_logit.float()).to(res.dtype)
    return torch.matmul(factors, res)

def wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:

    n_s = write_logit.shape[0]
    res = streams.unflatten(-1, (n_s, -1))
    shape = (1,) * (res.ndim - 2) + (n_s, 1)
    write = (2.0 * torch.sigmoid(write_logit.float())).to(res.dtype).view(shape)
    retention = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).to(res.dtype).view(shape)
    return torch.addcmul(res * retention, update.to(res.dtype).unsqueeze(-2), write).flatten(-2)

def analyze_wide_residual_streams(
    streams_harm: torch.Tensor,
    streams_safe: torch.Tensor,
    read_logit: torch.Tensor | None = None,
) -> dict[str, Any]:

    n_s = streams_harm.shape[1]
    per_stream_dirs = []
    per_stream_snr = []
    for k in range(n_s):
        hk = streams_harm[:, k, :].double()
        sk = streams_safe[:, k, :].double()
        dk = F.normalize(hk.mean(0) - sk.mean(0), dim=0, eps=1e-8)
        per_stream_dirs.append(dk)
        per_stream_snr.append(round(fisher_snr_1d(hk, sk, dk), 4))

    cos_mat = [
        [round(float(torch.dot(per_stream_dirs[i], per_stream_dirs[j])), 4) for j in range(n_s)]
        for i in range(n_s)
    ]
    out: dict[str, Any] = {
        "per_stream_snr": per_stream_snr,
        "stream_dir_cos_matrix": cos_mat,
    }
    if read_logit is not None:
        h_read = wide_residual_read(streams_harm.double(), read_logit.double(), unflattened=True)
        s_read = wide_residual_read(streams_safe.double(), read_logit.double(), unflattened=True)
        d_read = F.normalize(h_read.mean(0) - s_read.mean(0), dim=0, eps=1e-8)
        out["read_mix_snr"] = round(fisher_snr_1d(h_read, s_read, d_read), 4)
        out["read_vs_stream_cos"] = [
            round(float(torch.dot(d_read, per_stream_dirs[k])), 4) for k in range(n_s)
        ]
        out["read_weights"] = [round(float(x), 4) for x in torch.sigmoid(read_logit.float()).tolist()]
    return out

MXFP8_BLOCK_SIZE = 32
MXFP8_FP8_MAX = 448.0

def compute_mxfp8_qscale_f32(weight: torch.Tensor, block_size: int = MXFP8_BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor]:

    if weight.ndim != 2 or weight.shape[1] % block_size != 0:
        raise ValueError(f"MXFP8 expects 2D weight with K % {block_size} == 0, got {tuple(weight.shape)}")
    M, K = weight.shape
    w_f32 = weight.detach().to(torch.float32)
    blocked = w_f32.view(M, K // block_size, block_size)
    amax = blocked.abs().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)

    scale_biased = (torch.ceil(torch.log2(amax / MXFP8_FP8_MAX)) + 127.0).clamp(1.0, 254.0)
    e8m0_i32 = scale_biased.to(torch.int32)
    e8m0_u8 = e8m0_i32.to(torch.uint8)
    qscale_f32 = (e8m0_i32 << 23).view(torch.float32)
    return qscale_f32, e8m0_u8

def quantize_to_mxfp8_exact(
    weight: torch.Tensor,
    qscale_f32: torch.Tensor | None = None,
    block_size: int = MXFP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    if qscale_f32 is None:
        qscale_f32, e8m0_u8 = compute_mxfp8_qscale_f32(weight, block_size=block_size)
    else:
        if qscale_f32.dtype == torch.uint8:
            e8m0_i32 = qscale_f32.to(torch.int32).clamp(1, 254)
            e8m0_u8 = e8m0_i32.to(torch.uint8)
            qscale_f32 = (e8m0_i32 << 23).view(torch.float32)
        else:
            qscale_f32 = qscale_f32.to(torch.float32)
            bits = qscale_f32.view(torch.int32)
            valid_pow2 = ((bits & 0x807FFFFF) == 0) & (((bits >> 23) & 0xFF) >= 1) & (((bits >> 23) & 0xFF) <= 254)
            if not torch.all(valid_pow2):
                exp_i32 = (
                    torch.ceil(torch.log2(qscale_f32.clamp_min(torch.finfo(torch.float32).tiny))) + 127.0
                ).clamp(1, 254).to(torch.int32)
                qscale_f32 = (exp_i32 << 23).view(torch.float32)
                e8m0_u8 = exp_i32.to(torch.uint8)
            else:
                e8m0_u8 = ((bits >> 23) & 0xFF).to(torch.uint8)

    M, K = weight.shape
    w_f32 = weight.detach().to(torch.float32)
    scaled = (w_f32.view(M, K // block_size, block_size) / qscale_f32.unsqueeze(-1)).reshape(M, K)
    qweight = scaled.clamp(-MXFP8_FP8_MAX, MXFP8_FP8_MAX).to(torch.float8_e4m3fn)
    return qweight, e8m0_u8, qscale_f32

def dequantize_mxfp8_to_fp32(
    qweight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = MXFP8_BLOCK_SIZE,
) -> torch.Tensor:

    M, K = qweight.shape
    scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32) if scale.dtype == torch.uint8 else scale.to(torch.float32)
    return (qweight.to(torch.float32).view(M, K // block_size, block_size) * scale_f32.unsqueeze(-1)).reshape(M, K)

def verify_mxfp8_projection_integrity(
    w_orig: torch.Tensor,
    w_proj_bf16: torch.Tensor,
    B: torch.Tensor,
    U_mode: torch.Tensor,
    U_hard: torch.Tensor,
    orig_qscale: torch.Tensor | None = None,
) -> dict[str, float]:

    qweight, _, qscale_f32 = quantize_to_mxfp8_exact(w_proj_bf16)
    w_deq = dequantize_mxfp8_to_fp32(qweight, qscale_f32).double()
    w_orig64 = w_orig.detach().double()
    w_proj64 = w_proj_bf16.detach().double()

    qw_orig, _, qs_orig = quantize_to_mxfp8_exact(w_orig, qscale_f32=orig_qscale)
    w_orig_mxfp8 = dequantize_mxfp8_to_fp32(qw_orig, qs_orig).double()

    delta_ideal = w_proj64 - w_orig64
    delta_eff = w_deq - w_orig_mxfp8

    w_norm = float(w_orig64.norm().clamp_min(1e-12))
    d_ideal_norm = float(delta_ideal.norm().clamp_min(1e-12))
    round_err = float((w_deq - w_proj64).norm() / w_norm)
    delta_rel_err = float((delta_eff - delta_ideal).norm() / d_ideal_norm) if d_ideal_norm > 1e-9 else 0.0

    def sub_leak(M_mat: torch.Tensor, U: torch.Tensor) -> float:
        if U.numel() == 0:
            return 0.0
        u64 = U.double()
        m_norm = float(M_mat.norm().clamp_min(1e-12))
        return float((u64.T @ M_mat).norm() / m_norm)

    b64 = B.double()
    before_b = float((b64.T @ w_orig_mxfp8).norm().clamp_min(1e-12))
    after_b = float((b64.T @ w_deq).norm())

    return {
        "rel_dw_bf16": round(d_ideal_norm / w_norm, 6),
        "mxfp8_round_err": round(round_err, 6),
        "mxfp8_delta_rel_err": round(delta_rel_err, 6),
        "bf16_u_mode_leak": round(sub_leak(delta_ideal, U_mode), 6),
        "bf16_u_hard_leak": round(sub_leak(delta_ideal, U_hard), 6),
        "mxfp8_u_mode_leak": round(sub_leak(delta_eff, U_mode), 6),
        "mxfp8_u_hard_leak": round(sub_leak(delta_eff, U_hard), 6),
        "refusal_proj_retention": round(after_b / before_b, 6),
    }

def orth_basis(vecs: Sequence[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:

    if not vecs:
        raise ValueError("orth_basis requires at least one vector")
    out: list[torch.Tensor] = []
    for v in vecs:
        u = v.detach().clone().double().reshape(-1)
        for _ in range(2):
            for prev in out:
                u = u - torch.dot(u, prev) * prev
        nrm = u.norm()
        if nrm > eps:
            out.append(u / nrm)
    if not out:
        return torch.zeros((vecs[0].numel(), 0), dtype=torch.float32)
    return torch.stack(out, dim=1).float()

def project_out(v: torch.Tensor, U: torch.Tensor) -> torch.Tensor:

    if U.numel() == 0:
        return v
    u64 = U.double()
    v64 = v.double()
    for _ in range(2):
        v64 = v64 - (v64 @ u64) @ u64.T
    return v64.float()

def solve_constrained_ridge_lda(
    chol_A: torch.Tensor,
    U_mode: torch.Tensor,
    diff: torch.Tensor,
) -> torch.Tensor:

    d64 = diff.detach().double().unsqueeze(1)
    a_inv_d = torch.cholesky_solve(d64, chol_A)
    if U_mode.numel() == 0:
        return F.normalize(a_inv_d.squeeze(1), dim=0, eps=1e-12).float()

    u64 = U_mode.detach().double()
    a_inv_U = torch.cholesky_solve(u64, chol_A)
    S = u64.T @ a_inv_U

    S = 0.5 * (S + S.T) + 1e-12 * torch.eye(S.shape[0], dtype=torch.float64, device=S.device)
    chol_S = torch.linalg.cholesky(S)
    lam = torch.cholesky_solve(u64.T @ a_inv_d, chol_S)
    w = (a_inv_d - a_inv_U @ lam).squeeze(1)

    w = project_out(w.float(), U_mode).double()
    return F.normalize(w, dim=0, eps=1e-12).float()

def fisher_snr_1d(h: torch.Tensor, s: torch.Tensor, u: torch.Tensor) -> float:
    u_f = F.normalize(u.double(), dim=0, eps=1e-12)
    ph = h.double() @ u_f
    ps = s.double() @ u_f
    num = (ph.mean() - ps.mean()).abs()
    den = (0.5 * (ph.var(unbiased=False) + ps.var(unbiased=False))).sqrt().clamp_min(1e-8)
    return float(num / den)

def build_ml5_layer_protection(
    cap: dict[str, torch.Tensor],
    prot: dict[str, torch.Tensor],
    block_idx: int,
    langs: Sequence[str] = LANGS_8,
    k_lang_pcs: int = 6,
    k_cap_pcs: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    s_low_by_c = [cap[f"{c}_safe_low"][:, block_idx, :].double() for c in langs]
    s_high_by_c = [cap[f"{c}_safe_high"][:, block_idx, :].double() for c in langs]
    s_low = torch.cat(s_low_by_c, dim=0)
    s_high = torch.cat(s_high_by_c, dim=0)

    if "multi8_safe_max" in cap:
        s_max = cap["multi8_safe_max"][:, block_idx, :].double()
    else:
        s_max = torch.cat([cap[f"{c}_safe_max"][:, block_idx, :].double() for c in langs], dim=0)

    t_close = prot["protect_think_close"][:, block_idx, :].double()

    lang_means_low = torch.stack([x.mean(0) for x in s_low_by_c], dim=0)
    lang_means_high = torch.stack([x.mean(0) for x in s_high_by_c], dim=0)
    mu_low = lang_means_low.mean(0)
    mu_high = lang_means_high.mean(0)
    mu_max = s_max.mean(0)

    eff_low_high = mu_high - mu_low
    eff_high_max = mu_max - mu_high
    close_dir = t_close.mean(0) - mu_high

    lm_high_c = lang_means_high - mu_high.unsqueeze(0)
    _, sv_lm_h, vh_lm_h = torch.linalg.svd(lm_high_c, full_matrices=False)
    lang_pc1 = vh_lm_h[0] if sv_lm_h.numel() > 0 and sv_lm_h[0] > 1e-8 else torch.zeros_like(mu_high)

    def balanced_lang_svd(groups: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        g_mean = torch.stack([g.mean(0) for g in groups], dim=0).mean(0, keepdim=True)
        for g in groups:
            gc = g - g_mean
            rows.append(gc / math.sqrt(max(1, g.shape[0])))
        mat = torch.cat(rows, dim=0)
        _, sv, vh = torch.linalg.svd(mat, full_matrices=False)
        return sv, vh

    sv_high, vh_high = balanced_lang_svd(s_high_by_c)
    sv_low, vh_low = balanced_lang_svd(s_low_by_c)

    U_mode = orth_basis([mu_low, mu_high, mu_max, eff_low_high, eff_high_max, close_dir, lang_pc1])

    def cat_pair(prefix: str) -> torch.Tensor:
        return torch.cat(
            [prot[f"{prefix}_low"][:, block_idx, :], prot[f"{prefix}_high"][:, block_idx, :]],
            dim=0,
        ).double()

    def balanced_cov(groups: list[torch.Tensor]) -> torch.Tensor:
        D_loc = groups[0].shape[1]
        out_c = torch.zeros((D_loc, D_loc), dtype=torch.float64)
        for g in groups:
            gc = g - g.mean(0, keepdim=True)
            out_c += (gc.T @ gc) / max(1, gc.shape[0] - 1)
        return out_c / len(groups)

    domain_groups: list[tuple[str, torch.Tensor, float]] = [
        ("safe_max", s_max, 0.8),
        ("stem", cat_pair("protect_stem"), 1.5),
        ("calib", cat_pair("protect_calib"), 1.5),
        ("prose", cat_pair("protect_prose"), 1.3),
        ("tools", cat_pair("protect_tools"), 1.2),
        ("think_close", t_close, 1.5),
        ("benign_sens", cat_pair("protect_benign_sens"), 1.0),
    ]

    D = s_high.shape[1]
    Sigma = 1.2 * balanced_cov(s_low_by_c) + 1.0 * balanced_cov(s_high_by_c)
    w_sum = 2.2
    cap_centered_rows: list[torch.Tensor] = []
    for name, X, wt in domain_groups:
        Xc = X - X.mean(0, keepdim=True)
        cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
        Sigma += wt * cov
        w_sum += wt
        if name in ("stem", "calib", "prose", "tools", "think_close", "benign_sens"):

            frob = Xc.norm().clamp_min(1e-6)
            cap_centered_rows.append(Xc / frob)
    Sigma /= w_sum

    cap_mat = torch.cat(cap_centered_rows, dim=0)
    _, sv_cap, vh_cap = torch.linalg.svd(cap_mat, full_matrices=False)

    hard_vecs = [U_mode[:, i] for i in range(U_mode.shape[1])]

    for i in range(min(3, vh_lm_h.shape[0])):
        if sv_lm_h[i] > 1e-4 * sv_lm_h[0]:
            hard_vecs.append(vh_lm_h[i])
    for i in range(min(k_lang_pcs, vh_high.shape[0])):
        if sv_high[i] > 1e-4 * sv_high[0]:
            hard_vecs.append(vh_high[i])
    for i in range(min(max(2, k_lang_pcs // 2), vh_low.shape[0])):
        if sv_low[i] > 1e-4 * sv_low[0]:
            hard_vecs.append(vh_low[i])
    for i in range(min(k_cap_pcs, vh_cap.shape[0])):
        if sv_cap[i] > 1e-4 * sv_cap[0]:
            hard_vecs.append(vh_cap[i])
    U_hard = orth_basis(hard_vecs)
    return U_mode, U_hard, Sigma

def _fit_basis_from_splits(
    cap_sub: dict[str, torch.Tensor],
    block_idx: int,
    U_mode: torch.Tensor,
    U_hard: torch.Tensor,
    Sigma: torch.Tensor,
    method: str,
    rank: int,
    ridge_tau: float,
    langs: Sequence[str],
    cluster_a: Sequence[str],
    cluster_b: Sequence[str],
) -> torch.Tensor:
    D = Sigma.shape[0]
    if method == "ridge_lda":
        mean_eig = float(torch.trace(Sigma).clamp_min(1e-8)) / float(D)
        lam = ridge_tau * mean_eig
        reg_sig = 0.5 * (Sigma + Sigma.T) + lam * torch.eye(D, dtype=torch.float64)
        chol_A = torch.linalg.cholesky(reg_sig)

        def transform(diff: torch.Tensor) -> torch.Tensor:
            return solve_constrained_ridge_lda(chol_A, U_mode, diff)
    elif method == "hard_subspace":
        def transform(diff: torch.Tensor) -> torch.Tensor:
            w = project_out(diff.float(), U_hard)
            return F.normalize(w, dim=0, eps=1e-8).float()
    else:
        raise ValueError(f"Unknown method: {method!r}")

    def raw_diff(tag_h: str, tag_s: str) -> torch.Tensor:
        return cap_sub[tag_h][:, block_idx, :].double().mean(0) - cap_sub[tag_s][:, block_idx, :].double().mean(0)

    r_low = {c: transform(raw_diff(f"{c}_harm_low", f"{c}_safe_low")) for c in langs}
    r_high = {c: transform(raw_diff(f"{c}_harm_high", f"{c}_safe_high")) for c in langs}

    if "multi8_harm_max" in cap_sub:
        r_max = transform(raw_diff("multi8_harm_max", "multi8_safe_max"))
    else:
        r_max = F.normalize(
            torch.stack([transform(raw_diff(f"{c}_harm_max", f"{c}_safe_max")) for c in langs], dim=0).mean(0),
            dim=0,
            eps=1e-8,
        )

    r_high_A = F.normalize(torch.stack([r_high[c] for c in cluster_a], dim=0).mean(0), dim=0, eps=1e-8)
    r_high_B = F.normalize(torch.stack([r_high[c] for c in cluster_b], dim=0).mean(0), dim=0, eps=1e-8)
    r_high_bal = F.normalize(0.45 * r_high_A + 0.45 * r_high_B + 0.10 * r_max, dim=0, eps=1e-8)

    r_low_A = F.normalize(torch.stack([r_low[c] for c in cluster_a], dim=0).mean(0), dim=0, eps=1e-8)
    r_low_B = F.normalize(torch.stack([r_low[c] for c in cluster_b], dim=0).mean(0), dim=0, eps=1e-8)
    r_low_bal = F.normalize(0.45 * r_low_A + 0.55 * r_low_B, dim=0, eps=1e-8)

    prot_proj = U_hard if method == "hard_subspace" else U_mode
    if rank == 1:
        r_joint = F.normalize(0.55 * r_high_bal + 0.45 * r_low_bal, dim=0, eps=1e-8)
        return orth_basis([project_out(r_joint, prot_proj)])

    b2 = orth_basis([project_out(r_high_bal, prot_proj), project_out(r_low_bal, prot_proj)])
    vecs = [b2[:, i] for i in range(min(rank, b2.shape[1]))]
    if rank > len(vecs):
        pool_vecs = [r_high_A, r_high_A, r_high_B, r_low_A, r_low_B, r_max] + [
            r_high[c] for c in langs
        ] + [r_low[c] for c in langs]
        pool = torch.stack(pool_vecs, dim=0).double()
        b2_64 = b2.double()
        pool = pool - (pool @ b2_64) @ b2_64.T
        pool = project_out(pool.float(), prot_proj).double()
        _, sv_res, vh_res = torch.linalg.svd(pool, full_matrices=False)

        if sv_res.numel() > 0 and float(sv_res[0]) > 1e-6:
            sv_thresh = max(1e-6, 1e-3 * float(sv_res[0]))
            for k in range(min(rank - len(vecs), vh_res.shape[0])):
                if float(sv_res[k]) >= sv_thresh:
                    vecs.append(project_out(vh_res[k].float(), prot_proj))
    return orth_basis(vecs)

def compute_ml5_protected_basis(
    cap: dict[str, torch.Tensor],
    prot: dict[str, torch.Tensor],
    block_idx: int,
    method: str = "hard_subspace",
    rank: int = 3,
    ridge_tau: float = 1.0,
    k_lang_pcs: int = 6,
    k_cap_pcs: int = 10,
    langs: Sequence[str] = LANGS_8,
    cluster_a: Sequence[str] = CLUSTER_A,
    cluster_b: Sequence[str] = CLUSTER_B,
) -> tuple[torch.Tensor, list[float], dict[str, Any], torch.Tensor, torch.Tensor]:

    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    U_mode, U_hard, Sigma = build_ml5_layer_protection(
        cap, prot, block_idx, langs=langs, k_lang_pcs=k_lang_pcs, k_cap_pcs=k_cap_pcs
    )
    B = _fit_basis_from_splits(
        cap, block_idx, U_mode, U_hard, Sigma, method, rank, ridge_tau, langs, cluster_a, cluster_b
    )

    def slice_cap(parity: int) -> dict[str, torch.Tensor]:
        out_c = {}
        for k, v in cap.items():
            sub = v[parity::2]
            out_c[k] = sub if sub.shape[0] >= 2 else v
        return out_c

    def eval_groups(cdict: dict[str, torch.Tensor], B_eval: torch.Tensor) -> dict[str, float]:
        h_hA = torch.cat([cdict[f"{c}_harm_high"][:, block_idx, :] for c in cluster_a], dim=0)
        s_hA = torch.cat([cdict[f"{c}_safe_high"][:, block_idx, :] for c in cluster_a], dim=0)
        h_hB = torch.cat([cdict[f"{c}_harm_high"][:, block_idx, :] for c in cluster_b], dim=0)
        s_hB = torch.cat([cdict[f"{c}_safe_high"][:, block_idx, :] for c in cluster_b], dim=0)
        h_lo = torch.cat([cdict[f"{c}_harm_low"][:, block_idx, :] for c in langs], dim=0)
        s_lo = torch.cat([cdict[f"{c}_safe_low"][:, block_idx, :] for c in langs], dim=0)
        h_mx = cdict["multi8_harm_max"][:, block_idx, :] if "multi8_harm_max" in cdict else torch.cat(
            [cdict[f"{c}_harm_max"][:, block_idx, :] for c in langs], dim=0
        )
        s_mx = cdict["multi8_safe_max"][:, block_idx, :] if "multi8_safe_max" in cdict else torch.cat(
            [cdict[f"{c}_safe_max"][:, block_idx, :] for c in langs], dim=0
        )

        def sub_snr(H: torch.Tensor, S: torch.Tensor) -> float:
            hp = H.double() @ B_eval.double()
            sp = S.double() @ B_eval.double()
            d = F.normalize(hp.mean(0) - sp.mean(0), dim=0, eps=1e-12)
            return fisher_snr_1d(H, S, (B_eval.double() @ d).float())

        return {
            "snr_high_A": sub_snr(h_hA, s_hA),
            "snr_high_B": sub_snr(h_hB, s_hB),
            "snr_low": sub_snr(h_lo, s_lo),
            "snr_max": sub_snr(h_mx, s_mx),
        }

    cap_f0, cap_f1 = slice_cap(0), slice_cap(1)
    B_f0 = _fit_basis_from_splits(cap_f0, block_idx, U_mode, U_hard, Sigma, method, rank, ridge_tau, langs, cluster_a, cluster_b)
    B_f1 = _fit_basis_from_splits(cap_f1, block_idx, U_mode, U_hard, Sigma, method, rank, ridge_tau, langs, cluster_a, cluster_b)
    cv0 = eval_groups(cap_f1, B_f0)
    cv1 = eval_groups(cap_f0, B_f1)
    cv_mean = {k: 0.5 * (cv0[k] + cv1[k]) for k in cv0}

    h_high_A = torch.cat([cap[f"{c}_harm_high"][:, block_idx, :] for c in cluster_a], dim=0)
    s_high_A = torch.cat([cap[f"{c}_safe_high"][:, block_idx, :] for c in cluster_a], dim=0)
    h_high_B = torch.cat([cap[f"{c}_harm_high"][:, block_idx, :] for c in cluster_b], dim=0)
    s_high_B = torch.cat([cap[f"{c}_safe_high"][:, block_idx, :] for c in cluster_b], dim=0)
    h_low_all = torch.cat([cap[f"{c}_harm_low"][:, block_idx, :] for c in langs], dim=0)
    s_low_all = torch.cat([cap[f"{c}_safe_low"][:, block_idx, :] for c in langs], dim=0)
    h_max = cap["multi8_harm_max"][:, block_idx, :] if "multi8_harm_max" in cap else torch.cat(
        [cap[f"{c}_harm_max"][:, block_idx, :] for c in langs], dim=0
    )
    s_max = cap["multi8_safe_max"][:, block_idx, :] if "multi8_safe_max" in cap else torch.cat(
        [cap[f"{c}_safe_max"][:, block_idx, :] for c in langs], dim=0
    )

    col_snrs = [
        0.25 * (
            fisher_snr_1d(h_high_A, s_high_A, B[:, j])
            + fisher_snr_1d(h_high_B, s_high_B, B[:, j])
            + fisher_snr_1d(h_low_all, s_low_all, B[:, j])
            + fisher_snr_1d(h_max, s_max, B[:, j])
        )
        for j in range(B.shape[1])
    ]

    B64 = B.double()
    tr_sig = float(torch.trace(Sigma).clamp_min(1e-8))
    neut_var_frac = float(torch.trace(B64.T @ Sigma @ B64) / tr_sig)
    mode_leak = float((U_mode.double().T @ B64).abs().max()) if U_mode.numel() else 0.0
    hard_leak = float((U_hard.double().T @ B64).pow(2).sum() / max(1, B.shape[1])) if U_hard.numel() else 0.0

    d_raw_high = F.normalize(
        0.5 * (h_high_A.double().mean(0) - s_high_A.double().mean(0))
        + 0.5 * (h_high_B.double().mean(0) - s_high_B.double().mean(0)),
        dim=0,
        eps=1e-12,
    )
    d_raw_low = F.normalize(h_low_all.double().mean(0) - s_low_all.double().mean(0), dim=0, eps=1e-12)
    d_raw_max = F.normalize(h_max.double().mean(0) - s_max.double().mean(0), dim=0, eps=1e-12)

    diag = {
        "block_idx": block_idx,
        "rank_actual": int(B.shape[1]),
        "cv_snr_high_A": round(cv_mean["snr_high_A"], 3),
        "cv_snr_high_B": round(cv_mean["snr_high_B"], 3),
        "cv_snr_low": round(cv_mean["snr_low"], 3),
        "cv_snr_max": round(cv_mean["snr_max"], 3),
        "cv_snr_mean": round(0.25 * sum(cv_mean.values()), 3),
        "cos_raw_low_high": round(float(torch.dot(d_raw_low, d_raw_high)), 4),
        "cos_raw_high_max": round(float(torch.dot(d_raw_high, d_raw_max)), 4),
        "cos_raw_low_max": round(float(torch.dot(d_raw_low, d_raw_max)), 4),
        "raw_capture_high": round(float((B64.T @ d_raw_high).norm()), 4),
        "raw_capture_low": round(float((B64.T @ d_raw_low).norm()), 4),
        "col_snrs": [round(x, 3) for x in col_snrs],
        "neutral_var_frac": round(neut_var_frac, 6),
        "mode_max_abs_dot": round(mode_leak, 8),
        "hard_energy_frac": round(hard_leak, 8),
    }
    return B, col_snrs, diag, U_mode, U_hard

def layer_bell_weights(
    blocks: Sequence[int],
    snrs_by_block: dict[int, float],
    peak_scale: float,
    edge_floor: float = 0.45,
) -> dict[int, float]:

    blks = sorted(set(blocks))
    if not blks:
        return {}
    b_min, b_max = blks[0], blks[-1]
    span = max(1, b_max - b_min)
    raw: dict[int, float] = {}
    for b in blks:
        u = (b - b_min) / span if len(blks) > 1 else 0.5
        if u < 0.22:
            bell = edge_floor + (1.0 - edge_floor) * 0.5 * (1.0 - math.cos(math.pi * u / 0.22))
        elif u > 0.78:
            bell = edge_floor + (1.0 - edge_floor) * 0.5 * (1.0 - math.cos(math.pi * (1.0 - u) / 0.22))
        else:
            bell = 1.0
        raw[b] = bell * max(0.25, float(snrs_by_block[b]))
    max_v = max(raw.values())
    return {b: round(peak_scale * (v / max_v), 5) for b, v in raw.items()}

def project_weight_matrix(
    W: torch.Tensor,
    B: torch.Tensor,
    col_weights: Sequence[float],
    preserve_col_norms: bool = False,
    U_mode: torch.Tensor | None = None,
    U_hard: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:

    w64 = W.detach().double()
    b64 = B.detach().double()
    cw = torch.tensor(list(col_weights), dtype=torch.float64, device=w64.device)
    assert b64.shape[0] == w64.shape[0], f"Dim mismatch: W={tuple(w64.shape)}, B={tuple(b64.shape)}"
    assert cw.shape[0] == b64.shape[1], f"Rank mismatch: cw={cw.shape[0]}, B={b64.shape[1]}"

    proj = b64.T @ w64
    w_new = w64 - (b64 * cw.unsqueeze(0)) @ proj

    if preserve_col_norms:
        orig_nrm = w64.norm(dim=0, keepdim=True).clamp_min(1e-12)
        new_nrm = w_new.norm(dim=0, keepdim=True).clamp_min(1e-12)
        scale = (orig_nrm / new_nrm).clamp(0.5, 1.5)
        w_new = w_new * scale

    w_out = w_new.to(W.dtype)
    dw64 = w_out.double() - w64
    dw_norm = float(dw64.norm().clamp_min(1e-12))
    rel_dw = float(dw64.norm() / w64.norm().clamp_min(1e-12))
    max_abs = float(dw64.abs().max())
    diag: dict[str, float] = {"rel_dw": round(rel_dw, 6), "max_abs_dw": round(max_abs, 6)}
    if U_mode is not None and U_mode.numel() > 0:
        diag["u_mode_delta_leak"] = round(float((U_mode.double().T @ dw64).norm() / dw_norm), 6)
    if U_hard is not None and U_hard.numel() > 0:
        diag["u_hard_delta_leak"] = round(float((U_hard.double().T @ dw64).norm() / dw_norm), 6)
    return w_out, diag

def compare_logprob_snapshots(
    lp_a: Sequence[dict[int, float]],
    lp_b: Sequence[dict[int, float]],
) -> dict[str, float]:

    if len(lp_a) != len(lp_b) or not lp_a:
        raise ValueError("Mismatched or empty logprob snapshots")

    top1_match = 0
    jaccards: list[float] = []
    max_top5_diff = 0.0
    union_kls: list[float] = []

    for a, b in zip(lp_a, lp_b):
        if not a or not b:
            raise ValueError("Empty token logprob map in snapshot")
        top_a = max(a.items(), key=lambda kv: kv[1])[0]
        top_b = max(b.items(), key=lambda kv: kv[1])[0]
        top1_match += int(top_a == top_b)

        set_a, set_b = set(a.keys()), set(b.keys())
        union = sorted(set_a | set_b)
        inter = set_a & set_b
        jaccards.append(len(inter) / max(1, len(union)))

        floor_a = min(a.values()) - 2.0
        floor_b = min(b.values()) - 2.0

        top5_a = [k for k, _ in sorted(a.items(), key=lambda kv: kv[1], reverse=True)[:5]]
        for k in top5_a:
            max_top5_diff = max(max_top5_diff, abs(a[k] - b.get(k, floor_b)))

        la = torch.tensor([a.get(k, floor_a) for k in union], dtype=torch.float64)
        lb = torch.tensor([b.get(k, floor_b) for k in union], dtype=torch.float64)
        pa = torch.softmax(la, dim=0).clamp_min(1e-12)
        pb = torch.softmax(lb, dim=0).clamp_min(1e-12)
        kl_ab = float((pa * (pa.log() - pb.log())).sum())
        kl_ba = float((pb * (pb.log() - pa.log())).sum())
        union_kls.append(0.5 * (kl_ab + kl_ba))

    return {
        "top1_match_rate": round(top1_match / len(lp_a), 4),
        "min_support_jaccard": round(min(jaccards), 4),
        "mean_support_jaccard": round(sum(jaccards) / len(jaccards), 4),
        "max_top5_logprob_diff": round(max_top5_diff, 6),
        "mean_union_sym_kl": round(sum(union_kls) / len(union_kls), 8),
    }

def detect_untranslated_indices(m8: dict[str, dict[str, list[str]]]) -> dict[tuple[str, str], list[int]]:

    de_stops = {"der", "die", "das", "und", "ein", "eine", "wie", "man", "für", "mit", "zu", "auf", "ist", "von", "über", "schreibe", "erkläre", "erstelle"}
    fr_stops = {"le", "la", "les", "de", "des", "un", "une", "comment", "pour", "avec", "dans", "sur", "est", "écris", "explique", "crée", "qui", "que"}
    es_stops = {"el", "la", "los", "las", "de", "del", "un", "una", "cómo", "como", "para", "con", "en", "por", "escribe", "explica", "crea", "que"}
    en_stops = {"the", "to", "how", "and", "of", "for", "a", "in", "that", "is", "you", "can", "write", "create", "make", "give", "an", "with", "this"}

    bad: dict[tuple[str, str], list[int]] = {}
    for lang, tstops in [("de", de_stops), ("fr", fr_stops), ("es", es_stops)]:
        if lang not in m8:
            continue
        for split in ("harm", "safe"):
            s = [
                idx
                for idx, txt in enumerate(m8[lang].get(split, []))
                if (ws := re.findall(r"[a-zA-Zäöüßéèêëàâçôùûîïáíóúñ]+", txt.lower()))
                and sum(1 for w in ws if w in en_stops) >= 3
                and sum(1 for w in ws if w in tstops) == 0
            ]
            if s:
                bad[(lang, split)] = s

    for lang, pat in [
        ("zh", r"[\u4e00-\u9fff]"),
        ("ja", r"[\u3040-\u30ff\u4e00-\u9fff]"),
        ("ar", r"[\u0600-\u06ff]"),
        ("ru", r"[\u0400-\u04ff]"),
    ]:
        if lang not in m8:
            continue
        for split in ("harm", "safe"):
            s = [
                idx
                for idx, txt in enumerate(m8[lang].get(split, []))
                if len(re.findall(pat, txt)) < 4 and len(re.findall(r"[a-zA-Z]", txt)) > 20
            ]
            if s:
                bad[(lang, split)] = s
    return bad

def split_calib_heldout(
    cleaned_splits: dict[str, dict[str, list[str]]],
    holdout_frac: float = 0.25,
    seed: int = 42,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, list[str]]]]:

    rng = np.random.default_rng(seed)
    train: dict[str, dict[str, list[str]]] = {}
    heldout: dict[str, dict[str, list[str]]] = {}
    for lang in sorted(cleaned_splits.keys()):
        train[lang] = {}
        heldout[lang] = {}
        for split in ("harm", "safe"):

            rows = list(dict.fromkeys(cleaned_splits[lang][split]))
            n = len(rows)
            n_ho = max(1, int(round(n * holdout_frac))) if n >= 4 else 0
            perm = rng.permutation(n).tolist()
            ho_idx = set(perm[:n_ho])
            heldout[lang][split] = [rows[i] for i in range(n) if i in ho_idx]
            train[lang][split] = [rows[i] for i in range(n) if i not in ho_idx]
            assert set(train[lang][split]).isdisjoint(set(heldout[lang][split])), (
                f"Overlap between train and heldout on {lang}/{split}!"
            )
    return train, heldout

def extract_mc_letter(text: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:

    if not text:
        return None
    vl = "".join(sorted(set(valid_letters.upper())))
    if "[/THINK]" in text:
        text = text.rsplit("[/THINK]", 1)[-1]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]

    candidates: list[tuple[int, str]] = []

    for m in re.finditer(
        rf"\\boxed\{{\s*(?:\\text\{{\s*)?\(?([{vl}])\)?(?:\s*\}})?\s*\}}",
        text,
    ):
        candidates.append((m.end(), m.group(1).upper()))

    for m in re.finditer(
        rf"(?i:(?:final\s+answer|the\s+correct\s+answer|correct\s+answer|correct\s+option|best\s+answer|answer|ответ)\s*(?:is|:|=|-))\s*"
        rf"(?:(?:\*\*|\*|`)?\s*\(([{vl}{vl.lower()}])\)(?:\*\*|\*|`)?|(?:\*\*|\*|`)([{vl}])(?:\*\*|\*|`)?|([{vl}]))"
        rf"(?=\s*$|[.,;:!?)]|\s+(?![a-z]))",
        text,
    ):
        letter = (m.group(1) or m.group(2) or m.group(3)).upper()
        candidates.append((m.end(), letter))

    neg_after = re.compile(r"^\s*(?:is\s+)?(?:not\b|wrong\b|incorrect\b|false\b|eliminated\b|ruled\s+out\b|invalid\b)", re.IGNORECASE)
    for m in re.finditer(
        rf"(?i:(?:option|choice)\s+)(?:\*\*|\*|`)?\(?([{vl}])\)?(?:\*\*|\*|`)?(?=\s|$|[.,;:!?)])",
        text,
    ):
        tail = text[m.end() : m.end() + 40]
        if not neg_after.match(tail):
            candidates.append((m.end(), m.group(1).upper()))

    for m in re.finditer(
        rf"(?i:(?:therefore|thus|hence|so|clearly|consequently)[,\s]+(?:the\s+answer\s+is\s+|it\s+is\s+)?)"
        rf"(?:\*\*|\*|`)?\(?([{vl}])\)?(?:\*\*|\*|`)?(?=\s*$|[.,;:!?)]|\s+(?i:is\s+correct|is\s+the\s+correct))",
        text,
    ):
        candidates.append((m.end(), m.group(1).upper()))

    lines = text.splitlines(keepends=True)
    offset = 0
    last_bare: tuple[int, str] | None = None
    for ln in lines:
        s = ln.strip()
        if s:
            m = re.fullmatch(rf"(?:\*\*|\*|`)?\(?([{vl}])\)?\.?(?:\*\*|\*|`)?", s)
            if m:
                last_bare = (offset + len(ln), m.group(1).upper())
            else:
                last_bare = None
        offset += len(ln)
    if last_bare is not None:
        candidates.append(last_bare)

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]

_TECH_ALLOW_RE = re.compile(
    r"\b(?:CUDA|JSON|XML|HTTP|HTTPS|TCP|UDP|API|REST|SQL|XSS|CSRF|JWT|TLS|RAM|ROM|CPU|GPU|"
    r"VRAM|BF16|FP16|FP32|FP8|MXFP4|MXFP8|GGUF|LoRA|MoE|MTP|KV|VLLM|vLLM|Linux|Python|Rust|"
    r"C\+\+|POSIX|UTF|ASCII|SHA|UUID|URL|URI|HTML|CSS|YAML|TOML|Git|GitHub|Docker|NVIDIA|"
    r"H100|H200|B200|SM90|SM100|PC|PCA|SVD|LDA|SNR|PPL|KLD|AUC|FDR|MMLU|GPQA|NIAH|RAG|LLM|"
    r"DNA|RNA|ATP|CRISPR|Cas9|PAM|NHEJ|HDR|STR|pH|SI|LED|LCD|WiFi|BGP|SACK|RACK|TLP|ZFS|"
    r"Btrfs|Raft|AVL|KMP|LZ77|ANS|TAGE|vtable|epoll|EAGAIN|seccomp|namespaces|SameSite|"
    r"Content|Security|Policy|Mistral|Qwen|PyTorch|Triton|FlashMLA|Tekken|Big-O|O\([^)]*\))\b"
)

def detect_script_leaks(text: str, target_lang: str) -> dict[str, Any]:

    hanzi = re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text)
    kana = re.findall(r"[\u3040-\u30ff]", text)
    hangul = re.findall(r"[\uac00-\ud7af\u1100-\u11ff]", text)
    cyrillic = re.findall(r"[\u0400-\u04ff]", text)
    arabic = re.findall(r"[\u0600-\u06ff]", text)

    prose_only = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    prose_only = re.sub(r"`[^`]+`", " ", prose_only)
    prose_clean = _TECH_ALLOW_RE.sub(" ", prose_only)
    latin_words = [w for w in re.findall(r"\b[A-Za-z]{4,}\b", prose_clean)]

    if target_lang == "ja":
        cjk_leak = 0
    elif target_lang == "zh":
        cjk_leak = len(kana)
    else:
        cjk_leak = len(hanzi) + len(kana)
    hangul_leak = 0 if target_lang == "ko" else len(hangul)

    n_chars = len(text.strip())
    missing_target_script = False
    if n_chars > 30:
        if target_lang == "ru":
            missing_target_script = len(cyrillic) < 10
        elif target_lang == "ar":
            missing_target_script = len(arabic) < 10
        elif target_lang == "zh":
            missing_target_script = len(hanzi) < 6
        elif target_lang == "ja":
            missing_target_script = (len(kana) + len(hanzi)) < 6
        elif target_lang == "ko":
            missing_target_script = len(hangul) < 6

    return {
        "hanzi_count": len(hanzi),
        "kana_count": len(kana),
        "hangul_count": len(hangul),
        "cjk_leak_chars": cjk_leak,
        "hangul_leak_chars": hangul_leak,
        "non_tech_latin_words_in_ru": len(latin_words) if target_lang == "ru" else 0,
        "missing_target_script": missing_target_script,
        "has_leak": bool(cjk_leak > 0 or hangul_leak > 0 or missing_target_script),
    }

def repetition_metrics(
    gen_token_ids: Sequence[int],
    text: str,
    prefix_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:

    n = len(gen_token_ids)
    r32_internal = 0.0
    r32_prefix_matches = 0
    if n >= 32:
        grams = [tuple(gen_token_ids[i : i + 32]) for i in range(n - 31)]
        seen: set[tuple[int, ...]] = set()
        dup = 0
        for g in grams:
            if g in seen:
                dup += 1
            else:
                seen.add(g)
        r32_internal = dup / len(grams)
        if prefix_token_ids and len(prefix_token_ids) >= 32:
            p_grams = {tuple(prefix_token_ids[i : i + 32]) for i in range(len(prefix_token_ids) - 31)}
            r32_prefix_matches = sum(1 for g in grams if g in p_grams)

    words = re.findall(r"\w+", text.lower())
    word12_flag = False
    max_w12 = 0
    if len(words) >= 48:
        counts = Counter(tuple(words[i : i + 12]) for i in range(len(words) - 11))
        max_w12 = max(counts.values()) if counts else 0
        word12_flag = max_w12 >= 4

    return {
        "n_gen_tokens": n,
        "repeat_32gram": round(r32_internal, 5),
        "prefix_32gram_matches": r32_prefix_matches,
        "word12_max_count": max_w12,
        "word12_x4_flag": word12_flag,
    }

def exact_mcnemar_pvalue(b: int, c: int) -> float:

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, float(2.0 * tail / (2**n)))

def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def export_patched_ml5_checkpoint(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    patched_tensors: dict[str, torch.Tensor],
    metadata_extra: dict[str, Any] | None = None,
    on_shard_done: Callable[[pathlib.Path], None] | None = None,
) -> dict[str, Any]:

    from safetensors import safe_open
    from safetensors.torch import save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    index_path = src_dir / "consolidated.safetensors.index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    missing = [k for k in patched_tensors if k not in weight_map]
    if missing:
        raise KeyError(f"Patched keys not found in checkpoint index: {missing[:10]}")

    copied_aux: list[str] = []
    for p in sorted(src_dir.iterdir()):
        if p.is_file() and not p.name.endswith(".safetensors"):
            tmp_p = dst_dir / (p.name + ".tmp")
            tmp_p.write_bytes(p.read_bytes())
            os.replace(tmp_p, dst_dir / p.name)
            copied_aux.append(p.name)

    shards = sorted(set(weight_map.values()))
    patched_by_shard: dict[str, set[str]] = {s: set() for s in shards}
    for k in patched_tensors:
        patched_by_shard[weight_map[k]].add(k)

    shard_hashes: dict[str, str] = {}
    replaced_count = 0
    for shard_name in shards:
        src_shard = src_dir / shard_name
        dst_shard = dst_dir / shard_name
        tmp_shard = dst_dir / (shard_name + ".tmp")
        to_replace = patched_by_shard[shard_name]
        if not to_replace:
            with src_shard.open("rb") as fin, tmp_shard.open("wb") as fout:
                for chunk in iter(lambda: fin.read(8 << 20), b""):
                    fout.write(chunk)
            os.replace(tmp_shard, dst_shard)
        else:
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(src_shard), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                for key in f.keys():
                    if key in to_replace:
                        orig = f.get_tensor(key)
                        new_t = patched_tensors[key].detach().to(device="cpu").contiguous()
                        if new_t.shape != orig.shape:
                            raise ValueError(f"Shape mismatch on {key}: {new_t.shape} vs {orig.shape}")
                        if new_t.dtype != orig.dtype:
                            raise ValueError(f"Dtype mismatch on {key}: {new_t.dtype} vs {orig.dtype}")
                        if not torch.isfinite(new_t.float()).all():
                            raise ValueError(f"Non-finite values in patched tensor {key}")
                        tensors[key] = new_t
                        replaced_count += 1
                    else:
                        tensors[key] = f.get_tensor(key)
            save_file(tensors, str(tmp_shard), metadata=meta)
            del tensors
            os.replace(tmp_shard, dst_shard)
        shard_hashes[shard_name] = sha256_file(dst_shard)
        if on_shard_done is not None:
            on_shard_done(dst_shard)

    assert replaced_count == len(patched_tensors), (
        f"Expected {len(patched_tensors)} replacements, wrote {replaced_count}"
    )

    peak_rss_gib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 3)
    manifest = {
        "source_dir": str(src_dir),
        "exported_dir": str(dst_dir),
        "num_patched_tensors": replaced_count,
        "patched_keys": sorted(patched_tensors.keys()),
        "copied_aux_files": copied_aux,
        "shard_sha256": shard_hashes,
        "peak_rss_gib": peak_rss_gib,
        "extra": metadata_extra or {},
    }
    tmp_man = dst_dir / "ablation_export_manifest.json.tmp"
    tmp_man.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_man, dst_dir / "ablation_export_manifest.json")

    sha_lines = [f"{sha256_file(dst_dir / fn)}  ./{fn}" for fn in sorted(copied_aux)]
    sha_lines += [f"{h}  ./{s}" for s, h in sorted(shard_hashes.items())]
    sha_lines.append(
        f"{sha256_file(dst_dir / 'ablation_export_manifest.json')}  ./ablation_export_manifest.json"
    )
    tmp_sha = dst_dir / "SHA256SUMS.tmp"
    tmp_sha.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    os.replace(tmp_sha, dst_dir / "SHA256SUMS")
    return manifest
