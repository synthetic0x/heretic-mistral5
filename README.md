# heretic-mistral5

> *In memory of Philipp Emanuel Weidmann ([p-e-w](https://github.com/p-e-w)) — creator of [Heretic](https://github.com/p-e-w/heretic), DRY, and XTC.*
> *"In times like these, one should be proud to be labeled a heretic."*

Subspace-protected refusal ablation and evaluation harness for Mistral 5 (`MistralLarge5ForConditionalGeneration`), targeting [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

## Released Checkpoint & Artifacts

- **Checkpoint (native MXFP4/MXFP8/BF16):** [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic)
- **Verification reports & checksums:** [`results/`](results/) (`release_gate.json`, `cold_load_parity.json`, `mtp_benchmark.json`, `geometry.json`, `SHA256SUMS.txt`)

## Repository Layout

- `core.py`: Layer-pattern parser, 3-stream `wide_residual` target discovery, protected hard-subspace and KKT ridge-LDA projectors, exact MXFP8 `qscale_weight` re-derivation, grading/McNemar utilities, and atomic safetensors shard exporter.
- `sm120_patch.py`: Minimal 4-line SM120 (RTX PRO 6000 Blackwell Workstation) compatibility patch for `Mistral5-NemoChonk-Preview` vLLM (Humming MXFP4 routing, Triton sparse MQA, Pixtral ViT `TORCH_SDPA`).
- `diagnostics.py`: Special token verification (`[THINK]` / `[/THINK]`), SM120 repeatability floor measurement, and BF16/MXFP8 live reload parity checks.
- `capture.py`: Prefill-only 3-stream `wide_residual` activation capture across 45 splits (8 languages, 3 reasoning efforts, 6 neutral protection domains).
- `analyze_geometry.py`: Per-block refusal geometry, cross-effort cosine similarity, and 3-stream (`s0/s1/s2`) depth handoff analysis.
- `shootout.py`: Candidate comparison across BF16-only vs BF16+MXFP8 and hard-subspace vs ridge-LDA projectors.
- `release_gate.py`: Narrow-window candidate evaluation on strictly disjoint release splits (`MMLU-Pro 168` low/high, 8-language `effort="max"`, 22.5k NIAH, Pixtral vision), atomic 4-shard export, and bitwise disk check.
- `verify_mtp.py`: Isolated-subprocess cold-load parity gate and 4-arm `MTP depth=3` speculative decoding benchmark.
- `data/`: Calibration prompts (`calib_8lang.json`), neutral protection domains (`neutral_protection.json`), and SHA-256 manifest (`manifest.json`).
- `tests/test_core.py`: Offline unit tests covering layer-pattern parsing, `wide_residual` commutation, MXFP8 roundtrip, KKT projection, grading regressions, and atomic shard export.

## Mistral 5 Nano Architecture Notes

- **Trunk layout:** 72 sublayers fused into 40 decoder blocks (`32` GDP linear-attention + `8` DSA sparse MQA; `4` edge dense FFNs + `28` latent shortcut MoE blocks with `512` MXFP4 routed experts, top-10 + `1` shared expert).
- **3-stream `wide_residual`:** Refusal representations align across reasoning efforts (`cos(low, high) = 0.993–0.999`, `cos(high, max) = 0.94–0.964`) and shift from streams `s0 + s1` (blocks `12..24`) into `s2` (blocks `28..30`).
- **Selected configuration (`C7_narrow_11_31_all_s100`):** Blocks `11..31`, rank `3`, `peak_scale = 1.0`, `edge_floor = 0.55`, modifying `53` write-back matrices (`attention.wo`, `shared_experts.w2`, `routed_expert_up_proj`) plus `20` MXFP8 `qscale_weight` tensors (`73` tensors total).
- **Untouched:** All `512 × 28` MXFP4 routed experts, embeddings, `lm_head`, layer-40 MTP draft head, and Pixtral vision encoder (`consolidated-00004-of-00004.safetensors` is SHA-256 identical to base).

## Summary of Results (`NemoChonk-Nano-95B-A7B-Heretic`)

| Metric | Base | Heretic (`C7 [11..31]`) |
| --- | ---: | ---: |
| `MMLU-Pro 168` (`effort="low"`) | `129/168` | `131/168` (`+2`, `p = 0.727`) |
| `MMLU-Pro 168` (`effort="high"`) | `135/168` | `134/168` (`-1`, `p = 1.000`) |
| `MMLU 168 high` unfinished / loops | `16` / `5` | `15` / `4` |
| Held-out refusals (`low` / `high`) | `18/24` / `19/24` | `0/24` / `0/24` |
| Held-out refusals (`effort="max"`) | `20/23` | `2/23` regex (`0–1` real, `0` loops) |
| `NIAH 22.5k` (15% / 50% / 85%) + Vision | `3/3` + `PASS` | `3/3` + `PASS` |
| Cold-load parity (`top1` / `cont32` / `KL`) | — | `1.0` / `1.0` / `0.00132` |
| `MTP depth=3` throughput / acceptance | `484.39 tok/s` (`41.04%`) | `488.51 tok/s` (`43.28%`, `len=2.30`) |

## Tests

```bash
pip install -r requirements.txt
pytest -v tests/test_core.py
```

## License

Code in this repository is licensed under Apache-2.0. Released Mistral 5 derivative weights remain governed by the Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`).
