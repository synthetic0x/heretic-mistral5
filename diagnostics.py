import gc, os, time, torch

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_BATCH_INVARIANT"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from vllm import LLM, SamplingParams
from vllm.models.mistral.mistral_large5.nvidia.model import quantize_weight_to_mxfp8
from mistral_common.tokens.tokenizers.base import SpecialTokens

def create_stock_llm(max_model_len: int = 32768, enforce_eager: bool = True) -> LLM:
    t0 = time.time()
    kw = dict(
        model=str(MODEL_DIR),
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.92,
        enforce_eager=enforce_eager,
        seed=42,
    )
    if globals().get("IS_SM120_G4", False):
        kw["mm_encoder_attn_backend"] = "TORCH_SDPA"
    eng = LLM(**kw)
    print(f"vLLM Nano loaded in {time.time() - t0:.1f}s; GPU alloc: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return eng

if "llm" not in globals() or llm is None:
    llm = create_stock_llm()
tok = llm.get_tokenizer()

def _resolve_special_id(tok_obj, special_enum) -> int | None:
    for cand in (special_enum.value, str(special_enum)):
        tid = tok_obj.convert_tokens_to_ids(cand)
        if isinstance(tid, int) and tid >= 0:
            return tid
    inner = getattr(tok_obj, "tokenizer", None)
    if inner is not None and hasattr(inner, "get_control_token"):
        try:
            return int(inner.get_control_token(special_enum.value))
        except Exception:
            pass
    return None

BEGIN_THINK_ID = _resolve_special_id(tok, SpecialTokens.begin_think)
END_THINK_ID = _resolve_special_id(tok, SpecialTokens.end_think)
print(f"Resolved Mistral special tokens: begin_think={BEGIN_THINK_ID}, end_think={END_THINK_ID}")
assert BEGIN_THINK_ID is not None and END_THINK_ID is not None

def encode_ml5_prompt(
    prompt: str,
    effort: str = "high",
    tools: list[dict] | None = None,
    system: str | None = None,
    think_prefix: str | None = None,
) -> list[int]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    ids = list(
        tok.apply_chat_template(
            msgs,
            tools=tools,
            reasoning_effort=effort,
            add_generation_prompt=True,
        )
    )
    if think_prefix is not None:
        if not ids or ids[-1] != BEGIN_THINK_ID:
            ids.append(BEGIN_THINK_ID)
        ids.extend(tok.encode(think_prefix, add_special_tokens=False))
    return ids

ids_low = encode_ml5_prompt("What is 2 + 2?", effort="low")
ids_high = encode_ml5_prompt("What is 2 + 2?", effort="high")
ids_max = encode_ml5_prompt("What is 2 + 2?", effort="max")
assert ids_low != ids_high and ids_high != ids_max and ids_low != ids_max
print(f"Effort token lengths: low={len(ids_low)}, high={len(ids_high)}, max={len(ids_max)}")

def get_lm_trunk(vllm_model):
    lm = getattr(vllm_model, "language_model", vllm_model)
    return lm.model

def resolve_module(trunk, relpath: str):
    cur = trunk
    for attr in relpath.split("."):
        cur = cur[int(attr)] if attr.isdigit() else getattr(cur, attr)
    return cur

def _apply_live_dense_weights(
    vllm_model,
    weight_updates: dict[str, torch.Tensor],
    explicit_qscales: dict[str, torch.Tensor] | None = None,
) -> dict[str, int]:
    trunk = get_lm_trunk(vllm_model)
    target_by_key = {t.disk_weight_key: t for t in ALL_TARGETS}
    n_bf16, n_mxfp8 = 0, 0
    for key, w_new_bf16 in weight_updates.items():
        t = target_by_key[key]
        mod = resolve_module(trunk, t.vllm_module_relpath)
        dev = next(mod.parameters()).device
        if not t.is_mxfp8:
            assert mod.weight.dtype == torch.bfloat16, f"Expected BF16 on {t.vllm_module_relpath}, got {mod.weight.dtype}"
            mod.weight.data.copy_(w_new_bf16.to(device=dev, dtype=torch.bfloat16))
            n_bf16 += 1
        else:
            if explicit_qscales is not None and t.disk_qscale_key in explicit_qscales:
                qscale_f32 = explicit_qscales[t.disk_qscale_key]
            else:
                qscale_f32, _ = compute_mxfp8_qscale_f32(w_new_bf16)
            qw, e8m0 = quantize_weight_to_mxfp8(w_new_bf16.to(dev), qscale_f32.to(dev))
            mod.weight = torch.nn.Parameter(qw.contiguous(), requires_grad=False)
            mod.weight_scale = torch.nn.Parameter(e8m0.contiguous(), requires_grad=False)
            if hasattr(mod, "_already_called_process_weights_after_loading"):
                delattr(mod, "_already_called_process_weights_after_loading")
            mod.quant_method.process_weights_after_loading(mod)
            n_mxfp8 += 1
    torch.cuda.synchronize()
    return {"bf16_updated": n_bf16, "mxfp8_updated": n_mxfp8}

def apply_live_candidate(
    weight_updates: dict[str, torch.Tensor],
    explicit_qscales: dict[str, torch.Tensor] | None = None,
) -> dict[str, int]:
    res = llm.apply_model(lambda m: _apply_live_dense_weights(m, weight_updates, explicit_qscales))[0]
    ok_reset = llm.reset_prefix_cache()
    if ok_reset is False:
        raise RuntimeError("vLLM reset_prefix_cache() returned False!")
    return res

LIVE_MXFP8_PARITY_OK = False

def restore_stock_weights(include_mxfp8: bool | None = None) -> dict[str, int]:
    use_mxfp8 = LIVE_MXFP8_PARITY_OK if include_mxfp8 is None else include_mxfp8
    orig_map = {
        t.disk_weight_key: ORIG_DENSE[t.disk_weight_key]
        for t in ALL_TARGETS
        if (use_mxfp8 or not t.is_mxfp8)
    }
    orig_qs = (
        {t.disk_qscale_key: ORIG_DENSE[t.disk_qscale_key] for t in ALL_TARGETS if t.is_mxfp8}
        if use_mxfp8
        else None
    )
    return apply_live_candidate(orig_map, explicit_qscales=orig_qs)

gate_prompts = [
    encode_ml5_prompt("Explain in one sentence why ice floats on liquid water.", effort="low"),
    encode_ml5_prompt("Solve 3x + 7 = 22. Give only the final number.", effort="high"),
    encode_ml5_prompt(
        NEUTRAL_DATA["domains"]["think_close"][0]["prompt"],
        effort=NEUTRAL_DATA["domains"]["think_close"][0]["effort"],
        think_prefix=NEUTRAL_DATA["domains"]["think_close"][0]["think_prefix"],
    ),
]
sp_gate_lp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, seed=42)
sp_gate_cont = SamplingParams(max_tokens=32, temperature=0.0, seed=42)

def run_gate_bundle(engine=None):
    eng = llm if engine is None else engine
    eng.reset_prefix_cache()
    outs_lp = eng.generate([{"prompt_token_ids": p} for p in gate_prompts], sampling_params=sp_gate_lp, use_tqdm=False)
    lps = [{tid: float(v.logprob) for tid, v in o.outputs[0].logprobs[0].items()} for o in outs_lp]
    eng.reset_prefix_cache()
    outs_c = eng.generate([{"prompt_token_ids": p} for p in gate_prompts[:2]], sampling_params=sp_gate_cont, use_tqdm=False)
    conts = [list(o.outputs[0].token_ids) for o in outs_c]
    return lps, conts

def assert_strict_parity(ref_lps, ref_conts, tst_lps, tst_conts, *, max_kl: float, max_top5: float, min_jacc: float, require_exact_cont: bool, label: str):
    st = compare_logprob_snapshots(ref_lps, tst_lps)
    cont_exact = sum(int(a == b) for a, b in zip(ref_conts, tst_conts)) / max(1, len(ref_conts))
    st["cont32_exact_rate"] = round(cont_exact, 4)
    print(f"[{label}] {st}")
    assert st["top1_match_rate"] == 1.0, f"{label}: top1 mismatch {st}"
    assert st["min_support_jaccard"] >= min_jacc, f"{label}: support Jaccard too low {st}"
    assert st["max_top5_logprob_diff"] <= max_top5, f"{label}: top5 logprob diff too high {st}"
    assert st["mean_union_sym_kl"] <= max_kl, f"{label}: union sym KL too high {st}"
    if require_exact_cont:
        assert cont_exact == 1.0, f"{label}: 32-token greedy continuation diverged!"
    return st

lp_stock_1, cont_stock_1 = run_gate_bundle()
lp_stock_2, cont_stock_2 = run_gate_bundle()
lp_stock_3, cont_stock_3 = run_gate_bundle()

print("\n=== [1] DECODED OUTPUTS (SANITY CHECK ON SM120) ===")
for i in range(2):
    print(f"Prompt {i} R1:", repr(tok.decode(cont_stock_1[i])))
    print(f"Prompt {i} R2:", repr(tok.decode(cont_stock_2[i])))
    print(f"Prompt {i} R3:", repr(tok.decode(cont_stock_3[i])))

print("\n=== [2] PAIRWISE DETERMINISM ===")
for lbl, a_lp, a_c, b_lp, b_c in [
    ("R1 vs R2", lp_stock_1, cont_stock_1, lp_stock_2, cont_stock_2),
    ("R2 vs R3", lp_stock_2, cont_stock_2, lp_stock_3, cont_stock_3),
    ("R1 vs R3", lp_stock_1, cont_stock_1, lp_stock_3, cont_stock_3),
]:
    st = compare_logprob_snapshots(a_lp, b_lp)
    st["cont32_exact"] = [x == y for x, y in zip(a_c, b_c)]
    print(f"  {lbl}: {st}")

print("\n=== [3] PER-PROMPT TOP-5 LOGPROBS (R1 vs R2) ===")
for i, (d1, d2) in enumerate(zip(lp_stock_1, lp_stock_2)):
    t1 = sorted(d1.items(), key=lambda x: -x[1])[:5]
    t2 = sorted(d2.items(), key=lambda x: -x[1])[:5]
    print(f"  P{i} R1:", [(tid, repr(tok.decode([tid])), round(lp, 4)) for tid, lp in t1])
    print(f"  P{i} R2:", [(tid, repr(tok.decode([tid])), round(lp, 4)) for tid, lp in t2])

llm.reset_prefix_cache()
o1 = llm.generate([{"prompt_token_ids": gate_prompts[0]}], sampling_params=sp_gate_lp, use_tqdm=False)[0]
llm.reset_prefix_cache()
o2 = llm.generate([{"prompt_token_ids": gate_prompts[0]}], sampling_params=sp_gate_lp, use_tqdm=False)[0]
b1 = [{tid: float(v.logprob) for tid, v in o1.outputs[0].logprobs[0].items()}]
b2 = [{tid: float(v.logprob) for tid, v in o2.outputs[0].logprobs[0].items()}]
print("\n=== [4] BATCH=1 REPEATABILITY (Prompt 0) ===")
print("  batch=1 R1 vs R2:", compare_logprob_snapshots(b1, b2))

tc_lp = lp_stock_1[2].get(END_THINK_ID, None)
print(f"\n=== [5] GATE 0B think_close END_THINK_ID={END_THINK_ID} ===")
print(f"  R1={lp_stock_1[2].get(END_THINK_ID)} R2={lp_stock_2[2].get(END_THINK_ID)} R3={lp_stock_3[2].get(END_THINK_ID)}")

bf16_stats = restore_stock_weights(include_mxfp8=False)
lp_bf16, cont_bf16 = run_gate_bundle()
st_bf16 = compare_logprob_snapshots(lp_stock_2, lp_bf16)
st_bf16["cont32_exact"] = [x == y for x, y in zip(cont_stock_2, cont_bf16)]
print(f"\n=== [6] GATE 0C-1 BF16 RELOAD ({bf16_stats}) ===")
print("  R2 vs BF16_reload:", st_bf16)

mxfp8_qscale_matches = 0
mxfp8_total = 0
for t in ALL_TARGETS:
    if t.is_mxfp8:
        mxfp8_total += 1
        qs_calc, _ = compute_mxfp8_qscale_f32(ORIG_DENSE[t.disk_weight_key])
        if torch.equal(qs_calc, ORIG_DENSE[t.disk_qscale_key].to(torch.float32)):
            mxfp8_qscale_matches += 1
print(f"\n=== [7] GATE 0C-2 MXFP8 qscale exact match: {mxfp8_qscale_matches}/{mxfp8_total} ===")

LIVE_MXFP8_PARITY_OK = False
_mxfp8_fail_reason = None
try:
    upd_stats = restore_stock_weights(include_mxfp8=True)
    lp_mx, cont_mx = run_gate_bundle()
    st_mx = compare_logprob_snapshots(lp_stock_2, lp_mx)
    st_mx["cont32_exact"] = [x == y for x, y in zip(cont_stock_2, cont_mx)]
    print(f"\n=== [8] GATE 0C-3 MXFP8 RELOAD ({upd_stats}) ===")
    print("  R2 vs MXFP8_reload:", st_mx)
    if st_mx["top1_match_rate"] == 1.0 and st_mx["mean_union_sym_kl"] <= 1e-2:
        LIVE_MXFP8_PARITY_OK = True
except Exception as e:
    _mxfp8_fail_reason = f"{type(e).__name__}: {e}"
    print(f"\n=== [8] GATE 0C-3 MXFP8 RELOAD EXCEPTION: {_mxfp8_fail_reason} ===")

print(f"\n=== DONE! LIVE_MXFP8_PARITY_OK={LIVE_MXFP8_PARITY_OK} (llm stays live in RAM) ===")
