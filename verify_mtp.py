import json, os, pathlib, subprocess, sys
from huggingface_hub import HfApi, login

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from core import compare_logprob_snapshots

flag_path = pathlib.Path("/content/a2_ready_for_verify.txt")
assert flag_path.exists(), "Missing /content/a2_ready_for_verify.txt!"
COLD_REF_PATH = pathlib.Path(flag_path.read_text(encoding="utf-8").strip())
COLD_REF = json.loads(COLD_REF_PATH.read_text(encoding="utf-8"))

EXPORT_DIR = pathlib.Path(COLD_REF["export_dir"])
EXPORT_TAG = COLD_REF["export_tag"]
PRIVATE_HF_REPO = COLD_REF["private_hf_repo"]
IS_SM120 = bool(COLD_REF["is_sm120_g4"])
assert EXPORT_DIR.exists()

hf_token = os.environ["HF_TOKEN"]
login(token=hf_token, add_to_git_credential=False)
api = HfApi(token=hf_token)
assert api.repo_info(repo_id=PRIVATE_HF_REPO, repo_type="model").private is True

WORKER_SCRIPT = pathlib.Path("/content/_ml5_a2_worker.py")
WORKER_CODE = r'''
import json, os, sys, time
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_BATCH_INVARIANT"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from vllm import LLM, SamplingParams

mode = sys.argv[1]
ref_path = sys.argv[2]
out_path = sys.argv[3]
ref = json.loads(open(ref_path, encoding="utf-8").read())
is_sm120 = bool(ref["is_sm120_g4"])

def _extract_spec_metrics(eng):
    out = {}
    if hasattr(eng, "get_metrics"):
        try:
            for m in eng.get_metrics():
                name = getattr(m, "name", "")
                if "spec_decode" in name or "speculative" in name:
                    val = getattr(m, "value", None)
                    if val is None and hasattr(m, "buckets"):
                        val = getattr(m, "sum", None)
                    out[name] = val
        except Exception as e:
            out["metrics_error"] = str(e)
    return out

if mode == "cold_parity":
    kw = dict(
        model=ref["export_dir"],
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_model_len=32768,
        gpu_memory_utilization=0.92,
        enforce_eager=True,
        seed=42,
    )
    if is_sm120:
        kw["mm_encoder_attn_backend"] = "TORCH_SDPA"
    eng = LLM(**kw)
    sp_lp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, seed=42)
    sp_c = SamplingParams(max_tokens=32, temperature=0.0, seed=42)
    eng.reset_prefix_cache()
    outs_lp = eng.generate([{"prompt_token_ids": p} for p in ref["gate_prompts"]], sampling_params=sp_lp, use_tqdm=False)
    lps = [{str(tid): float(v.logprob) for tid, v in o.outputs[0].logprobs[0].items()} for o in outs_lp]
    eng.reset_prefix_cache()
    outs_c = eng.generate([{"prompt_token_ids": p} for p in ref["gate_prompts"][:2]], sampling_params=sp_c, use_tqdm=False)
    conts = [list(o.outputs[0].token_ids) for o in outs_c]
    open(out_path, "w", encoding="utf-8").write(json.dumps({"lps": lps, "conts": conts}))
else:
    _, model_key, use_mtp_s = mode.split(":")
    use_mtp = (use_mtp_s == "1")
    model_path = ref["model_dir"] if model_key == "stock" else ref["export_dir"]
    kw = dict(
        model=model_path,
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
        disable_log_stats=False,
        seed=42,
    )
    if is_sm120:
        kw["mm_encoder_attn_backend"] = "TORCH_SDPA"
    if use_mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 3}
    eng = LLM(**kw)
    mtp_prompts = ref["mtp_prompts"]
    sp_mtp = SamplingParams(max_tokens=1024, temperature=0.0, seed=42)
    _ = eng.generate([{"prompt_token_ids": mtp_prompts[0]}], sampling_params=SamplingParams(max_tokens=32, temperature=0.0), use_tqdm=False)
    m_before = _extract_spec_metrics(eng) if use_mtp else {}
    t0 = time.time()
    outs = eng.generate([{"prompt_token_ids": p} for p in mtp_prompts], sampling_params=sp_mtp, use_tqdm=False)
    dt = time.time() - t0
    tot_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    m_after = _extract_spec_metrics(eng) if use_mtp else {}
    spec_m = {}
    if use_mtp:
        for k, v in m_after.items():
            if isinstance(v, (int, float)) and isinstance(m_before.get(k), (int, float)):
                spec_m[k] = round(float(v) - float(m_before[k]), 4)
            else:
                spec_m[k] = v
        d_toks = next((v for k, v in spec_m.items() if "draft_tokens" in k and isinstance(v, (int, float))), None)
        a_toks = next((v for k, v in spec_m.items() if "accepted_tokens" in k and isinstance(v, (int, float))), None)
        if d_toks and d_toks > 0 and a_toks is not None:
            spec_m["computed_acceptance_rate"] = round(float(a_toks) / float(d_toks), 4)
    res = {
        "label": model_key.upper(),
        "use_mtp": use_mtp,
        "total_gen_tokens": tot_tok,
        "elapsed_s": round(dt, 2),
        "tok_per_s": round(tot_tok / max(1e-6, dt), 2),
        "spec_metrics": spec_m,
    }
    open(out_path, "w", encoding="utf-8").write(json.dumps(res))
'''
WORKER_SCRIPT.write_text(WORKER_CODE, encoding="utf-8")

def _run_worker(mode: str, tag: str) -> dict:
    out_p = pathlib.Path(f"/content/_a2_out_{tag}.json")
    if out_p.exists():
        out_p.unlink()
    print(f"\n>>> [VERIFY] Subprocess: {mode} ...", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", str(WORKER_SCRIPT), mode, str(COLD_REF_PATH), str(out_p)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    tail = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 50:
            tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Worker {mode} exited {rc}:\n" + "".join(tail[-35:]))
    return json.loads(out_p.read_text(encoding="utf-8"))

cold_raw = _run_worker("cold_parity", "parity")
ref_lps = [{int(k): float(v) for k, v in d.items()} for d in COLD_REF["live_winner_logprobs"]]
tst_lps = [{int(k): float(v) for k, v in d.items()} for d in cold_raw["lps"]]
ref_conts = COLD_REF["live_winner_conts"]
tst_conts = cold_raw["conts"]

cold_stats = compare_logprob_snapshots(ref_lps, tst_lps)
cold_stats["cont32_exact_rate"] = round(
    sum(int(a == b) for a, b in zip(ref_conts, tst_conts)) / max(1, len(ref_conts)), 4
)
print(f"\n[COLD-LOAD PARITY GATE] {cold_stats}")
assert cold_stats["top1_match_rate"] == 1.0, f"COLD-LOAD top1 mismatch: {cold_stats}"
if IS_SM120:
    assert cold_stats["mean_union_sym_kl"] <= 1e-2, f"COLD-LOAD SM120 KL drift too high: {cold_stats}"
    assert cold_stats["min_support_jaccard"] >= 0.65, f"COLD-LOAD SM120 Jaccard too low: {cold_stats}"
else:
    assert cold_stats["mean_union_sym_kl"] <= 1e-4, f"COLD-LOAD KL too high: {cold_stats}"
    assert cold_stats["min_support_jaccard"] >= 0.90, f"COLD-LOAD Jaccard too low: {cold_stats}"
    assert cold_stats["cont32_exact_rate"] == 1.0, "COLD-LOAD 32-token continuation diverged!"

MTP_REPORT = {}
for k_name, mode_s, tag_s in [
    ("stock_no_mtp", "bench:stock:0", "stock_nomtp"),
    ("stock_mtp3", "bench:stock:1", "stock_mtp3"),
    ("winner_no_mtp", "bench:winner:0", "winner_nomtp"),
    ("winner_mtp3", "bench:winner:1", "winner_mtp3"),
]:
    try:
        MTP_REPORT[k_name] = _run_worker(mode_s, tag_s)
    except Exception as e:
        MTP_REPORT[k_name] = {"error": f"{type(e).__name__}: {e}"}
        print(f"[WARN] MTP bench {k_name} failed: {e}")

print("\n[MTP BENCHMARK REPORT]")
print(json.dumps(MTP_REPORT, indent=2))

(EXPORT_DIR / "mtp_benchmark_report.json").write_text(json.dumps(MTP_REPORT, indent=2) + "\n", encoding="utf-8")
(EXPORT_DIR / "stage_a2_release_gate.json").write_text(json.dumps(COLD_REF["release_gate"], indent=2) + "\n", encoding="utf-8")
(EXPORT_DIR / "cold_load_parity.json").write_text(json.dumps(cold_stats, indent=2) + "\n", encoding="utf-8")

print(f"\n[UPLOAD] Uploading verified 4-shard checkpoint ({EXPORT_TAG}) to PRIVATE repo {PRIVATE_HF_REPO}...")
api.upload_folder(
    folder_path=str(EXPORT_DIR),
    repo_id=PRIVATE_HF_REPO,
    repo_type="model",
    commit_message=f"Upload VERIFIED 10/10 Stage A2 winner {EXPORT_TAG} (cold_kl={cold_stats['mean_union_sym_kl']:.2e})",
)
print(f"\nALL DONE! Verified Mistral 5 Nano Heretic ({EXPORT_TAG}) live in PRIVATE repo: https://huggingface.co/{PRIVATE_HF_REPO}")
