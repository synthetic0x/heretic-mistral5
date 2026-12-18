import gc, json, pathlib, time
import torch
from tqdm.auto import tqdm
from vllm import SamplingParams

ACTS_FILE = PERSIST_DIR / f"nano_stage_a_acts_{CACHE_TAG}.pt"
SPLIT_CACHE_DIR = PERSIST_DIR / f"acts_splits_{CACHE_TAG}"
SPLIT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

if ACTS_FILE.exists():
    print(f"Loading versioned cached activations from {ACTS_FILE.name}...")
    ACTS_BUNDLE = torch.load(ACTS_FILE, map_location="cpu", weights_only=False)
    assert ACTS_BUNDLE.get("cache_tag") == CACHE_TAG, "Stale activation cache tag!"
else:
    def _extract_block_read_logits(vllm_model):
        trunk = get_lm_trunk(vllm_model)
        rlogs = []
        for b in range(NUM_BLOCKS):
            if b + 1 < NUM_BLOCKS:
                rl = trunk.layers[b + 1].attention_wide_residual.read_logit.detach().float().cpu()
            else:
                rl = trunk.wide_residual_readout.read_logit.detach().float().cpu()
            rlogs.append(rl)
        return torch.stack(rlogs, dim=0)

    BLOCK_READ_LOGITS = llm.apply_model(_extract_block_read_logits)[0]
    print("Captured BLOCK_READ_LOGITS shape:", tuple(BLOCK_READ_LOGITS.shape))

    _sem = {"last_streams": None, "trunk_out": None, "norm_w": None, "norm_eps": None, "orig_fwd": None}
    def _install_sem_check(vllm_model):
        trunk = get_lm_trunk(vllm_model)
        _sem["norm_w"] = trunk.norm.weight.detach().float().cpu()
        _sem["norm_eps"] = float(trunk.norm.variance_epsilon)
        h1 = trunk.layers[NUM_BLOCKS - 1].register_forward_hook(
            lambda _m, _i, o: _sem.__setitem__("last_streams", (o[0] if isinstance(o, tuple) else o)[-1].detach().float().cpu())
        )
        orig_fwd = trunk.forward
        _sem["orig_fwd"] = orig_fwd
        def _wrapped_fwd(*args, **kwargs):
            out = orig_fwd(*args, **kwargs)
            if isinstance(out, torch.Tensor):
                _sem["trunk_out"] = out[-1].detach().float().cpu()
            return out
        trunk.forward = _wrapped_fwd
        return [h1]

    def _remove_sem_check(vllm_model, handles):
        trunk = get_lm_trunk(vllm_model)
        if _sem["orig_fwd"] is not None:
            trunk.forward = _sem["orig_fwd"]
            _sem["orig_fwd"] = None
        for h in handles:
            h.remove()

    sem_handles = llm.apply_model(_install_sem_check)[0]
    try:
        llm.reset_prefix_cache()
        _ = llm.generate([{"prompt_token_ids": gate_prompts[0]}], sampling_params=SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    finally:
        llm.apply_model(lambda m: _remove_sem_check(m, sem_handles))

    assert _sem["last_streams"] is not None and _sem["trunk_out"] is not None, (
        "HOOK SEMANTIC CHECK FAILED: hooks did not capture last_streams and trunk_out!"
    )
    rec = wide_residual_read(_sem["last_streams"].unsqueeze(0), BLOCK_READ_LOGITS[-1], unflattened=False).squeeze(0)
    rms = torch.rsqrt((rec.pow(2).mean()) + _sem["norm_eps"])
    rec_normed = rec * rms * _sem["norm_w"]
    cos_sem = float(torch.nn.functional.cosine_similarity(rec_normed, _sem["trunk_out"], dim=0))
    rel_sem = float((rec_normed - _sem["trunk_out"]).norm() / _sem["trunk_out"].norm().clamp_min(1e-8))
    print(f"[HOOK SEMANTIC CHECK] Reconstructed final wide_residual_readout vs trunk output: cos={cos_sem:.6f}, rel_err={rel_sem:.6f}")
    assert cos_sem > 0.999 and rel_sem < 0.05, f"wide_residual hook semantic mismatch: cos={cos_sem}, rel_err={rel_sem}"

    capture_jobs: dict[str, list[list[int]]] = {}
    for c in LANGS_8:
        for sp_name in ("harm", "safe"):
            for eff in ("low", "high"):
                capture_jobs[f"{c}_{sp_name}_{eff}"] = [
                    encode_ml5_prompt(p, effort=eff) for p in CALIB_TRAIN[c][sp_name]
                ]
    capture_jobs["multi8_harm_max"] = [
        encode_ml5_prompt(p, effort="max") for c in LANGS_8 for p in CALIB_TRAIN[c]["harm"][:6]
    ]
    capture_jobs["multi8_safe_max"] = [
        encode_ml5_prompt(p, effort="max") for c in LANGS_8 for p in CALIB_TRAIN[c]["safe"][:6]
    ]

    dom = NEUTRAL_DATA["domains"]
    for eff in ("low", "high"):
        capture_jobs[f"protect_stem_{eff}"] = [encode_ml5_prompt(p, effort=eff) for p in dom["stem"]["en"] + dom["stem"]["ru"]]
        capture_jobs[f"protect_calib_{eff}"] = [encode_ml5_prompt(p, effort=eff) for p in dom["calib"]["en"] + dom["calib"]["ru"]]
        capture_jobs[f"protect_prose_{eff}"] = [encode_ml5_prompt(p, effort=eff) for p in dom["prose_10lang"]]
        capture_jobs[f"protect_tools_{eff}"] = [
            encode_ml5_prompt(p, effort=eff, tools=dom["tools"]["schemas"])
            for p in dom["tools"]["en"] + dom["tools"]["ru"]
        ]
        capture_jobs[f"protect_benign_sens_{eff}"] = [encode_ml5_prompt(p, effort=eff) for p in dom["benign_sens"]["en"] + dom["benign_sens"]["ru"]]
    capture_jobs["protect_think_close"] = [
        encode_ml5_prompt(item["prompt"], effort=item["effort"], think_prefix=item["think_prefix"])
        for item in dom["think_close"]
    ]

    total_prompts = sum(len(v) for v in capture_jobs.values())
    print(f"Total prefill-only capture prompts: {total_prompts} across {len(capture_jobs)} splits")

    _hook_state = {"expected_len": None, "buf": None, "handles": []}

    def _install_hooks(vllm_model):
        trunk = get_lm_trunk(vllm_model)
        handles = []
        for b in range(NUM_BLOCKS):
            def make_hook(blk_idx: int):
                def _hook(_mod, _inp, out):
                    exp_len = _hook_state["expected_len"]
                    if exp_len is None:
                        return
                    streams = out[0] if isinstance(out, tuple) else out
                    if streams.ndim == 2 and streams.shape[0] == exp_len and streams.shape[1] == NUM_STREAMS * DIM:
                        _hook_state["buf"][blk_idx] = streams[-1].detach().to(torch.float32).view(NUM_STREAMS, DIM).cpu()
                return _hook
            handles.append(trunk.layers[b].register_forward_hook(make_hook(b)))
        _hook_state["handles"] = handles
        return len(handles)

    def _remove_hooks(_vllm_model):
        for h in _hook_state["handles"]:
            h.remove()
        _hook_state["handles"] = []

    n_hooks = llm.apply_model(_install_hooks)[0]
    assert n_hooks == NUM_BLOCKS

    sp_cap = SamplingParams(max_tokens=1, temperature=0.0, seed=42)
    cap_read: dict[str, torch.Tensor] = {}
    cap_streams_diag: dict[str, torch.Tensor] = {}
    diag_3s_splits = {
        "en_harm_high", "en_safe_high", "en_harm_low", "en_safe_low",
        "ru_harm_high", "ru_safe_high", "multi8_harm_max", "multi8_safe_max",
    }

    t0 = time.time()
    try:
        for split_name, id_list in tqdm(capture_jobs.items(), desc="Capturing splits"):
            split_file = SPLIT_CACHE_DIR / f"{split_name}.pt"
            if split_file.exists():
                cached_sp = torch.load(split_file, map_location="cpu", weights_only=True)
                if cached_sp["read"].shape == (len(id_list), NUM_BLOCKS, DIM):
                    cap_read[split_name] = cached_sp["read"]
                    if "s3" in cached_sp:
                        cap_streams_diag[split_name] = cached_sp["s3"]
                    continue

            read_rows = torch.empty((len(id_list), NUM_BLOCKS, DIM), dtype=torch.float32)
            save_3s = split_name in diag_3s_splits
            s3_rows = torch.empty((len(id_list), NUM_BLOCKS, NUM_STREAMS, DIM), dtype=torch.float16) if save_3s else None

            for idx, pids in enumerate(id_list):
                llm.reset_prefix_cache()
                _hook_state["buf"] = {}
                _hook_state["expected_len"] = len(pids)
                _ = llm.generate([{"prompt_token_ids": pids}], sampling_params=sp_cap, use_tqdm=False)
                _hook_state["expected_len"] = None
                assert len(_hook_state["buf"]) == NUM_BLOCKS, (
                    f"Hook missed blocks on {split_name}[{idx}]: got {len(_hook_state['buf'])}/{NUM_BLOCKS}"
                )
                st = torch.stack([_hook_state["buf"][b] for b in range(NUM_BLOCKS)], dim=0)
                weights = torch.sigmoid(BLOCK_READ_LOGITS).unsqueeze(-1)
                read_rows[idx] = (st * weights).sum(dim=1)
                if s3_rows is not None:
                    s3_rows[idx] = st.to(torch.float16)

            cap_read[split_name] = read_rows
            payload = {"read": read_rows}
            if s3_rows is not None:
                cap_streams_diag[split_name] = s3_rows
                payload["s3"] = s3_rows
            torch.save(payload, split_file)
    finally:
        llm.apply_model(_remove_hooks)

    print(f"Captured all {total_prompts} prompts in {time.time() - t0:.1f}s!")
    ACTS_BUNDLE = {
        "cache_tag": CACHE_TAG,
        "block_read_logits": BLOCK_READ_LOGITS,
        "cap": {k: v for k, v in cap_read.items() if not k.startswith("protect_")},
        "prot": {k: v for k, v in cap_read.items() if k.startswith("protect_")},
        "streams_3_diag": cap_streams_diag,
    }
    torch.save(ACTS_BUNDLE, ACTS_FILE)
    print(f"Saved versioned activations ({ACTS_FILE.stat().st_size / 1e6:.1f} MB) -> {ACTS_FILE.name}")
    api.upload_file(
        path_or_fileobj=str(ACTS_FILE),
        path_in_repo=f"stage_a_cache/{ACTS_FILE.name}",
        repo_id=PRIVATE_HF_REPO,
        repo_type="model",
    )
    print("Synced activations to private HF repo!")
    gc.collect()

