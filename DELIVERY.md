# Delivery: IOH 0.4.0

A config-driven harness that measures vLLM serving, tries one change at a time, gates it on goodput and
quality, and writes hashed evidence. Base: repo A (`ioh`). Tested only against a mock server.

**Merged from repo B:** typed `ServerConfig`; client-number reproduction check; live-system rate and time
limits; `redact`; audit/sprint/retainer templates. (B's recipe-path bug does not apply.)

**Fixed:** model swap stuck on the candidate model; dead engine reported healthy; baseline/quality
thresholds changeable under one ID; 1.1 x peak trial load; weight changes via flags skipping human review;
stale version pins between stages; timeboxes that only checked after the fact.
Chat workloads, API keys and all-failed baselines already worked in A; they now have tests.

**Added in 0.3.0:** flag registry checked against the installed vLLM, plus `extra_flags`; read-only production
`observe` and `synth`; `approve` then re-tune on the approved model; `capacity` (servers and monthly cost);
`export` with rollback; five more recipes; `control.md` (the operating guide).

**0.3.1:** fixed a trials crash when `baseline.config.extra_flags` was used; `ioh.__version__` now matches
the package; `control.md` has rules for client claims.

**0.4.0:** nested per-run metrics; hardware-aware quantization (`quantize-prepare`, `quantize-evaluate`, flag
conflict check, JSON/refusal/critical-category gates); flag bundles (`serving-plan`, `trials-summary`), six
recipes, `kernel-profile`; environment profiles, `doctor`, `init`, `status`, `remote_run.sh`.

Behaviour changes: trials that change admission limits or `max_model_len` now need `approve`; trials stop if the
GPU type differs from the baseline's; use a new `engagement_id` for results created by 0.3.x.

Not verified on real hardware: profiler capture, docker profile, remote script, quantization on any GPU.

## Quick start

```bash
bash scripts/setup.sh
bash scripts/smoke_test.sh
ioh run --config configs/<client>/engagement.yaml --stage baseline
```

## Where this differs from the request

- Trial load defaults to 0.9 x knee as asked, but at that load there is usually nothing to gain, so trials
  stop with `no_headroom`. Set `eval_rate_rps` above the knee.
- API key: kept `serving.api_key_env`. A literal `api_key` would be copied into evidence config snapshots.
- `dtype` allows float16/half/bfloat16/auto (int8/int4 are `model.precision` / `quantization`).
  On a T4 only float16/half start.
- Misaligned `prompt_logprobs` uses an explicit check (not `assert`): item skipped, and the gate fails
  if too few items are comparable.
- `requirements.lock` has no vLLM/torch/CUDA: no GPU here. `run_engagement.sh` writes
  `requirements.gpu.lock` after a successful run.
- Report is now `reports/executive.md`, `technical.md`, `comparison.md` (+ SVG), not `report.md`.
  Use a new `engagement_id`; 0.1 results are not compatible.

## Known limitations

- Never run on a real GPU or real vLLM. T4, CUDA and version compatibility are unverified.
- TGI is a stub that raises; no SGLang adapter; no retainer trend/regression comparison.
- The vLLM `--num-warmups` check only warns; the harness uses its own warmup.
- Example workload and golden set are tiny placeholders: not evidence for any client claim.
- `redact` is pattern-based; review its output. Redacted copies no longer pass `verify`.
- A timebox cuts load and quality requests; a partial load run is discarded.

## Next: 2 hours on Kaggle 2 x T4

GPU T4 x2 and Internet on. One terminal (or one `%%bash` cell that activates the venv each time).

1. (10 min) Unzip into `/kaggle/working`, then:
   `pip install uv && uv venv /kaggle/working/venv --python 3.12 && source /kaggle/working/venv/bin/activate`
2. (20 min) `uv pip install pip vllm` and `vllm --version`. Note the version and driver (`nvidia-smi`).
   If it fails on CUDA/driver, try an older vLLM and pin whichever works.
3. (10 min) `cd /kaggle/working/inferenceops-harness-final && bash scripts/setup.sh`
   Expect all tests to pass.
4. (20 min) `hf download Qwen/Qwen2.5-7B-Instruct`
5. (15 min) `bash scripts/smoke_test.sh` must print `SMOKE TEST PASSED`; server signals must not be `NONE`.
   On failure read `results/example_client/smoke/environment/server_*.log` (OOM: lower
   `gpu_memory_utilization` or `max_num_seqs`).
6. (30 min) Small first baseline:

```bash
python - <<'PY'
import os, yaml
d = yaml.safe_load(open("configs/example_client/engagement.yaml"))
d["engagement_id"] = "first-run"
d["workload"].update(concurrency_levels=[1, 4, 8], rates_rps=[0.5, 1, 2], num_requests=50, runs=1)
d["timeboxes"] = {"baseline_hours": 0.5}
os.makedirs("configs/first_run", exist_ok=True)
yaml.safe_dump(d, open("configs/first_run/engagement.yaml", "w"))
PY
bash scripts/run_engagement.sh configs/first_run/engagement.yaml --stage baseline
ioh run --config configs/first_run/engagement.yaml --stage report
ioh verify --evidence results/example_client/first-run
```

7. (10 min) Check `failed` is 0 in `baseline/summary.json`, read `reports/technical.md`, save `results/`
   (Kaggle sessions are not persistent).
