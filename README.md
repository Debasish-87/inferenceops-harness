# InferenceOps Harness (IOH)

Harness measure karta hai, aap decide karte ho. Client badalne par sirf `configs/<client>/` badalta hai.

**Status:** tests mock vLLM server par pass hote hain. Real GPU / real vLLM par abhi nahi chala.

## Setup

```bash
bash scripts/setup.sh          # us environment mein jahan vLLM hai
bash scripts/smoke_test.sh     # asli vLLM + model
```

Source checkout se `pip install -e .` hi supported hai (`recipes/` repo root se load hoti hai).

**Poora control guide: [control.md](control.md)** (workflow, saare flags, approve, rollback).

## Kisi bhi environment mein

```bash
ioh init --client acme --type sprint
ioh doctor --config configs/acme/engagement.yaml --env rented_gpu
ioh run --config configs/acme/engagement.yaml --env rented_gpu --stage baseline
```

Profiles: `local, kaggle, rented_gpu, cloud_vm, docker` (control.md section 12).

## Commands

```bash
ioh validate --config configs/<client>/engagement.yaml
ioh run      --config configs/<client>/engagement.yaml --stage baseline|trials|reliability|report|all
ioh verify   --evidence results/<client>/<engagement_id>
ioh redact   --in <file> --out <file> --config configs/<client>/engagement.yaml
ioh score-ab <trial>/blind_ab.csv <trial>/blind_ab_key.csv
ioh observe | synth | approve | capacity | export | flags    # control.md dekho
```

`--stage all`: audit/retainer = baseline + report; sprint = sab stages. Pehli baar stage-wise chalao.
Commands repo root se chalao (trace paths relative hain).

## Naya client

`configs/_template/<type>.yaml` ko `configs/<client>/engagement.yaml` mein copy karo, saath mein
`workload.jsonl` (`{"messages": [...]}` ya `{"prompt": "..."}`, optional `"workload": "<name>"`) aur
`golden_eval.jsonl` (`id, category, prompt, expected, match, long_output`).

## Baseline modes

| mode | Kya hota hai |
|---|---|
| `self` | Harness `baseline.config` se server start karta hai |
| `client` | Client endpoint par closed-loop, `max_client_concurrency` tak |
| `client_live` | Sirf open-loop, `max_rps` se upar kabhi nahi, `time_window_min` minute ke baad band |

Client modes mein written approval ke baad `allow_load_on_client_endpoint: true`. Client endpoint par
restart, overload ya trials kabhi nahi. `time_window_min` har run ka load limit hai, clock window nahi.

## Trials

- Offered load: `optimization.eval_rate_rps`, warna `0.9 x knee`. Us load par baseline pehle hi SLO pass kare
  to status `no_headroom` aata hai: rate knee se upar set karo.
- Accept: goodput gain > max(2 x run std, `min_gain_pct`) aur SLO, error rate, quality pass.
- Model / quantization / dtype change hamesha `pending_human_review`.
- Kernel recipe ko `optimization.kernel_profile` chahiye; time fraction 0.05 se kam ho to reject.

## Freeze aur evidence

Baseline ke baad SLO, baseline, workload, eval set, quality thresholds badle to naya `engagement_id`.
`ioh verify` edits pakadta hai; jo poora index dobara likh de, use nahi (signature nahi hai).

## Layout

`src/ioh/`: production, core, hardware, metrics, loadgen, adapters, quality, trials, reliability, cost, report.
Naya serving stack: `adapters/base.py` ka docstring padho.
