# control.md: poora system kaise control karna hai

Rule ek hi hai: **harness measure karta hai, aap decide karte ho.** Aap sirf `engagement.yaml`, do data files
aur CLI commands se control karte ho. `src/` client ke liye kabhi edit nahi hota.

> Status: har cheez mock vLLM server par tested hai. Real GPU aur real vLLM par abhi nahi chali.
> Pehle apne Kaggle/staging par `smoke_test.sh` chalao.

## 1. Teen environments

| Environment | Harness kya karta hai | Kya kabhi nahi karta |
|---|---|---|
| Production | `observe`: sirf `/metrics` par HTTP GET | Koi inference request, restart, config change |
| Staging | Server start/restart, load, trials, reliability | Production ko touch karna |
| Lab / Kaggle | Sab kuch, portfolio ke liye | Client claim (hardware alag hai) |

Trials ke liye harness ko **usi machine par** chalna hota hai jahan `vllm serve` chalega (wo process khud
start karta hai). Kubernetes deployment ko ye restart nahi karta. Aisi jagah staging GPU node par alag se
chalao aur result `export` se DevOps ko do.

`production.metrics_urls` sirf wahi URL daalo jo client ne likhit mein diye hon.

## 2. Client engagement, step by step

```bash
C=configs/acme/engagement.yaml
R=results/acme/2026-12-sprint          # <results_dir>/<client>/<engagement_id>
```

| Step | Kaam | Command | Aapka decision |
|---|---|---|---|
| 0 | Approval likhit mein, SLO tay karo | | SLO, budget, target traffic |
| 1 | Production profile (read-only, busy hour) | `ioh observe --config $C` | Bottleneck kya lagta hai |
| 2 | Us shape ka trace banao | `ioh synth --profile $R/observe/profile.json --out configs/acme/workload.jsonl` | Client logs mil sakein to wahi behtar |
| 3 | Client ke eval examples lo | `configs/acme/golden_eval.jsonl` | Quality ka matlab kya hai |
| 4 | Staging baseline | `ioh run --config $C --stage baseline` | Numbers production se milte hain? |
| 5 | Safe serving trials | `ioh run --config $C --stage trials` | `recipes_allowed` |
| 6 | Quantization / precision trial | wahi command, quantization recipe ke saath | Checkpoint ka naam |
| 7 | Blind A/B bharo, approve karo | `ioh approve ...` | Quality accept ya nahi |
| 8 | **Approved model par serving dobara tune** | `ioh run --config $C --stage trials` | Naye `recipes_allowed` |
| 9 | Final par reliability | `ioh run --config $C --stage reliability` | Soak kitna lamba |
| 10 | Capacity aur cost | `ioh capacity --config $C` | `cost.target_rps` |
| 11 | Report, export, verify | `ioh run --config $C --stage report`, `ioh export --config $C`, `ioh verify --evidence $R` | Deploy plan |

Step 1 ka `engagement_id` aur step 4 ka alag rakh sakte ho. `observe` ko trace file nahi chahiye.

### Client ke saath imaandari ke niyam

- **Baseline = client ka asli current setup**, vLLM defaults nahi. Unse deployment YAML / start command,
  server version aur GPU details lo aur `baseline.config` mein wahi likho. Trials staging par is config ki
  copy se compare hote hain, isliye staging hardware production jaisa hona chahiye.
- **SLO aur quality bar client tay karta hai**, baseline se pehle, likhit mein.
- **Saving ka vaada pehle se mat karo.** Sirf `capacity/results.json` ke measured number do, assumptions ke
  saath (target rps, utilisation, price). "Koi khaas headroom nahi mila" bhi valid result hai.
- `observe` GPU utilisation nahi naapta (wo vLLM `/metrics` mein nahi hai). Client ke GPU monitoring se lo.
- `recipes_allowed` mein **quantization sabse aakhir mein** rakho. Model approve karne par wahi trial ka
  config lagta hai; uske baad ke accepted changes usme shamil nahi hote, isliye phir se `trials` chalao.

## 3. Quantize ke baad serving optimization

Haan, order yahi hai:

1. FP16 baseline (quality reference hamesha yahi rehta hai).
2. Sasti, bina quality risk wali serving tuning.
3. Quantized checkpoint trial: quality gate, phir `pending_human_review`.
4. Approve:

```bash
# $R/trials/attempt_01/001_.../blind_ab.csv ka aakhri column bharo: A, B ya same
ioh approve --config $C --trial trials/attempt_01/001_quantization_int8_model --by "Aapka Naam"
```

5. `optimization.recipes_allowed` mein serving recipes likho aur `trials` dobara chalao. Ab trials
   **approved config se** start hote hain, aur quality ab bhi **original FP16** se compare hoti hai, taaki
   thoda-thoda quality loss jama na ho.

Quantization se KV cache ke liye memory badh sakti hai, isliye `max_num_seqs` aur
`max_num_batched_tokens` ke best values badal sakte hain. Baseline ke diagnosis ab purane hain, isliye
approval ke baad triggers check nahi hote: aapki `recipes_allowed` chalti hai.

Quantized checkpoint harness nahi banata. Client ya public ka ready checkpoint do
(`value_overrides.quantization_int8.model`), ya llm-compressor jaise tool se pehle banao.

Wapas jaana ho: `ioh approve --config $C --by "Naam" --revoke`. Long outputs eval set mein na hon to blind
sheet nahi banti; tab approval sirf automatic gate par tikta hai.

## 4. engagement.yaml controls

| Key | Control |
|---|---|
| `baseline.mode` | `self`, `client` (staging), `client_live` (`max_rps`, `time_window_min` zaroori) |
| `baseline.config` | Starting flags; neeche ki table ke naam, underscore ke saath |
| `baseline.config.extra_flags` | Table se bahar ka koi bhi vLLM flag, e.g. `{numa-bind: true}` |
| `baseline.reported` | Client ke claimed numbers, harness check karta hai |
| `slo`, `slo_by_workload` | Pass/fail limits; baseline ke baad frozen |
| `workload.*` | Trace, load levels, rates, request count, runs |
| `quality.*` | Eval set aur maximum allowed quality drop |
| `optimization.recipes_allowed` | Kaunse experiments chalein, isi order mein |
| `optimization.value_overrides` | Recipe ke values badlo: `{recipe: {lever: [values]}}` |
| `optimization.eval_rate_rps` | Trial load. Knee se upar rakho, warna `no_headroom` |
| `optimization.min_gain_pct` | Isse chhota gain reject |
| `optimization.max_total_trials`, `runs_per_trial` | GPU budget |
| `optimization.kernel_profile` | Kernel work ka gate |
| `reliability.*` | Overload multipliers, soak, bad input, restart |
| `timeboxes.*` | Hard time limits |
| `cost.gpu_hourly_usd`, `target_rps`, `target_utilisation` | Server count aur monthly cost (price per **server**) |
| `production.*` | Read-only observe |

## 5. Aapke chaar goals kahan control hote hain

| Goal | Control | Evidence |
|---|---|---|
| High performance | Trials accept sirf SLO ke andar goodput gain par | `trials/results.json` |
| Low cost | `ioh capacity`: kitne server, kitna USD/month | `capacity/results.json` |
| Accepted quality | `quality.*` gate + blind A/B + `approve` | `approvals/` |
| Reliability | overload, soak, bad input, cancel, restart | `reliability/results.json` |

Reliability results aapko padhne hain; harness inke aadhar par config ko khud reject nahi karta.

## 6. Recipes

| Recipe | Kab | Kya badalta hai |
|---|---|---|
| `queue_bottleneck` | Requests wait kar rahi hain | `max_num_seqs`, `max_num_batched_tokens` |
| `kv_cache_pressure` | KV cache bhara, preemption | memory aur concurrency flags |
| `prefill_heavy` | TTFT high, lambe prompts | prefill flags |
| `long_prefill_fairness` | Lamba prompt doosron ko rokta hai | `long_prefill_token_threshold` |
| `decode_slow` | TPOT high | batch flags |
| `prefix_reuse` | Same prefix baar baar | `enable_prefix_caching` |
| `multi_gpu_replicas` | 2+ GPU, model ek par fit | TP ki jagah replicas (`data_parallel_size`) |
| `speculative_ngram` | TPOT high, repetitive output | `speculative_config` (review) |
| `runtime_kernel` | TPOT high | `optimization_level`, CUDA graph size |
| `quantization_int8`, `quantization_int4` | Memory / cost | model checkpoint (review) |
| `kv_precision_fp8` | KV pressure, newer GPU | `kv_cache_dtype` (review, T4 par nahi) |
| `kernel_rmsnorm` | Profile ne op dikhaya | manual kaam ka gate |

Recipe values starting points hain, sahi jawab nahi. Har client ke liye `value_overrides` se badlo.

## 7. Kernel optimization

Harness kernel code nahi likhta. Order:

1. Pehle model, serving flags aur `runtime_kernel` recipe.
2. Staging par profiler chalao (PyTorch profiler ya NVIDIA Nsight). Dekho kis op mein kitna time hai.
3. `optimization.kernel_profile: {time_fraction: 0.12, speedup: 1.8, profile_file: configs/acme/profile.txt}`
4. Fraction 0.05 se kam ho to reject. Warna Amdahl se maximum end-to-end speedup milta hai.
5. Kernel badalne ke baad naye `engagement_id` mein baseline aur quality dobara measure karo.

## 8. Status ka matlab

| Status | Matlab | Aap kya karo |
|---|---|---|
| `accepted` | Gates pass, weights/output same | Evidence dekho; agla round isse shuru karna ho to `approve` |
| `rejected` | Gain noise mein ya SLO/quality fail | `trials/rejection_log.md` |
| `pending_human_review` | Output badal sakta hai | Blind A/B, phir `approve` |
| `no_headroom` | Load bahut halka | `eval_rate_rps` badhao |
| `failed` | Server start nahi hua ya flag unsupported | Server log padho |
| `skipped`, `not_run` | Trigger nahi / limit | Config check karo |

## 9. Safety aur data

- API key sirf env var mein; config mein uska naam (`serving.api_key_env`, `production.auth_env`).
- `configs/<client>/` aur `results/` git mein nahi jaate. Public repo mein client data kabhi mat daalo.
- Share karne se pehle `ioh redact --in file --out copy --config $C`, phir khud padho.
- `ioh export` sirf files banata hai (`serve.sh`, `rollback.sh`, `k8s-args.yaml`). Deploy client karta hai:
  staging, phir chhota canary traffic, `observe` se compare, phir poora rollout.

## 10. Is system mein kya nahi hai

Autoscaling, multi-node router, disaggregated prefill/decode, canary automation, managed TGI/SGLang,
quantized checkpoint banana, custom kernels, retainer ke month-over-month comparison. Client maange to
inhe alag scope aur alag price par lo.

`observe` ki seema: percentiles histogram buckets se estimate hote hain; TPOT ki jagah inter-token latency
use hoti hai; prompt ka text nahi milta. `synth` token lengths (approx, 1 word ~ 1 token) aur prefix hit
rate copy karta hai, asli content nahi.

## 11. Saare flags

`ioh flags` list dikhata hai. `ioh flags --config $C` batata hai **aapke installed vLLM** mein kaunsa hai.
Har server start se pehle unsupported flag par ruk jaata hai (jab `vllm serve --help=all` padha ja sake).
Risk: `perf` = speed/memory, `review` = output badal sakta hai, `capacity` = requests reject/fail ho sakti hain.

| Flag | Group | Risk | Kya karta hai | Kab try karein |
|---|---|---|---|---|
| `--max-num-seqs` | batching | perf | Max sequences running together | queue builds up (raise) or preemptions (lower) |
| `--max-num-batched-tokens` | batching | perf | Token budget per engine step | higher for throughput/TTFT, lower for TPOT |
| `--long-prefill-token-threshold` | batching | perf | Limits how much one long prompt takes per step | long prompts stall other users |
| `--enable-chunked-prefill` | batching | perf | Split long prefills (always on for many models in new versions) | prefill-heavy load |
| `--scheduling-policy` | batching | perf | Request order | client sends priorities |
| `--async-scheduling` | batching | perf | Overlap scheduling with GPU execution | CPU gaps between steps in a profile |
| `--stream-interval` | batching | perf | Tokens per streamed chunk | very high concurrency, CPU busy streaming |
| `--max-num-queued-reqs` | admission | capacity | Reject requests beyond this queue length | protect latency under overload |
| `--max-num-queued-tokens` | admission | capacity | Reject when queued tokens exceed this | long-prompt overload |
| `--gpu-memory-utilization` | memory | perf | GPU memory vLLM may use; meaning and default differ by version | OOM (lower) or small KV cache (raise) |
| `--max-model-len` | memory | capacity | Max prompt + output length | cap to what the client really sends |
| `--kv-cache-memory-bytes` | memory | perf | Pin the KV cache size in bytes | startup estimate is wrong for this host |
| `--num-gpu-blocks-override` | memory | perf | Force the number of KV blocks | reproducing a preemption problem |
| `--block-size` | memory | perf | KV cache block size | rarely; prefix-cache granularity |
| `--cpu-offload-gb` | memory | perf | Keep part of the weights in CPU RAM (slow) | model does not fit otherwise |
| `--kv-offloading-size` | memory | perf | CPU memory for offloaded KV cache (GB) | long multi-turn chats, KV pressure |
| `--kv-offloading-backend` | memory | perf | Which KV offloading connector | with kv_offloading_size |
| `--enable-prefix-caching` | caching | perf | Reuse KV of repeated prefixes | shared system prompt or RAG template |
| `--prefix-caching-hash-algo` | caching | perf | Hash used by the prefix cache | rarely |
| `--tensor-parallel-size` | parallel | perf | Split each layer over N GPUs | model or KV does not fit on one GPU |
| `--pipeline-parallel-size` | parallel | perf | Split layers across GPUs/nodes | very large models, slow interconnect |
| `--data-parallel-size` | parallel | perf | N independent replicas in one server | model fits on one GPU, need throughput |
| `--enable-expert-parallel` | parallel | perf | Spread MoE experts over GPUs | MoE models on multi-GPU |
| `--distributed-executor-backend` | parallel | perf | mp or ray | multi-node |
| `--disable-custom-all-reduce` | parallel | perf | Use NCCL all-reduce | multi-GPU hangs or crashes |
| `--dtype` | precision | review | Weight precision | T4 needs float16 |
| `--quantization` | precision | review | Quantization method of the checkpoint (awq, gptq, fp8...) | after the FP16 baseline |
| `--kv-cache-dtype` | precision | review | KV cache precision (fp8 needs newer GPUs) | KV pressure on Ampere/Hopper or newer |
| `--load-format` | precision | perf | How weights are loaded | slow startup |
| `--revision` | precision | review | Model repo revision | pin the client's exact weights |
| `--tokenizer` | precision | review | Tokenizer override | custom tokenizer |
| `--hf-overrides` | precision | review | Override model config values | only with a documented reason |
| `--speculative-config` | decoding | review | Speculative decoding (draft model or n-gram) | high TPOT with spare memory, low-medium load |
| `--attention-backend` | kernel | perf | Attention kernel implementation | profile shows attention dominates |
| `--enforce-eager` | kernel | perf | Turn CUDA graphs off (slower decode) | debugging or memory edge case |
| `--optimization-level` | kernel | perf | Compile/graph optimization level 0-3 | trade startup time for speed |
| `--compilation-config` | kernel | perf | torch.compile settings | advanced kernel work |
| `--max-cudagraph-capture-size` | kernel | perf | Largest batch with a CUDA graph | large batches falling back to eager |
| `--performance-mode` | kernel | perf | Preset: balanced, interactivity or throughput | quick first comparison |
| `--enable-lora` | lora | review | Serve LoRA adapters | client uses adapters |
| `--max-loras` | lora | perf | Adapters per batch | many tenants |
| `--max-lora-rank` | lora | perf | Largest adapter rank | set to the real rank to save memory |
| `--seed` | ops | perf | Random seed | reproducibility |
| `--max-logprobs` | ops | perf | Cap for logprobs requests | quality evaluation |
| `--trust-remote-code` | ops | review | Run model repo code | only after reading that code |
