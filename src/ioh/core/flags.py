"""One registry of the vLLM flags the harness knows. Config, `ioh flags` and control.md use it.

risk: perf     = speed/memory only, the mechanical gate may accept it
      review   = can change model output: always needs a human (`ioh approve`)
      capacity = can change which requests are accepted or succeed: check client limits
Availability differs between vLLM versions, so every start is checked against `--help=all`."""
from typing import Any, Literal, Optional

# name: (type, group, risk, what it does, when to try it)
FLAGS: dict[str, tuple] = {
    "max_num_seqs": (int, "batching", "perf", "Max sequences running together", "queue builds up (raise) or preemptions (lower)"),
    "max_num_batched_tokens": (int, "batching", "perf", "Token budget per engine step", "higher for throughput/TTFT, lower for TPOT"),
    "long_prefill_token_threshold": (int, "batching", "perf", "Limits how much one long prompt takes per step", "long prompts stall other users"),
    "enable_chunked_prefill": (bool, "batching", "perf", "Split long prefills (always on for many models in new versions)", "prefill-heavy load"),
    "scheduling_policy": (Literal["fcfs", "priority"], "batching", "perf", "Request order", "client sends priorities"),
    "async_scheduling": (bool, "batching", "perf", "Overlap scheduling with GPU execution", "CPU gaps between steps in a profile"),
    "stream_interval": (int, "batching", "perf", "Tokens per streamed chunk", "very high concurrency, CPU busy streaming"),
    "max_num_queued_reqs": (int, "admission", "capacity", "Reject requests beyond this queue length", "protect latency under overload"),
    "max_num_queued_tokens": (int, "admission", "capacity", "Reject when queued tokens exceed this", "long-prompt overload"),
    "gpu_memory_utilization": (float, "memory", "perf", "GPU memory vLLM may use; meaning and default differ by version", "OOM (lower) or small KV cache (raise)"),
    "max_model_len": (int, "memory", "capacity", "Max prompt + output length", "cap to what the client really sends"),
    "kv_cache_memory_bytes": (int, "memory", "perf", "Pin the KV cache size in bytes", "startup estimate is wrong for this host"),
    "num_gpu_blocks_override": (int, "memory", "perf", "Force the number of KV blocks", "reproducing a preemption problem"),
    "block_size": (int, "memory", "perf", "KV cache block size", "rarely; prefix-cache granularity"),
    "cpu_offload_gb": (float, "memory", "perf", "Keep part of the weights in CPU RAM (slow)", "model does not fit otherwise"),
    "kv_offloading_size": (float, "memory", "perf", "CPU memory for offloaded KV cache (GB)", "long multi-turn chats, KV pressure"),
    "kv_offloading_backend": (str, "memory", "perf", "Which KV offloading connector", "with kv_offloading_size"),
    "enable_prefix_caching": (bool, "caching", "perf", "Reuse KV of repeated prefixes", "shared system prompt or RAG template"),
    "prefix_caching_hash_algo": (str, "caching", "perf", "Hash used by the prefix cache", "rarely"),
    "tensor_parallel_size": (int, "parallel", "perf", "Split each layer over N GPUs", "model or KV does not fit on one GPU"),
    "pipeline_parallel_size": (int, "parallel", "perf", "Split layers across GPUs/nodes", "very large models, slow interconnect"),
    "data_parallel_size": (int, "parallel", "perf", "N independent replicas in one server", "model fits on one GPU, need throughput"),
    "enable_expert_parallel": (bool, "parallel", "perf", "Spread MoE experts over GPUs", "MoE models on multi-GPU"),
    "distributed_executor_backend": (str, "parallel", "perf", "mp or ray", "multi-node"),
    "disable_custom_all_reduce": (bool, "parallel", "perf", "Use NCCL all-reduce", "multi-GPU hangs or crashes"),
    "dtype": (Literal["float16", "half", "bfloat16", "auto"], "precision", "review", "Weight precision", "T4 needs float16"),
    "quantization": (str, "precision", "review", "Quantization method of the checkpoint (awq, gptq, fp8...)", "after the FP16 baseline"),
    "kv_cache_dtype": (str, "precision", "review", "KV cache precision (fp8 needs newer GPUs)", "KV pressure on Ampere/Hopper or newer"),
    "load_format": (str, "precision", "perf", "How weights are loaded", "slow startup"),
    "revision": (str, "precision", "review", "Model repo revision", "pin the client's exact weights"),
    "tokenizer": (str, "precision", "review", "Tokenizer override", "custom tokenizer"),
    "hf_overrides": (dict, "precision", "review", "Override model config values", "only with a documented reason"),
    "speculative_config": (dict, "decoding", "review", "Speculative decoding (draft model or n-gram)", "high TPOT with spare memory, low-medium load"),
    "attention_backend": (str, "kernel", "perf", "Attention kernel implementation", "profile shows attention dominates"),
    "enforce_eager": (bool, "kernel", "perf", "Turn CUDA graphs off (slower decode)", "debugging or memory edge case"),
    "optimization_level": (int, "kernel", "perf", "Compile/graph optimization level 0-3", "trade startup time for speed"),
    "compilation_config": (dict, "kernel", "perf", "torch.compile settings", "advanced kernel work"),
    "max_cudagraph_capture_size": (int, "kernel", "perf", "Largest batch with a CUDA graph", "large batches falling back to eager"),
    "performance_mode": (str, "kernel", "perf", "Preset: balanced, interactivity or throughput", "quick first comparison"),
    "enable_lora": (bool, "lora", "review", "Serve LoRA adapters", "client uses adapters"),
    "max_loras": (int, "lora", "perf", "Adapters per batch", "many tenants"),
    "max_lora_rank": (int, "lora", "perf", "Largest adapter rank", "set to the real rank to save memory"),
    "profiler_config": (dict, "ops", "perf", "Enable vLLM's profiler endpoints", "`ioh kernel-profile` sets it"),
    "seed": (int, "ops", "perf", "Random seed", "reproducibility"),
    "max_logprobs": (int, "ops", "perf", "Cap for logprobs requests", "quality evaluation"),
    "trust_remote_code": (bool, "ops", "review", "Run model repo code", "only after reading that code"),
}
RESERVED = {"host", "port", "api_key", "model"}   # the harness controls these itself
REVIEW_FLAGS = {"model"} | {k for k, v in FLAGS.items() if v[2] == "review"}


CAPACITY_FLAGS = {k for k, v in FLAGS.items() if v[2] == "capacity"}


def cli_name(key: str) -> str:
    return "--" + key.replace("_", "-")


def markdown() -> str:
    rows = ["| Flag | Group | Risk | Kya karta hai | Kab try karein |", "|---|---|---|---|---|"]
    rows += [f"| `{cli_name(k)}` | {g} | {r} | {d} | {w} |" for k, (_, g, r, d, w) in FLAGS.items()]
    return "\n".join(rows)
