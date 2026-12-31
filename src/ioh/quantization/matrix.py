"""Which quantization methods vLLM runs on which NVIDIA generation.

Source: the hardware table in vLLM's quantization docs (stable, read Dec 2026). It changes between
versions: a "supported" row still has to pass the smoke test on the version you install.
FP8 W8A8 needs Ada or newer (not Ampere). AWQ and INT8 W8A8 need Turing or newer (not Volta)."""
import re

METHODS = {
    "gptq_int8": {"vllm_quantization_flag": "gptq", "hf_suffix": "-GPTQ-Int8", "bits": 8,
                  "quality_risk": "low", "speed_gain": "medium", "notes": "weight-only 8-bit"},
    "int8_w8a8": {"vllm_quantization_flag": "compressed-tensors", "hf_suffix": None, "bits": 8,
                  "quality_risk": "low", "speed_gain": "medium", "notes": "make it with llm-compressor"},
    "fp8": {"vllm_quantization_flag": "fp8", "hf_suffix": None, "bits": 8,
            "quality_risk": "low", "speed_gain": "high", "notes": "Ada/Hopper; can quantize at load"},
    "awq": {"vllm_quantization_flag": "awq", "hf_suffix": "-AWQ", "bits": 4,
            "quality_risk": "medium", "speed_gain": "high", "notes": "weight-only 4-bit"},
    "gptq_int4": {"vllm_quantization_flag": "gptq", "hf_suffix": "-GPTQ-Int4", "bits": 4,
                  "quality_risk": "medium", "speed_gain": "high", "notes": "weight-only 4-bit"},
}
BY_ARCH = {
    "volta": ["gptq_int8", "gptq_int4"],
    "turing": ["gptq_int8", "int8_w8a8", "awq", "gptq_int4"],
    "ampere": ["gptq_int8", "int8_w8a8", "awq", "gptq_int4"],
    "ada": ["fp8", "gptq_int8", "int8_w8a8", "awq", "gptq_int4"],
    "hopper": ["fp8", "gptq_int8", "int8_w8a8", "awq", "gptq_int4"],
}
HARDWARE_QUANT_MATRIX = {arch: [{"method": m, **METHODS[m]} for m in names] for arch, names in BY_ARCH.items()}

# first match wins
ARCH_PATTERNS = [
    ("volta", r"\bV100|TITAN V\b"),
    ("blackwell", r"\bB[123]00|\bGB[23]00|RTX (PRO )?[56]0\d0\b|RTX PRO \d000 Blackwell"),
    ("hopper", r"\bH[12]00|\bGH200"),
    ("ada", r"\bL4\b|\bL40|RTX 40\d0|Ada Generation"),
    ("turing", r"\bT4\b|RTX 20\d0|GTX 16\d0|Quadro RTX|TITAN RTX"),
    ("ampere", r"\bA(2|10|10G|16|30|40|100|800)\b|\bA100|RTX 30\d0|RTX A\d000"),
    ("pascal", r"\bP(4|40|100)\b|GTX 10\d0"),
]


def arch_of(gpu_name: str) -> str:
    return next((a for a, p in ARCH_PATTERNS if re.search(p, gpu_name, re.I)), "unknown")


def support(gpu_names: list[str]) -> list[dict]:
    """Ordered methods for these GPUs; with mixed GPUs only what every one supports.
    Unknown or missing hardware lists everything as "untested": never auto-selected."""
    arches = {arch_of(g) for g in gpu_names}
    if not arches or not arches <= set(BY_ARCH):
        return [{"method": m, **v, "status": "untested"} for m, v in METHODS.items()]
    names = [m for m in METHODS if all(m in BY_ARCH[a] for a in arches)]
    order = max((BY_ARCH[a] for a in arches), key=len)
    return [{"method": m, **METHODS[m], "status": "supported"} for m in order if m in names]


def supported_methods(gpu_names: list[str]) -> list[str]:
    return [x["method"] for x in support(gpu_names)]
