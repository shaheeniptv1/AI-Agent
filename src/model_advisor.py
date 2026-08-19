"""Model advisor: hardware-aware quantization recommendations, task-based
auto-model selection, and simple/complex task routing.

Everything in this module works without a GPU toolchain: RAM is read via the
Windows GlobalMemoryStatusEx API (with a psutil fallback), GPU memory via
``nvidia-smi`` when an NVIDIA driver is present, and otherwise the functions
fall back to sensible CPU-only defaults so the app never fails at startup.
"""

from __future__ import annotations

import ctypes
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

# Bytes per parameter for common llama.cpp quantizations (approx, incl. ~0.1
# overhead for the non-quantized parts of the graph and KV cache headroom).
QUANT_INFO: dict[str, dict[str, Any]] = {
    "Q2_K": {"bytes_per_param": 0.35, "desc": "Maximum compression, lowest quality"},
    "Q3_K_M": {"bytes_per_param": 0.40, "desc": "Small and usable for modest hardware"},
    "Q4_K_M": {"bytes_per_param": 0.55, "desc": "Best quality/size balance (default)"},
    "Q5_K_M": {"bytes_per_param": 0.65, "desc": "Higher quality, needs more RAM"},
    "Q6_K": {"bytes_per_param": 0.75, "desc": "Near-lossless for most use"},
    "Q8_0": {"bytes_per_param": 1.00, "desc": "Essentially full precision"},
}

# Ordered by quality (index 0 = lowest quality).
QUANT_ORDER = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]

_QUANT_RE = re.compile(
    r"(Q\d+(?:_[A-Z0-9]+)*)",
    re.IGNORECASE,
)

# Very-low-bit quantizations that are extremely lossy and slow on CPU
# (1-bit/ternary, IQ1/IQ2/IQ3, and the Q2/Q3 families).
_LOW_BIT_RE = re.compile(
    r"\b(TQ1_0|TQ2_0|IQ1_[SM]|IQ2_[A-Z0-9]+|IQ3_[A-Z0-9]+|Q[123](?:_[A-Z0-9]+)*)\b",
    re.IGNORECASE,
)

# Bytes per parameter for the low-bit quants not covered by QUANT_INFO
# (approximate, from llama.cpp documentation).
_QUANT_BPP: dict[str, float] = {
    "TQ1_0": 0.14,
    "TQ2_0": 0.28,
    "IQ1_S": 0.20,
    "IQ1_M": 0.22,
    "IQ2_XXS": 0.26,
    "IQ2_XS": 0.29,
    "IQ2_S": 0.31,
    "IQ2_M": 0.34,
    "Q1_0": 0.14,
    "Q2_K_S": 0.34,
    "Q2_K": 0.37,
    "Q2_K_M": 0.37,
    "Q2_K_L": 0.38,
    "IQ3_XXS": 0.38,
    "IQ3_XS": 0.41,
    "IQ3_S": 0.44,
    "IQ3_M": 0.47,
    "Q3_K_S": 0.43,
    "Q3_K": 0.43,
    "Q3_K_M": 0.48,
    "Q3_K_L": 0.52,
}

_CODE_HINTS = [
    "code",
    "function",
    "class",
    "refactor",
    "implement",
    "debug",
    "write a",
    "create a",
    "fix",
    "test",
    "compile",
    "module",
    "import",
    "api",
    "script",
    "file",
    "bug",
]
_REASON_HINTS = [
    "why",
    "explain",
    "reason",
    "compare",
    "analyze",
    "pros and cons",
    "trade-off",
    "how does",
    "what is the best",
]
_COMPLEXITY_MARKERS = [
    "write",
    "create",
    "refactor",
    "implement",
    "test",
    "debug",
    "fix",
    "analyze",
    "run",
    "change",
    "add",
    "build",
    "migrate",
    "review",
    "document",
]


@dataclass
class HardwareInfo:
    ram_gb: Optional[float] = None
    gpu_name: str = ""
    vram_gb: Optional[float] = None

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpu_name)


def detect_ram_gb() -> Optional[float]:
    """Total physical RAM in GB, or None when it cannot be determined."""
    if ctypes.windll is not None:  # Windows
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):  # noqa: N801
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024**3), 1)
        except Exception:
            pass
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        return None


def detect_gpu() -> dict[str, Any] | None:
    """GPU name/VRAM via nvidia-smi, or None when unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        lines = [ln.strip() for ln in result.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            return None
        parts = [p.strip() for p in lines[0].split(",")]
        if len(parts) < 2:
            return None
        name, mem_mb, driver = parts[0], parts[1], parts[2] if len(parts) > 2 else ""
        return {
            "name": name,
            "vram_gb": round(int(mem_mb) / 1024, 1),
            "driver": driver,
        }
    except Exception:
        return None


def detect_hardware() -> HardwareInfo:
    gpu = detect_gpu()
    return HardwareInfo(
        ram_gb=detect_ram_gb(),
        gpu_name=(gpu or {}).get("name", ""),
        vram_gb=(gpu or {}).get("vram_gb"),
    )


def estimate_size_gb(param_billions: float, quant: str) -> float:
    """Approximate model file size in GB for a parameter count and quant."""
    bpp = QUANT_INFO.get(quant, QUANT_INFO["Q4_K_M"])["bytes_per_param"]
    return round(param_billions * bpp + 0.5, 2)


def recommend_quantization(
    ram_gb: Optional[float],
    vram_gb: Optional[float],
    param_billions: float,
) -> dict[str, Any]:
    """Recommend a quantization that fits available memory, best quality first."""
    # Only ~55% of RAM is treated as usable for the weights so the OS, the
    # Python process, and inference runtime overhead always have headroom.
    budget = (ram_gb or 0.0) * 0.55
    if vram_gb:
        budget = max(budget, vram_gb)
    fitting = [
        q
        for q in QUANT_ORDER
        if estimate_size_gb(param_billions, q) <= budget
    ]
    if not fitting:
        return {
            "recommended": None,
            "fitting": [],
            "reason": (
                f"{param_billions:g}B model needs more memory than detected "
                f"(~{budget:.1f} GB budget). Consider a smaller model or more RAM/VRAM."
            ),
        }
    recommended = fitting[-1]
    size = estimate_size_gb(param_billions, recommended)
    return {
        "recommended": recommended,
        "fitting": fitting,
        "size_gb": size,
        "reason": (
            f"{recommended} (~{size:.1f} GB) fits the ~{budget:.1f} GB memory "
            f"budget with room for context. {QUANT_INFO[recommended]['desc']}."
        ),
    }


def recommend_gpu_layers(
    vram_gb: Optional[float],
    model_size_gb: float,
    total_layers: int,
) -> int:
    """How many layers fit in VRAM (-1 = all layers, llama-cpp convention)."""
    if not vram_gb or total_layers <= 0:
        return 0
    per_layer = model_size_gb / total_layers
    if per_layer <= 0:
        return 0
    layers = int(vram_gb / per_layer)
    return min(layers, total_layers) if layers < total_layers else -1


def recommend_gpu_layers_for_path(
    model_path: str | Path,
    vram_gb: Optional[float],
    size_gb: Optional[float] = None,
) -> dict[str, Any]:
    """Recommended GPU layers for a GGUF file, from its real size and layers.

    Reads the GGUF header for the layer count (per-layer size depends on the
    quantization, so it is derived from the actual file size) and sizes the
    offload against ``vram_gb``. ``size_gb`` overrides the file size for
    callers that already know it. Returns ``{"ok": bool, "layers": int,
    "total_layers": int, "model_size_gb": float, "vram_gb": float|None,
    "reason": str}``; ``layers`` is -1 when everything fits (llama-cpp's
    ``n_gpu_layers=-1`` convention).
    """
    from src.gguf_meta import read_gguf_info  # local import: avoids cycles

    path = Path(model_path)
    if size_gb is None:
        try:
            size_gb = path.stat().st_size / (1024**3)
        except OSError:
            size_gb = 0.0
    try:
        info = read_gguf_info(path)
        total_layers = int(getattr(info, "layers", 0) or 0)
    except Exception:
        total_layers = 0
    if total_layers <= 0 or size_gb <= 0:
        return {
            "ok": False,
            "layers": 0,
            "total_layers": total_layers,
            "model_size_gb": round(size_gb, 2),
            "vram_gb": vram_gb,
            "reason": (
                "Could not read the layer count from the model file."
                if total_layers <= 0
                else "Could not read the model file size."
            ),
        }
    layers = recommend_gpu_layers(vram_gb, size_gb, total_layers)
    if not vram_gb:
        reason = "no NVIDIA GPU detected — run on CPU"
    elif layers == -1:
        reason = (
            f"all {total_layers} layers fit in your {vram_gb:g} GB VRAM"
        )
    elif layers == 0:
        reason = (
            f"the ~{size_gb:.1f} GB model does not fit in your "
            f"{vram_gb:g} GB VRAM — run on CPU"
        )
    else:
        reason = (
            f"~{layers} of {total_layers} layers fit in your {vram_gb:g} GB VRAM"
        )
    return {
        "ok": True,
        "layers": layers,
        "total_layers": total_layers,
        "model_size_gb": round(size_gb, 2),
        "vram_gb": vram_gb,
        "reason": reason,
    }


def quant_from_filename(name: str) -> Optional[str]:
    match = _QUANT_RE.search(name)
    return match.group(1) if match else None


def parse_param_billions(name: str) -> Optional[float]:
    """Extract the parameter count from a model filename like 'llama-7b' -> 7.0."""
    match = re.search(r"\b(\d+(?:\.\d+)?)[bB]\b", name)
    if not match:
        return None
    return float(match.group(1))


def _estimated_size_gb(name: str) -> Optional[float]:
    """Approximate model weight size in GB from the filename alone.

    Uses the quantization's bytes-per-parameter when known, else defaults to
    Q4_K_M, and adds a little headroom for the KV cache. Returns None when the
    parameter count cannot be read from the name.
    """
    params = parse_param_billions(name)
    if params is None:
        return None
    quant = quant_from_filename(name)
    bpp = None
    if quant:
        bpp = _QUANT_BPP.get(quant.upper()) or QUANT_INFO.get(
            quant.upper(), {}
        ).get("bytes_per_param")
    if bpp is None:
        bpp = QUANT_INFO["Q4_K_M"]["bytes_per_param"]
    return round(params * bpp + 0.2, 2)


def assess_speed_risk(
    name: str,
    hardware: Optional[HardwareInfo] = None,
) -> dict[str, Any]:
    """Judge whether a GGUF model is likely to be impractically slow.

    Checks two signals: very-low-bit quantizations (1-bit/ternary and the
    Q2/Q3 families) and models whose weights cannot mostly fit in the GPU's
    VRAM (or in RAM at all). Returns ``{"risk": "high"|"medium"|None,
    "reason": str}``; ``risk`` is None when the model looks fine.
    """
    if hardware is None:
        hardware = detect_hardware()
    reasons: list[str] = []
    risk: Optional[str] = None

    low = _LOW_BIT_RE.search(name)
    if low:
        risk = "high"
        reasons.append(
            f"{low.group(1).upper()} is an extremely low-bit quantization — quality "
            f"is poor and it runs slowly on CPU. Prefer Q4_K_M or higher."
        )

    size_gb = _estimated_size_gb(name)
    if size_gb is not None:
        budget = (hardware.ram_gb or 0.0) * 0.55
        if budget and size_gb > budget:
            risk = "high"
            reasons.append(
                f"the ~{size_gb:.1f} GB model does not fit in your ~{budget:.1f} GB "
                f"usable RAM"
            )
        vram = hardware.vram_gb
        if vram:
            fraction = vram / size_gb
            gpu_text = f" {hardware.gpu_name}" if hardware.gpu_name else ""
            if fraction < 0.4:
                risk = "high"
                reasons.append(
                    f"the ~{size_gb:.1f} GB model mostly runs on CPU — your "
                    f"{vram:g} GB{gpu_text} GPU holds only a small fraction"
                )
            elif fraction < 0.75:
                if risk is None:
                    risk = "medium"
                reasons.append(
                    f"only part of the ~{size_gb:.1f} GB model fits in your "
                    f"{vram:g} GB{gpu_text} GPU, so some layers run on CPU"
                )
        elif not hardware.has_gpu:
            params = parse_param_billions(name)
            if params and params >= 13:
                risk = "high"
                reasons.append(
                    f"no GPU detected — a {params:g}B model runs entirely on CPU"
                )
            elif params and params >= 8:
                if risk is None:
                    risk = "medium"
                reasons.append(
                    f"no GPU detected — a {params:g}B model runs entirely on CPU"
                )

    if risk is None:
        return {"risk": None, "reason": ""}
    return {"risk": risk, "reason": " ".join(reasons)}


def detect_task_type(prompt: str) -> str:
    """Classify a prompt as 'code', 'reasoning', 'chat', or 'general'."""
    text = prompt.lower()
    code_hits = sum(1 for hint in _CODE_HINTS if hint in text)
    reason_hits = sum(1 for hint in _REASON_HINTS if hint in text)
    if code_hits >= 2 and code_hits >= reason_hits:
        return "code"
    if reason_hits >= 2:
        return "reasoning"
    if len(text) < 160:
        return "chat"
    return "general"


def classify_complexity(prompt: str, threshold: int = 300) -> bool:
    """True when a prompt looks complex enough to need the larger model."""
    text = prompt.lower()
    word_count = len(text.split())
    if word_count >= threshold:
        return True
    if len(text) > 600:
        return True
    hits = sum(1 for marker in _COMPLEXITY_MARKERS if marker in text)
    return hits >= 3


def decide_model(
    prompt: str,
    small_model_path: str,
    large_model_path: str,
    threshold: int = 300,
) -> str:
    """Route a prompt to the small or large model by complexity."""
    return (
        large_model_path
        if classify_complexity(prompt, threshold)
        else small_model_path
    )


def list_available_models(models_dir: str | Path) -> list[dict[str, Any]]:
    """Enumerate .gguf models in a folder with size/params/quant metadata."""
    directory = Path(models_dir)
    models: list[dict[str, Any]] = []
    if not directory.exists():
        return models
    for path in sorted(directory.rglob("*.gguf")):
        try:
            size_mb = round(path.stat().st_size / 1048576, 1)
        except OSError:
            size_mb = 0.0
        models.append(
            {
                "path": str(path.resolve()),
                "name": path.name,
                "size_mb": size_mb,
                "params_b": parse_param_billions(path.name),
                "quant": quant_from_filename(path.name),
            }
        )
    return models


def _quality_by_path(history: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Latest quality score per model path from a benchmark history."""
    scores: dict[str, float] = {}
    for entry in history or ():
        path = entry.get("model_path", "")
        score = (entry.get("quality") or {}).get("score")
        if path and isinstance(score, (int, float)):
            scores[path] = float(score)
    return scores


def score_model(
    model: dict[str, Any],
    task_type: str,
    quality: Optional[float] = None,
) -> float:
    """0-100 score: quality from benchmarks when known, else size heuristic."""
    if quality is not None:
        base = max(0.0, min(100.0, quality))
    else:
        params = model.get("params_b") or 3.0
        base = max(0.0, min(100.0, 40 + 18 * math.log2(params)))
    size_mb = model.get("size_mb") or 0.0
    speed = max(0.0, min(100.0, 100 - size_mb / 1024 * 2))
    if task_type == "chat":
        return round(base * 0.4 + speed * 0.6, 1)
    if task_type == "reasoning":
        return round(base * 0.8 + speed * 0.2, 1)
    return round(base * 0.7 + speed * 0.3, 1)


def pick_best_model(
    prompt: str,
    models: Iterable[dict[str, Any]],
    history: Iterable[dict[str, Any]] | None = None,
    task_type: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Pick the best-fitting model for a prompt from available ones."""
    model_list = list(models)
    if not model_list:
        return None
    task = task_type or detect_task_type(prompt)
    scores = _quality_by_path(history or ())
    ranked = sorted(
        model_list,
        key=lambda m: score_model(m, task, scores.get(m["path"])),
        reverse=True,
    )
    best = ranked[0]
    return {**best, "score": score_model(best, task, scores.get(best["path"])), "task": task}
