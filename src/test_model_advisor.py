import pytest

from src.model_advisor import (
    QUANT_ORDER,
    HardwareInfo,
    assess_speed_risk,
    classify_complexity,
    decide_model,
    detect_task_type,
    estimate_size_gb,
    parse_param_billions,
    pick_best_model,
    quant_from_filename,
    recommend_gpu_layers,
    recommend_gpu_layers_for_path,
    recommend_quantization,
    score_model,
)
from src.test_gguf_meta import write_gguf


def test_estimate_size_gb_scales_with_quant():
    assert estimate_size_gb(7, "Q2_K") < estimate_size_gb(7, "Q8_0")
    assert estimate_size_gb(7, "Q4_K_M") == pytest.approx(7 * 0.55 + 0.5)


def test_quant_from_filename():
    assert quant_from_filename("llama-2-7b.Q4_K_M.gguf") == "Q4_K_M"
    assert quant_from_filename("tiny.q8_0.gguf") == "q8_0"
    assert quant_from_filename("no-quant.gguf") is None


def test_parse_param_billions():
    assert parse_param_billions("llama-2-7b-chat.gguf") == 7.0
    assert parse_param_billions("70B-qwen.gguf") == 70.0
    assert parse_param_billions("no-such-model.gguf") is None


def test_recommend_quantization_fits_best_quality():
    result = recommend_quantization(16, None, 7)
    assert result["recommended"] == "Q8_0"
    assert result["fitting"][-1] == result["recommended"]
    assert "fits" in result["reason"]


def test_recommend_quantization_small_ram():
    result = recommend_quantization(6, None, 7)
    assert result["recommended"] == "Q3_K_M"
    assert "Q4_K_M" not in result["fitting"]


def test_recommend_quantization_uses_vram_when_larger():
    cpu = recommend_quantization(8, None, 7)["recommended"]
    gpu = recommend_quantization(8, 24, 7)["recommended"]
    assert QUANT_ORDER.index(gpu) > QUANT_ORDER.index(cpu)


def test_recommend_quantization_too_large():
    result = recommend_quantization(8, None, 70)
    assert result["recommended"] is None
    assert result["fitting"] == []


def test_recommend_gpu_layers():
    assert recommend_gpu_layers(None, 5, 32) == 0
    assert recommend_gpu_layers(10, 4, 32) == -1  # everything fits
    assert recommend_gpu_layers(4, 8, 32) == 16


def test_detect_task_type():
    assert detect_task_type("refactor this function and write a test") == "code"
    assert detect_task_type("why is the sky blue, explain please") == "reasoning"
    assert detect_task_type("hi") == "chat"
    assert detect_task_type("hello there how are you doing today") == "chat"


def test_classify_complexity():
    assert not classify_complexity("summarize this", 300)
    assert classify_complexity("word " * 300, 300)
    assert classify_complexity(
        "please write a new function, add tests for it, then refactor the module"
    )


def test_decide_model_routing():
    assert decide_model("hi there", "small.gguf", "large.gguf", 300) == "small.gguf"
    assert decide_model("word " * 400, "small.gguf", "large.gguf", 300) == "large.gguf"


def test_score_model_prefers_bigger_for_code():
    small = {"name": "llama-3b.gguf", "size_mb": 2048, "params_b": 3}
    big = {"name": "llama-13b.gguf", "size_mb": 8192, "params_b": 13}
    assert score_model(big, "code") > score_model(small, "code")


def test_score_model_uses_known_quality():
    small = {"name": "llama-3b.gguf", "size_mb": 2048, "params_b": 3}
    assert score_model(small, "code", quality=90) > score_model(small, "code", quality=30)


def test_pick_best_model_respects_benchmark_history():
    models = [
        {"name": "llama-3b.gguf", "path": "/m/small.gguf", "size_mb": 2048, "params_b": 3},
        {"name": "llama-13b.gguf", "path": "/m/big.gguf", "size_mb": 8192, "params_b": 13},
    ]
    history = [
        {
            "model_path": "/m/small.gguf",
            "quality": {"score": 95},
        },
        {
            "model_path": "/m/big.gguf",
            "quality": {"score": 40},
        },
    ]
    best = pick_best_model("write a parser function and add tests for it", models, history)
    assert best["path"] == "/m/small.gguf"
    assert best["task"] == "code"


def test_pick_best_model_empty():
    assert pick_best_model("hi", []) is None


def test_assess_speed_risk_low_bit_quant():
    hw = HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4)
    result = assess_speed_risk(
        "Qwen3-Coder-30B-A3B-Instruct-UD-TQ1_0.gguf", hw
    )
    assert result["risk"] == "high"
    assert "TQ1_0" in result["reason"]


def test_assess_speed_risk_model_too_large_for_gpu():
    hw = HardwareInfo(ram_gb=128, gpu_name="RTX 3060", vram_gb=8)
    result = assess_speed_risk("llama-70b-Q4_K_M.gguf", hw)
    assert result["risk"] == "high"
    assert "CPU" in result["reason"]


def test_assess_speed_risk_model_exceeds_ram():
    hw = HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4)
    result = assess_speed_risk("llama-70b-Q4_K_M.gguf", hw)
    assert result["risk"] == "high"
    assert "RAM" in result["reason"]


def test_assess_speed_risk_no_gpu_large_model():
    hw = HardwareInfo(ram_gb=32, gpu_name="", vram_gb=None)
    result = assess_speed_risk("deepseek-30b-Q4_K_M.gguf", hw)
    assert result["risk"] == "high"
    assert "CPU" in result["reason"]


def test_assess_speed_risk_partial_offload_is_medium():
    hw = HardwareInfo(ram_gb=32, gpu_name="GTX 1050 Ti", vram_gb=4)
    result = assess_speed_risk("llama-13b-Q4_K_M.gguf", hw)
    assert result["risk"] == "medium"
    assert "CPU" in result["reason"]


def test_assess_speed_risk_fine_model_no_warning():
    hw = HardwareInfo(ram_gb=16, gpu_name="GTX 1050 Ti", vram_gb=4)
    result = assess_speed_risk("llama-7b-Q4_K_M.gguf", hw)
    assert result["risk"] is None
    assert result["reason"] == ""


def test_recommend_gpu_layers_for_path_all_fit(tmp_path):
    model = tmp_path / "tiny.gguf"
    write_gguf(model, "qwen2", block_count=28)
    result = recommend_gpu_layers_for_path(model, 4.0, size_gb=0.1)
    assert result["ok"] is True
    assert result["layers"] == -1  # everything fits, use -1 (All)
    assert "all 28 layers" in result["reason"]


def test_recommend_gpu_layers_for_path_partial(tmp_path):
    model = tmp_path / "big.gguf"
    write_gguf(model, "llama", block_count=32)
    result = recommend_gpu_layers_for_path(model, 4.0, size_gb=8.0)
    assert result["ok"] is True
    assert result["layers"] == 16
    assert "layers fit" in result["reason"]


def test_recommend_gpu_layers_for_path_no_gpu(tmp_path):
    model = tmp_path / "m.gguf"
    write_gguf(model, "qwen2", block_count=28)
    result = recommend_gpu_layers_for_path(model, None, size_gb=5.0)
    assert result["ok"] is True
    assert result["layers"] == 0
    assert "CPU" in result["reason"]


def test_recommend_gpu_layers_for_path_uses_real_size(tmp_path):
    model = tmp_path / "m.gguf"
    write_gguf(model, "qwen2", block_count=28)
    with open(model, "ab") as f:
        f.truncate(1024 * 1024)  # 1 MB
    result = recommend_gpu_layers_for_path(model, 4.0)
    # The real (tiny) file size was used: it fits entirely in 4 GB, and ok
    # proves the size was read successfully rather than failing the stat.
    assert result["ok"] is True
    assert result["layers"] == -1
    assert "all 28 layers" in result["reason"]


def test_recommend_gpu_layers_for_path_bad_file(tmp_path):
    model = tmp_path / "fake.gguf"
    model.write_bytes(b"JKLSnot a gguf at all")
    result = recommend_gpu_layers_for_path(model, 4.0)
    assert result["ok"] is False
    assert "layer count" in result["reason"]
