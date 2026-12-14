"""Tests for Pillar 6 (Fine-Tuning), Pillar 7 (Inference Physics), CLI, and FastAPI App."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from local_ai_studio import cli
from local_ai_studio.core.ollama_client import ChatResult
from local_ai_studio.finetuning.dataset_tools import load_sample_dataset, validate_chatml_jsonl
from local_ai_studio.finetuning.lora_math import run_peft_math_demo
from local_ai_studio.finetuning.planner import (
    compare_quantization_levels,
    generate_ollama_modelfile,
    generate_training_script,
    plan_finetuning,
)
from local_ai_studio.inference.decision_engine import DecisionEngine
from local_ai_studio.inference.kv_cache import calculate_kv_cache
from local_ai_studio.inference.roofline import compare_moe_vs_dense_laptop, predict_decode_speed
from local_ai_studio.web.app import app


def test_peft_math_square_and_nonsquare_and_planner():
    math_res = run_peft_math_demo(out_features=128, in_features=64, rank=8)
    assert math_res["parameter_reduction_pct"] > 80.0
    assert math_res["lora"]["initial_delta_norm"] == 0.0
    assert math_res["dora_trainable_params"] == math_res["lora_trainable_params"] + 128
    assert math_res["pissa"]["exact_reconstruction_error"] < 1e-10
    assert math_res["pissa"]["top_r_energy_captured_pct"] > 40.0

    plan = plan_finetuning(model_id="Qwen/Qwen3-0.6B", method="qdora", lora_rank=16)
    assert plan.fits_on_rtx_3050ti_4gb is True
    assert plan.trainable_pct < 5.0

    with pytest.raises(ValueError):
        plan_finetuning(model_id="Qwen/Qwen3-0.6B", method="unknown_method")  # type: ignore[arg-type]

    quant = compare_quantization_levels("meta-llama/Llama-3.2-3B-Instruct")
    assert quant["quantization_table"]["nf4"]["size_gb"] < quant["quantization_table"]["fp16"]["size_gb"]

    qdora_script = generate_training_script("Qwen/Qwen3-0.6B", "qdora", 16)
    assert "use_dora=True" in qdora_script
    assert "SFTTrainer" in qdora_script

    full_script = generate_training_script("Qwen/Qwen3-0.6B", "full", 16)
    assert "LoraConfig" not in full_script
    assert "learning_rate=2e-5" in full_script

    mf = generate_ollama_modelfile()
    assert "FROM llama3.2:latest" in mf

    ds = load_sample_dataset()
    assert ds["validation"]["is_valid"] is True
    assert ds["validation"]["valid_samples"] >= 16
    assert len(ds["rlaif_preference_pairs"]) == 3


def test_dataset_validator_handles_malformed_jsonl(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '["not", "an", "object"]\n'
        '{"messages": ["not-a-dict", "also-not"]}\n'
        '{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}\n',
        encoding="utf-8",
    )
    report = validate_chatml_jsonl(bad)
    assert report["total_samples"] == 3
    assert report["valid_samples"] == 1
    assert report["invalid_samples"] == 2
    assert report["is_valid"] is False


def test_inference_kv_cache_and_roofline():
    kv_fp16 = calculate_kv_cache(preset="qwen3-8b", seq_len=32768, dtype="fp16")
    kv_tq2 = calculate_kv_cache(preset="qwen3-8b", seq_len=32768, dtype="turboquant-2bit")
    assert kv_fp16.bytes_per_conversation > kv_tq2.bytes_per_conversation * 7.5
    assert kv_fp16.paged_attention_waste_pct < kv_fp16.naive_contiguous_waste_pct

    with pytest.raises(ValueError):
        calculate_kv_cache(layers=0, kv_heads=8, head_dim=128)

    cmp = compare_moe_vs_dense_laptop()
    assert cmp["moe_speedup_factor"] > 4.0

    # Tensor mode with nodes=1 should have zero inter-node network overhead
    single_tp = predict_decode_speed(model_gib=10.0, active_fraction=1.0, mode="tensor", nodes=1, layers=32)
    assert single_tp.network_ms_per_token == 0.0

    tcp = predict_decode_speed(
        model_gib=100.0, active_fraction=0.1, vram_bandwidth_gbs=240.0, mode="tensor", nodes=4, layers=94, link_latency_us=300
    )
    rdma = predict_decode_speed(
        model_gib=100.0, active_fraction=0.1, vram_bandwidth_gbs=240.0, mode="tensor", nodes=4, layers=94, link_latency_us=30
    )
    assert rdma.realistic_tok_per_sec > tcp.realistic_tok_per_sec


def test_decision_engine_valid_fallback_and_validation():
    class _GoodOllama:
        def chat(self, messages, **kwargs):
            return ChatResult(
                model="mock",
                content='{"label": "urgent", "confidence": 0.94, "reason": "Server is down."}',
                eval_count=18,
            )

    class _ArrayJsonOllama:
        def chat(self, messages, **kwargs):
            return ChatResult(model="mock", content='["unexpected", "array"]', eval_count=5)

    good = DecisionEngine(ollama=_GoodOllama()).classify("Server 500 error", ["urgent", "normal"])
    assert good["format_valid"] is True
    assert good["decision"]["label"] == "urgent"

    bad = DecisionEngine(ollama=_ArrayJsonOllama()).classify("Test", ["urgent", "normal"])
    assert bad["format_valid"] is False
    assert bad["decision"]["label"] == "urgent"

    with pytest.raises(ValueError):
        DecisionEngine(ollama=_GoodOllama()).classify("Test", [])


def test_cli_offline_subcommands(capsys):
    assert cli.main(["kv-cache", "--preset", "llama-3.2-3b", "--seq", "4096"]) == 0
    kv_out = json.loads(capsys.readouterr().out)
    assert kv_out["model"] == "llama-3.2-3b"

    assert cli.main(["roofline", "--model-gib", "100", "--active-frac", "0.1", "--mode", "tensor", "--nodes", "4", "--layers", "64", "--latency", "30"]) == 0
    rf_out = json.loads(capsys.readouterr().out)
    assert rf_out["prediction"]["mode"] == "tensor"

    assert cli.main(["finetune-math"]) == 0
    math_out = json.loads(capsys.readouterr().out)
    assert math_out["parameter_reduction_pct"] > 90.0

    assert cli.main(["finetune-dataset"]) == 0
    ds_out = json.loads(capsys.readouterr().out)
    assert ds_out["validation"]["is_valid"] is True


def test_fastapi_endpoints():
    client = TestClient(app)
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "LocalAI Engineering Lab" in r_root.text

    r_kv = client.post("/api/inference/kv-cache", json={"preset": "llama-3.2-3b", "seq_len": 8192, "dtype": "fp16"})
    assert r_kv.status_code == 200
    assert r_kv.json()["model"] == "llama-3.2-3b"

    r_kv_bad = client.post("/api/inference/kv-cache", json={"preset": "invalid-model", "seq_len": 8192, "dtype": "fp16"})
    assert r_kv_bad.status_code == 400

    r_rf = client.post("/api/inference/roofline", json={"model_gib": 17.0, "active_fraction": 0.1, "mode": "single"})
    assert r_rf.status_code == 200
    assert "prediction" in r_rf.json()

    r_dec_bad = client.post("/api/inference/decide", json={"text": "test", "choices": []})
    assert r_dec_bad.status_code == 400

    r_ft = client.post("/api/finetune/plan", json={"model_id": "Qwen/Qwen3-0.6B", "method": "qdora", "lora_rank": 16})
    assert r_ft.status_code == 200
    assert r_ft.json()["plan"]["fits_on_rtx_3050ti_4gb"] is True

    r_math = client.post("/api/finetune/math", json={"out_features": 128, "in_features": 64, "rank": 8})
    assert r_math.status_code == 200
    assert r_math.json()["dora_trainable_params"] == r_math.json()["lora_trainable_params"] + 128

    r_ds = client.get("/api/finetune/dataset")
    assert r_ds.status_code == 200
    assert r_ds.json()["validation"]["is_valid"] is True

    r_cp = client.get("/api/agents/workflow/checkpoints")
    assert r_cp.status_code == 200
    assert "threads" in r_cp.json()

    r_resume_404 = client.post("/api/agents/workflow/resume", json={"thread_id": "missing-id"})
    assert r_resume_404.status_code == 404
