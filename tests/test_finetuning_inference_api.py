"""Tests for Pillar 6 (Fine-Tuning) and Pillar 7 (Inference Physics) + FastAPI App."""

from fastapi.testclient import TestClient

from local_ai_studio.finetuning.dataset_tools import load_sample_dataset
from local_ai_studio.finetuning.lora_math import run_peft_math_demo
from local_ai_studio.finetuning.planner import (
    compare_quantization_levels,
    generate_ollama_modelfile,
    generate_training_script,
    plan_finetuning,
)
from local_ai_studio.inference.kv_cache import calculate_kv_cache
from local_ai_studio.inference.roofline import compare_moe_vs_dense_laptop, predict_decode_speed
from local_ai_studio.web.app import app


def test_peft_math_and_planner():
    math_res = run_peft_math_demo(out_features=128, in_features=128, rank=8)
    assert math_res["parameter_reduction_pct"] > 80.0
    assert math_res["lora"]["initial_delta_norm"] == 0.0
    assert math_res["pissa"]["exact_reconstruction_error"] < 1e-10
    assert math_res["pissa"]["top_r_energy_captured_pct"] > 40.0

    plan = plan_finetuning(model_id="Qwen/Qwen3-0.6B", method="qdora", lora_rank=16)
    assert plan.fits_on_rtx_3050ti_4gb is True
    assert plan.trainable_pct < 5.0

    quant = compare_quantization_levels("meta-llama/Llama-3.2-3B-Instruct")
    assert quant["quantization_table"]["nf4"]["size_gb"] < quant["quantization_table"]["fp16"]["size_gb"]

    script = generate_training_script("Qwen/Qwen3-0.6B", "qdora", 16)
    assert "use_dora=True" in script
    assert "SFTTrainer" in script

    mf = generate_ollama_modelfile()
    assert "FROM llama3.2:latest" in mf

    ds = load_sample_dataset()
    assert ds["validation"]["is_valid"] is True
    assert len(ds["rlaif_preference_pairs"]) == 3


def test_inference_kv_cache_and_roofline():
    kv_fp16 = calculate_kv_cache(preset="qwen3-8b", seq_len=32768, dtype="fp16")
    kv_tq2 = calculate_kv_cache(preset="qwen3-8b", seq_len=32768, dtype="turboquant-2bit")
    assert kv_fp16.bytes_per_conversation > kv_tq2.bytes_per_conversation * 7.5
    assert kv_fp16.paged_attention_waste_pct < kv_fp16.naive_contiguous_waste_pct

    cmp = compare_moe_vs_dense_laptop()
    assert cmp["moe_speedup_factor"] > 4.0

    tcp = predict_decode_speed(model_gib=100.0, active_fraction=0.1, vram_bandwidth_gbs=240.0, mode="tensor", nodes=4, layers=94, link_latency_us=300)
    rdma = predict_decode_speed(model_gib=100.0, active_fraction=0.1, vram_bandwidth_gbs=240.0, mode="tensor", nodes=4, layers=94, link_latency_us=30)
    assert rdma.realistic_tok_per_sec > tcp.realistic_tok_per_sec


def test_fastapi_endpoints():
    client = TestClient(app)
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "LocalAI Engineering Lab" in r_root.text

    r_kv = client.post("/api/inference/kv-cache", json={"preset": "llama-3.2-3b", "seq_len": 8192, "dtype": "fp16"})
    assert r_kv.status_code == 200
    assert r_kv.json()["model"] == "llama-3.2-3b"

    r_ft = client.post("/api/finetune/plan", json={"model_id": "Qwen/Qwen3-0.6B", "method": "qdora", "lora_rank": 16})
    assert r_ft.status_code == 200
    assert r_ft.json()["plan"]["fits_on_rtx_3050ti_4gb"] is True

    r_ds = client.get("/api/finetune/dataset")
    assert r_ds.status_code == 200
    assert r_ds.json()["validation"]["is_valid"] is True
