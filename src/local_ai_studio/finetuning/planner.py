"""
Pillar 6b (fine-tuning/00..09):
Fine-Tuning VRAM Planner, Quantization Comparator, Script & Ollama Modelfile Generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal

MethodType = Literal["full", "lora", "qlora", "dora", "qdora", "pissa"]

BASE_MODELS: Dict[str, Dict[str, Any]] = {
    "Qwen/Qwen2.5-0.5B-Instruct": {"params_b": 0.5, "layers": 24, "hidden": 896},
    "Qwen/Qwen3-0.6B": {"params_b": 0.6, "layers": 28, "hidden": 1024},
    "meta-llama/Llama-3.2-3B-Instruct": {"params_b": 3.2, "layers": 28, "hidden": 3072},
    "Qwen/Qwen3-4B": {"params_b": 4.0, "layers": 36, "hidden": 2560},
    "Qwen/Qwen3-8B": {"params_b": 8.0, "layers": 36, "hidden": 4096},
    "mistralai/Mistral-7B-Instruct-v0.3": {"params_b": 7.2, "layers": 32, "hidden": 4096},
}

QUANT_BYTES_PER_PARAM: Dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "nf4": 0.55,  # 4-bit + double quantization overhead
}


@dataclass
class FineTunePlan:
    model_id: str
    method: str
    quantization: str
    lora_rank: int
    total_params_m: float
    trainable_params_m: float
    trainable_pct: float
    base_weights_gb: float
    adapter_and_optimizer_gb: float
    activations_gb: float
    estimated_total_vram_gb: float
    fits_on_rtx_3050ti_4gb: bool
    fits_on_rtx_5060_8gb: bool
    fits_on_rtx_3090_24gb: bool
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "method": self.method,
            "quantization": self.quantization,
            "lora_rank": self.lora_rank,
            "total_params_m": round(self.total_params_m, 2),
            "trainable_params_m": round(self.trainable_params_m, 3),
            "trainable_pct": round(self.trainable_pct, 3),
            "base_weights_gb": round(self.base_weights_gb, 2),
            "adapter_and_optimizer_gb": round(self.adapter_and_optimizer_gb, 2),
            "activations_gb": round(self.activations_gb, 2),
            "estimated_total_vram_gb": round(self.estimated_total_vram_gb, 2),
            "fits_on_rtx_3050ti_4gb": self.fits_on_rtx_3050ti_4gb,
            "fits_on_rtx_5060_8gb": self.fits_on_rtx_5060_8gb,
            "fits_on_rtx_3090_24gb": self.fits_on_rtx_3090_24gb,
            "recommendation": self.recommendation,
        }


VALID_METHODS = {"full", "lora", "qlora", "dora", "qdora", "pissa"}


def plan_finetuning(
    model_id: str = "Qwen/Qwen3-0.6B",
    method: MethodType = "qdora",
    lora_rank: int = 16,
    target_modules_count: int = 4,
    seq_len: int = 1024,
    batch_size: int = 1,
) -> FineTunePlan:
    """Estimate trainable parameters and VRAM budget for a fine-tuning run."""
    if model_id not in BASE_MODELS:
        raise ValueError(f"Unknown model_id '{model_id}'. Choose from {sorted(BASE_MODELS)}")
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from {sorted(VALID_METHODS)}")
    if lora_rank <= 0 or seq_len <= 0 or batch_size <= 0:
        raise ValueError("lora_rank, seq_len, and batch_size must be positive integers.")

    spec = BASE_MODELS[model_id]
    total_params = spec["params_b"] * 1e9
    layers = spec["layers"]
    hidden = spec["hidden"]

    if method == "full":
        quant = "bf16"
        trainable_params = total_params
    elif method in {"qlora", "qdora"}:
        quant = "nf4"
        trainable_params = layers * target_modules_count * (2 * lora_rank * hidden)
        if method == "qdora":
            trainable_params += layers * target_modules_count * hidden
    else:  # lora, dora, pissa
        quant = "bf16"
        trainable_params = layers * target_modules_count * (2 * lora_rank * hidden)
        if method == "dora":
            trainable_params += layers * target_modules_count * hidden

    base_weights_gb = (total_params * QUANT_BYTES_PER_PARAM[quant]) / 1e9
    # AdamW (8-bit paged for qlora/qdora ~ 4B/param; standard FP32 AdamW ~ 12B/param incl. grads)
    opt_bytes = 6.0 if method in {"qlora", "qdora"} else 12.0
    adapter_opt_gb = (trainable_params * opt_bytes) / 1e9
    # Gradient checkpointing keeps activation memory modest
    activations_gb = max(0.35, (batch_size * seq_len * hidden * layers * 2) / 1e9 * 0.08)
    total_vram_gb = base_weights_gb + adapter_opt_gb + activations_gb

    fits_4 = total_vram_gb <= 3.7
    fits_8 = total_vram_gb <= 7.5
    fits_24 = total_vram_gb <= 22.5

    if fits_4:
        rec = "RTX 3050 Ti (4 GB VRAM) uzerinde dogrudan egitilebilir! Gradient checkpointing acik tutun."
    elif fits_8:
        rec = "8 GB VRAM (RTX 5060/4060) icin ideal. 4 GB GPU'da QLoRA/QDoRA + daha kucuk model (0.5B-0.6B) veya seq_len=512 secin."
    elif fits_24:
        rec = "24 GB VRAM (RTX 3090/4090) gerektirir."
    else:
        rec = "Tek tuketici GPU'suna sigmaz; QLoRA/QDoRA kullanin veya coklu GPU/DeepSpeed secin."

    return FineTunePlan(
        model_id=model_id,
        method=method,
        quantization=quant,
        lora_rank=lora_rank,
        total_params_m=total_params / 1e6,
        trainable_params_m=trainable_params / 1e6,
        trainable_pct=(trainable_params / total_params) * 100.0,
        base_weights_gb=base_weights_gb,
        adapter_and_optimizer_gb=adapter_opt_gb,
        activations_gb=activations_gb,
        estimated_total_vram_gb=total_vram_gb,
        fits_on_rtx_3050ti_4gb=fits_4,
        fits_on_rtx_5060_8gb=fits_8,
        fits_on_rtx_3090_24gb=fits_24,
        recommendation=rec,
    )


def compare_quantization_levels(model_id: str = "meta-llama/Llama-3.2-3B-Instruct") -> Dict[str, Any]:
    """Compare FP32, FP16, INT8, and NF4 (4-bit) memory footprints."""
    if model_id not in BASE_MODELS:
        raise ValueError(f"Unknown model_id '{model_id}'")
    params_b = BASE_MODELS[model_id]["params_b"]
    levels = {}
    fp16_gb = params_b * 2.0
    for q_name, bpp in QUANT_BYTES_PER_PARAM.items():
        gb = round(params_b * bpp, 2)
        levels[q_name] = {
            "bytes_per_param": bpp,
            "size_gb": gb,
            "vs_fp16_ratio": round(fp16_gb / max(gb, 0.01), 2),
            "fits_4gb_vram": gb <= 3.5,
            "fits_8gb_vram": gb <= 7.2,
        }
    return {"model_id": model_id, "params_b": params_b, "quantization_table": levels}


def generate_training_script(
    model_id: str = "Qwen/Qwen3-0.6B",
    method: MethodType = "qdora",
    lora_rank: int = 16,
    dataset_path: str = "data/finetune/ai_engineer_dataset.jsonl",
) -> str:
    """Generate a ready-to-run HuggingFace PEFT + TRL SFTTrainer script."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from {sorted(VALID_METHODS)}")

    if method == "full":
        return f'''"""Auto-generated HuggingFace TRL Full Fine-Tuning Script (BF16)."""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "{model_id}"
DATASET_PATH = "{dataset_path}"
OUTPUT_DIR = "./outputs/full_{model_id.split('/')[-1].lower()}"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        num_train_epochs=3,
        learning_rate=2e-5,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
    ),
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
print(f"Full model saved to {{OUTPUT_DIR}}")
'''

    use_4bit = method in {"qlora", "qdora"}
    use_dora = method in {"dora", "qdora"}
    init_weights = "'pissa'" if method == "pissa" else "True"

    return f'''"""Auto-generated HuggingFace PEFT + TRL Fine-Tuning Script ({method.upper()})."""
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "{model_id}"
DATASET_PATH = "{dataset_path}"
OUTPUT_DIR = "./outputs/{method}_{model_id.split('/')[-1].lower()}"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit={use_4bit},
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
) if {use_4bit} else None

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

peft_config = LoraConfig(
    r={lora_rank},
    lora_alpha={lora_rank * 2},
    lora_dropout=0.05,
    use_dora={use_dora},
    init_lora_weights={init_weights},
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        num_train_epochs=3,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
    ),
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
print(f"Adapter saved to {{OUTPUT_DIR}}")
'''


def generate_ollama_modelfile(
    base_model: str = "llama3.2:latest",
    persona_name: str = "LocalAI Mentor",
    system_prompt: str = (
        "You are LocalAI Mentor, an expert local AI engineer who explains LLMs, Agents, "
        "RAG, Fine-Tuning (LoRA/DoRA/PiSSA), and Inference Physics clearly with numbers."
    ),
    temperature: float = 0.2,
) -> str:
    """Generate an Ollama Modelfile for zero-cost system prompt customization or GGUF deploy."""
    return (
        f"# Custom Ollama Modelfile — {persona_name}\n"
        f"# Deploy with: ollama create {persona_name.lower().replace(' ', '-')} -f Modelfile\n\n"
        f"FROM {base_model}\n"
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER num_ctx 8192\n\n"
        f'SYSTEM """\n{system_prompt}\n"""\n'
    )
