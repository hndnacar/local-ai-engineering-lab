# LocalAI Engineering Lab

> **Uçtan Uca Yerel Yapay Zeka Mühendisliği Çalışma Masası** — Saf HTTP LLM çağrılarından Özyinelemeli Ajanlara, StateGraph/Multi-Agent mimarilerinden RAG, Sesli Asistan, Fine-Tuning (LoRA/DoRA/QDoRA/PiSSA) ve LLM Inference Fiziğine kadar tüm modern AI mühendisliği bileşenlerini tek bir yerel projede birleştirir.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Workbench-009688.svg)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-100%25%20Local-000000.svg)](https://ollama.com/)
[![Tests](https://img.shields.io/badge/Pytest-8%2F8%20Passing-22c55e.svg)](#testler)

Bu proje, [beyhanmeyrali/all-about-ai](https://github.com/beyhanmeyrali/all-about-ai) eğitim deposundaki tüm teorik ve pratik sütunların, **API anahtarı gerektirmeyen %100 yerel ve tek parça bir mühendislik uygulamasına** dönüştürülmüş halidir.

---

## Mimari Genel Bakış

```mermaid
flowchart TD
    UI["FastAPI Web Workbench & CLI"] --> P1["1. Core LLM Client<br/>Raw HTTP, Streaming, Stateless Proof"]
    UI --> P2["2. Recursive Agent<br/>Sifirdan Manuel Tool-Calling Dongusu"]
    UI --> P3["3. Agent Frameworks<br/>StateGraph + SQLite Checkpointer + HITL<br/>& 3-Agent Crew"]
    UI --> P4["4. RAG Pipeline<br/>nomic-embed-text + Qdrant / Cosine Store"]
    UI --> P5["5. Voice Assistant<br/>STT -> Agent+RAG -> TTS"]
    UI --> P6["6. Fine-Tuning Lab<br/>LoRA / DoRA / QDoRA / PiSSA Math & Planner"]
    UI --> P7["7. Inference Physics<br/>KV Cache Wall, Roofline, System-1 Classifier"]

    P2 --> TOOLS["Shared Tool Registry"]
    P3 --> P4
    P5 --> P2
    TOOLS --> P4
    TOOLS --> P6
    TOOLS --> P7
    P1 --> OLLAMA[("Local Ollama Server<br/>llama3.2 + nomic-embed-text")]
    P4 --> QDRANT[("Qdrant (Docker) /<br/>Local Cosine JSON")]
```

---

## `all-about-ai` Modül Eşleşmesi

| `all-about-ai` Bölümü | Bu Projedeki Karşılığı | Ne Yapar? |
|---|---|---|
| `ai-agents/00-llm-basics` | `src/local_ai_studio/core/ollama_client.py` & `infra/rest_api_examples.ps1` | Saf HTTP `/api/chat` & `/api/embeddings`, streaming, sliding-window bellek, **Stateless vs Stateful** canlı kanıtı |
| `ai-agents/01-tool-calling` | `src/local_ai_studio/agents/recursive_agent.py` & `tools.py` | Framework kullanmadan sıfırdan özyinelemeli araç çağırma (Recursive Agent Loop) + adım adım izleme |
| `ai-agents/02-agent-frameworks` | `src/local_ai_studio/agents/state_graph.py` & `multi_agent.py` | LangGraph tarzı **StateGraph + SQLite Checkpointer + Human-in-the-Loop** ve CrewAI tarzı **3-Ajanlı Ekip** (bağlam izolasyonu ile) |
| `ai-agents/03-embeddings-rag` & `04-integrated-agents` | `src/local_ai_studio/rag/` & `docker-compose.yml` | Belge parçalama, `nomic-embed-text` ile 768-boyutlu embedding, Qdrant (Docker) + otomatik yerel Cosine vektör deposu, RAG + Ajan entegrasyonu |
| `ai-agents/05-voice-assistant` | `src/local_ai_studio/voice/voice_pipeline.py` & Web UI | Tarayıcı mikrofonu (Web Speech STT) → Ajan+RAG → Markdown temizleme → Sesli yanıt (TTS / Windows SAPI) |
| `fine-tuning/00..09` | `src/local_ai_studio/finetuning/` & `configs/` | Canlı NumPy **LoRA / DoRA / PiSSA (SVD)** matris matematiği, FP16/INT8/NF4 Quantization & VRAM planlayıcı, otomatik **PEFT+TRL script**, **LLaMA-Factory YAML**, **Ollama Modelfile**, ChatML & **RLAIF** veri seti doğrulayıcı |
| `llm-inference/` | `src/local_ai_studio/inference/` | **KV Cache & PagedAttention** hesaplayıcı, **Roofline Bant Genişliği & Küme** simülatörü (MoE vs Dense, Pipeline, Tensor TCP vs RDMA), Sistem-1 yapılandırılmış karar motoru, canlı Ollama `tok/s` benchmark |
| `perfect-setup/` | `infra/wsl-remote-setup.sh`, `infra/tmux-ai-farm.sh`, `docker-compose.yml` | WSL2 + systemd + Tailscale VPN + kalıcı `tmux` oturumlarıyla 7/24 kişisel uzak AI geliştirme sunucusu şablonları |

---

## Hızlı Başlangıç

### 1. Gereksinimler
- Python 3.11+
- [Ollama](https://ollama.com/) (yerel modeller: `llama3.2:latest`, `nomic-embed-text:latest`)
- *(Opsiyonel)* Qdrant vektör veritabanı için Docker Desktop

```powershell
# Ollama modelleri yoksa çekin:
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

### 2. Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

### 3. Opsiyonel: Qdrant Vektör Veritabanını Başlatma

```powershell
docker compose up -d
```
> Qdrant başlatılmasa bile proje otomatik olarak yerleşik **Local Cosine JSON Vector Store** ile %100 sorunsuz çalışır.

---

## Kullanım

### Etkileşimli Web Çalışma Masası (Önerilen)

```powershell
python -m local_ai_studio serve
```
Tarayıcıda **`http://127.0.0.1:8000`** adresini açın. Tüm 7 sütunu (Canlı Benchmark, Stateless Deneyi, Recursive Agent, StateGraph HITL, Multi-Agent Crew, RAG, Sesli Asistan, Fine-Tuning Lab, KV Cache & Roofline) tek arayüzden test edebilirsiniz.

### Komut Satırı (CLI) Örnekleri

```powershell
# Donanım, Ollama ve RAG durumu
python -m local_ai_studio status

# LLM'lerin durumsuz (stateless) olduğunu canlı kanıtla
python -m local_ai_studio stateless

# Bilgi bankasını nomic-embed-text ile vektörleştir
python -m local_ai_studio rag-ingest

# RAG ile kaynak göstererek soru sor
python -m local_ai_studio rag-ask "PiSSA neden standart LoRA'dan daha hizli yakinsar?"

# Sıfırdan Recursive Tool-Calling Agent çalıştır
python -m local_ai_studio agent "Qwen/Qwen3-0.6B icin QDoRA fine-tuning VRAM ihtiyacini hesapla."

# StateGraph & 3-Ajanlı Ekip
python -m local_ai_studio workflow "32K baglamda KV Cache neden VRAM'i doldurur?"
python -m local_ai_studio crew "4 GB VRAM laptopta yerel RAG ve Ajan mimarisi"

# Fine-Tuning NumPy Matris Matematiği (LoRA / DoRA / PiSSA) & Planlayıcı
python -m local_ai_studio finetune-math
python -m local_ai_studio finetune-plan --model Qwen/Qwen3-0.6B --method qdora --rank 16

# Inference Fiziği: KV Cache Duvarı, Roofline ve Canlı Benchmark
python -m local_ai_studio kv-cache --preset qwen3-8b --seq 32768 --dtype fp16
python -m local_ai_studio roofline --model-gib 17 --active-frac 0.1 --offload 0.65
python -m local_ai_studio benchmark --model llama3.2:latest
```

---

## Ölçülen Yerel Test Sonuçları

Test ortamı: **Windows 11 + NVIDIA GeForce RTX 3050 Ti Laptop (4 GB VRAM) + 16 GB RAM + Ollama**

| Test | Model / Araç | Sonuç |
|---|---|---|
| RAG İndeksleme | `nomic-embed-text:latest` | 4 rehber → **21 parça**, **768 boyutlu** vektör |
| Canlı Ollama Benchmark | `llama3.2:latest` (3.2B Q4_K_M) | **62.96 tok/s** prefill, **12.36 tok/s** decode *(eski CUDA 11.2 sürücüsüyle; güncel NVIDIA sürücüsüyle tam GPU hızlanması elde edilir)* |
| Recursive Agent | `llama3.2:latest` + `plan_finetuning` | 2 adımda özerk araç çağrısı → `Qwen3-0.6B QDoRA` = **0.70 GB VRAM** (4 GB GPU'ya sığar) |

---

## Testler

```powershell
pytest -v
```
Tüm birim ve API entegrasyon testleri (Core, RAG, Recursive Agent, StateGraph HITL, Multi-Agent Crew, Voice, Fine-Tuning Math/Planner, KV Cache/Roofline ve FastAPI uçları) dış servise bağımlı olmadan hızlıca doğrulanabilir.

---

## Teşekkür & Kaynak

Bu projenin öğrenme felsefesi ve teknik kapsamı [Beyhan MEYRALI](https://github.com/beyhanmeyrali)'nın açık kaynaklı [all-about-ai](https://github.com/beyhanmeyrali/all-about-ai) deposundan esinlenerek tek bir uygulamalı mühendislik platformunda birleştirilmiştir.
