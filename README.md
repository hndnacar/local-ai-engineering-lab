<div align="center">

# LocalAI Engineering Lab

**Saf HTTP LLM Çekirdeği · Sıfırdan Recursive Ajan · StateGraph & Multi-Agent · Qdrant/Cosine RAG · Sesli Asistan · Fine-Tuning (LoRA/DoRA/QDoRA/PiSSA) · LLM Inference Fiziği**

[![CI](https://github.com/hndnacar/local-ai-engineering-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hndnacar/local-ai-engineering-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20100%25%20Local-000000)](https://ollama.com/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20%2B%20Cosine-DC244C)](https://qdrant.tech/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)

*API anahtarı veya bulut maliyeti olmadan; LLM temellerini, sıfırdan özyinelemeli ajanları, StateGraph/Multi-Agent orkestrasyonunu, vektör tabanlı RAG sistemini, yerel sesli asistanı, PEFT ince ayar matematiğini (LoRA, DoRA, QDoRA, PiSSA) ve GPU bellek/bant genişliği çıkarım fiziğini (KV Cache, Roofline, MoE) tek bir interaktif mühendislik çalışma masasında birleştiren açık kaynak platform.*

<br/>

<img src="docs/screenshots/01_genel_donanim_benchmark.png" alt="LocalAI Engineering Lab Ana Ekran ve Canlı Ollama Benchmark" width="96%"/>

</div>

---

## İçindekiler

- [Projenin Amacı ve Mühendislik Felsefesi](#projenin-amacı-ve-mühendislik-felsefesi)
- [Ekran Görüntüleri (Canlı Sistemden)](#ekran-görüntüleri-canlı-sistemden)
- [Sistem Mimarisi](#sistem-mimarisi)
- [8 Mühendislik Sütunu (Detaylı Modül Rehberi)](#8-mühendislik-sütunu-detaylı-modül-rehberi)
  - [1. Saf HTTP LLM Çekirdeği & Stateless Kanıtı](#1-saf-http-llm-çekirdeği--stateless-kanıtı)
  - [2. Sıfırdan Recursive Tool-Calling Agent](#2-sıfırdan-recursive-tool-calling-agent)
  - [3. StateGraph (Checkpointer + HITL) & 3-Ajanlı Crew](#3-stategraph-checkpointer--hitl--3-ajanlı-crew)
  - [4. Embeddings & Hibrit RAG Hattı (Qdrant + Local Cosine)](#4-embeddings--hibrit-rag-hattı-qdrant--local-cosine)
  - [5. Yerel Sesli Asistan (STT → Ajan+RAG → TTS)](#5-yerel-sesli-asistan-stt--ajanrag--tts)
  - [6. Fine-Tuning Lab (LoRA, DoRA, QDoRA, PiSSA, Quantization, RLAIF)](#6-fine-tuning-lab-lora-dora-qdora-pissa-quantization-rlaif)
  - [7. LLM Inference Fiziği (KV Cache, Roofline, MoE, Sistem-1 Karar Motoru)](#7-llm-inference-fiziği-kv-cache-roofline-moe-sistem-1-karar-motoru)
  - [8. 7/24 Kişisel Uzak AI Geliştirme Sunucusu Altyapısı](#8-724-kişisel-uzak-ai-geliştirme-sunucusu-altyapısı)
- [Proje Dizin Yapısı](#proje-dizin-yapısı)
- [Hızlı Başlangıç ve Kurulum](#hızlı-başlangıç-ve-kurulum)
- [Etkileşimli Web Çalışma Masası](#etkileşimli-web-çalışma-masası)
- [REST API Kataloğu](#rest-api-kataloğu)
- [Komut Satırı (CLI) Rehberi](#komut-satırı-cli-rehberi)
- [Ölçülen Yerel Donanım Benchmark Sonuçları](#ölçülen-yerel-donanım-benchmark-sonuçları)
- [Testler ve CI/CD](#testler-ve-cicd)
- [Kaynak, İlham ve Lisans](#kaynak-ilham-ve-lisans)

---

## Projenin Amacı ve Mühendislik Felsefesi

Modern yapay zekâ eğitimlerinin çoğu ya yalnızca üst seviye kütüphaneleri ("şu paketi import et ve çalıştır") gösterir ya da dağınık not defterleri halinde kalır. **LocalAI Engineering Lab**, iki temel mühendislik sorusuna somut, ölçülebilir ve çalıştırılabilir yanıtlar vermek için tasarlanmıştır:

1. **Kara kutu olmadan "Neden?" sorusunu anlamak:** LLM'ler neden durumsuz çalışır? Manuel tool-calling döngüsü nerede tıkanır ve neden `StateGraph` / `Checkpointer` / `Human-in-the-Loop` gerekir? Bağlam şişmesi (*context bloat*) nasıl önlenir?
2. **Model ve Donanım Fiziğine Hakim Olmak:** Tüketici sınıfı bir dizüstü GPU'da (4–8 GB VRAM) **LoRA / DoRA / QDoRA / PiSSA** ince ayarı nasıl planlanır? **KV Cache** neden 32K bağlamda VRAM'i doldurur? **MoE** bir 30B model neden 27B yoğun (*dense*) bir modelden kat kat hızlı çalışır?

Tüm bileşenler **%100 yerel** olarak çalışır (`Ollama` + opsiyonel `Docker Qdrant`), hiçbir ücretli bulut API anahtarı gerektirmez ve hem **Web Arayüzü (FastAPI)** hem de **CLI** üzerinden etkileşimli olarak test edilebilir.

| Öne Çıkan Özellik | Neden Önemli? |
|---|---|
| **%100 Yerel & Sıfır API Maliyeti** | Ollama (`llama3.2`, `nomic-embed-text`) + yerel GPU/CPU ile tamamen çevrimdışı çalışır. |
| **Canlı Matematik & Donanım Fiziği** | Sadece metin açıklaması değil; gerçek NumPy SVD/LoRA/DoRA hesapları, KV Cache duvarı ve canlı `tok/s` benchmark'ı. |
| **Çift Katmanlı Ajan Mimarisi** | Önce sıfırdan framework'süz Recursive Loop, ardından SQLite Checkpointer + HITL destekli StateGraph ve 3-Ajanlı Crew. |
| **Üretim Kalitesinde Paketleme** | FastAPI + OpenAPI `/docs`, birleşik CLI, Docker Compose (Qdrant), 8/8 geçen `pytest` testi ve GitHub Actions CI. |

---

## Ekran Görüntüleri (Canlı Sistemden)

Aşağıdaki **7 ekran görüntüsü** doğrudan yerel ortamda çalışan canlı uygulamadan (**Windows 11 + NVIDIA GeForce RTX 3050 Ti 4 GB + Ollama `llama3.2:latest` + `nomic-embed-text:latest`**) alınmıştır.

### 1. Genel Bakış, Donanım Algılama & Canlı Yerel Ollama Benchmark
Üst durum çubuğu Ollama modellerini, NVIDIA GPU/VRAM kapasitesini ve aktif vektör deposunu otomatik algılar. Tek tıkla canlı prompt çalıştırılarak gerçek `prefill_tok/s` ve `decode_tok/s` hızı ölçülür.

![Genel Bakış ve Canlı Ollama Benchmark](docs/screenshots/01_genel_donanim_benchmark.png)

### 2. LLM Temelleri — Saf HTTP JSON İsteği & Stateless vs Stateful Canlı Kanıtı
Sol panel ham `/api/chat` HTTP yükünü ve üretim hızını şeffaf biçimde gösterir. Sağ panelde 3 turlu canlı deney yer alır: geçmiş gönderilmeden sorulduğunda model **`"I don't know."`** der; konuşma geçmişi eklendiğinde ise öğretilen bilgiyi eksiksiz hatırlar.

![LLM Temelleri ve Stateless Kanıtı](docs/screenshots/02_llm_temelleri_stateless.png)

### 3. Sıfırdan Recursive Tool-Calling Agent & StateGraph Human-in-the-Loop
Üst bölümde framework'süz yazılan özyinelemeli ajan `plan_finetuning` aracını kendi seçip çağırır ve 2 adımlık araç izini (`trace`) gösterir. Alt sol panelde **StateGraph** akışı `inference_specialist` düğümünden sonra **Human-in-the-Loop** ile SQLite checkpoint'e kaydedilip insan onayı (`waiting_human_approval`) için duraklatılır.

![Recursive Tool-Calling Agent ve StateGraph HITL](docs/screenshots/03_recursive_agent_workflow.png)

### 4. Embeddings & Hibrit RAG — 768 Boyutlu Vektör İndeksleme ve Kaynaklı Arama
`nomic-embed-text` ile 4 teknik rehber 21 anlamsal parçaya ayrılıp 768 boyutlu vektörler olarak indekslenir; sorgularda Cosine benzerlik skorları ve kaynak dosya adlarıyla yanıt üretilir.

![RAG Vektör İndeksleme ve Anlamsal Arama](docs/screenshots/04_rag_vektor_arama.png)

### 5. Fine-Tuning Lab — QDoRA VRAM Planlayıcı & Canlı NumPy LoRA / DoRA / PiSSA Matematiği
Sol panel seçilen model ve yöntem (QDoRA/QLoRA/LoRA/DoRA/PiSSA) için VRAM bütçesi, Quantization tablosu, hazır PEFT+TRL eğitim betiği ve Ollama `Modelfile` üretir. Sağ panel `512x512` matris üzerinde canlı NumPy hesabıyla **%96.88 parametre azalmasını**, DoRA büyüklük+yön güncellemesini ve PiSSA SVD ayrıştırmasını hesaplar.

![Fine-Tuning Lab VRAM Planlayıcı ve NumPy Matematiği](docs/screenshots/05_finetuning_lab_lora_dora_pissa.png)

### 6. LLM Inference Fiziği — 32K KV Cache Duvarı, Roofline & Sistem-1 Karar Motoru
`qwen3-8b` modelinin 32K bağlamda FP16 ile tek sohbette **4.83 GB KV Cache** tükettiğini, MoE vs Dense bant genişliği hız farkını (`44.29 tok/s` vs dense) ve altta Sistem-1 hızlı JSON sınıflandırma motorunu (`label: "inference"`, `format_valid: true`) canlı gösterir.

![LLM Inference Fiziği KV Cache Roofline ve Karar Motoru](docs/screenshots/06_inference_kv_roofline.png)

### 7. FastAPI OpenAPI 3.1 / Swagger Etkileşimli API Dokümantasyonu (`/docs`)
Projenin tüm 20+ REST uç noktası standart OpenAPI 3.1 arayüzü üzerinden tarayıcıda doğrudan incelenip test edilebilir.

![FastAPI OpenAPI Swagger Dokümantasyonu](docs/screenshots/07_fastapi_openapi_docs.png)

---

## Sistem Mimarisi

```mermaid
flowchart TD
    subgraph Client["İstemci Katmanı"]
        WEB["Web Çalışma Masası<br/>(FastAPI Static UI — 7 Sekme)"]
        CLI["Unified CLI<br/>(python -m local_ai_studio)"]
        DOCS["OpenAPI / Swagger (/docs)"]
    end

    subgraph Core["Çekirdek & Ajan Katmanı"]
        HTTP["Pillar 1: Raw HTTP Ollama Client<br/>Chat, Streaming, Stateless Proof, Sliding Window"]
        REC["Pillar 2: Recursive Tool-Calling Agent<br/>Sıfırdan Özyinelemeli Döngü + Adım İzi"]
        GRAPH["Pillar 3a: StateGraph Engine<br/>Koşullu Yönlendirme + SQLite Checkpointer + HITL"]
        CREW["Pillar 3b: Multi-Agent Crew<br/>Researcher -> Engineer -> Reviewer (İzole Bağlam)"]
        VOICE["Pillar 5: Voice Pipeline<br/>Web Speech STT -> Agent+RAG -> TTS / SAPI"]
    end

    subgraph Engines["Bilgi, Eğitim & Fizik Motorları"]
        RAG["Pillar 4: RAG Pipeline<br/>Chunking + Embeddings + Cosine Search"]
        FT["Pillar 6: Fine-Tuning Lab<br/>NumPy LoRA/DoRA/PiSSA + VRAM Planlayıcı<br/>+ PEFT/TRL Script & Ollama Modelfile"]
        INF["Pillar 7: LLM Inference Lab<br/>KV Cache Wall + Roofline/Cluster<br/>+ Sistem-1 Karar Motoru + Live Benchmark"]
        TOOLS["Shared Tool Registry"]
    end

    subgraph Infra["Yerel Servisler & Altyapı"]
        OLLAMA[("Ollama REST API :11434<br/>llama3.2 + nomic-embed-text")]
        QDRANT[("Qdrant :6333 (Docker)<br/>veya Local Cosine JSON")]
        SQLITE[("SQLite Checkpoints")]
    end

    WEB & CLI & DOCS --> HTTP & REC & GRAPH & CREW & VOICE & RAG & FT & INF
    REC --> TOOLS
    VOICE --> REC
    TOOLS --> RAG & FT & INF
    GRAPH <--> SQLITE
    GRAPH & CREW --> RAG
    HTTP & RAG & INF --> OLLAMA
    RAG --> QDRANT
```

---

## 8 Mühendislik Sütunu (Detaylı Modül Rehberi)

### 1. Saf HTTP LLM Çekirdeği & Stateless Kanıtı
- **Dosyalar:** `src/local_ai_studio/core/ollama_client.py`, `infra/rest_api_examples.ps1`
- **Ne Yapar:** Hiçbir kara kutu SDK kullanmadan doğrudan Ollama'nın `/api/chat`, `/api/embeddings` ve `/api/tags` uçlarına standart HTTP POST/GET istekleri atar.
- **Kazanımlar:**
  - **Stateless vs Stateful Canlı Deney:** Tur 1'de modele bir bilgi verilir; Tur 2'de geçmiş gönderilmeden sorulduğunda unuttuğu, geçmiş eklendiğinde hatırladığı canlı kanıtlanır.
  - **NDJSON Token Streaming:** Yanıtların token bazında gerçek zamanlı akışı.
  - **Sliding-Window Bellek (`ConversationMemory`):** Sistem istemini sabit tutarak eski turları kırpar ve bağlam şişmesini engeller.
  - **Dil Bağımsız REST Örnekleri:** PowerShell üzerinden Python olmadan LLM ve Embedding çağrısı (`infra/rest_api_examples.ps1`).

### 2. Sıfırdan Recursive Tool-Calling Agent
- **Dosyalar:** `src/local_ai_studio/agents/recursive_agent.py`, `src/local_ai_studio/agents/tools.py`
- **Ne Yapar:** Herhangi bir ajan framework'ü olmadan saf Python ile özyinelemeli araç çağırma döngüsünü uygular:
  `Kullanıcı Sorusu → LLM (JSON Tool Şemalarıyla) → Araç Çağrısı → Yerel Çalıştırma → role: "tool" Ekleme → Nihai Sentez`
- **Gerçek Araçlar (`ToolRegistry`):**
  - `search_knowledge_base`: Yerel RAG vektör deposunda anlamsal arama yapar.
  - `calculate_kv_cache`: Model/bağlam için KV önbellek VRAM maliyetini hesaplar.
  - `predict_decode_speed`: Bellek bant genişliğinden `tok/s` hız tahmini üretir.
  - `plan_finetuning`: LoRA/DoRA/QDoRA/PiSSA için eğitilebilir parametre ve VRAM bütçesi çıkarır.
  - `inspect_local_hardware`: Bilgisayarın gerçek NVIDIA GPU, VRAM ve Ollama modellerini okur.
- **Güvenlik:** Sonsuz döngüye karşı `max_steps` koruyucusu ve adım adım gözlemlenebilir `trace` çıktısı içerir.

### 3. StateGraph (Checkpointer + HITL) & 3-Ajanlı Crew
- **Dosyalar:** `src/local_ai_studio/agents/state_graph.py`, `src/local_ai_studio/agents/multi_agent.py`
- **StateGraph (LangGraph Deseni):**
  ```mermaid
  flowchart LR
      START((Başlangıç)) --> ROUTER["router"]
      ROUTER -->|"KV / VRAM / MoE"| INF["inference_specialist"]
      ROUTER -->|"LoRA / DoRA / Quant"| FT["finetune_specialist"]
      ROUTER -->|"Genel / RAG"| RAGN["rag_specialist"]
      INF & FT & RAGN --> HITL{"Human-in-the-Loop<br/>(SQLite Checkpoint)"}
      HITL -->|"Onay & Resume"| REV["reviewer"]
      REV --> END((Bitiş))
  ```
  - Durum her düğüm geçişinde `SQLiteCheckpointer` ile `thread_id` altında kaydedilir.
  - `require_human_approval=True` verildiğinde akış `reviewer` öncesi duraklatılır ve insan geri bildirimiyle kaldığı yerden (`resume`) devam ettirilir.
- **Multi-Agent Crew (CrewAI Deseni):**
  - **Researcher** (RAG kaynaklarından kanıt toplar) → **Engineer** (yalnızca sıkıştırılmış özeti alarak 4–8 GB GPU için mimari plan yazar) → **Reviewer** (nihai aksiyon listesini düzenler).
  - Her ajan yalnızca izole edilmiş kendi bağlamını görür; böylece çoklu ajanlarda bağlam şişmesi önlenir.

### 4. Embeddings & Hibrit RAG Hattı (Qdrant + Local Cosine)
- **Dosyalar:** `src/local_ai_studio/rag/vector_store.py`, `src/local_ai_studio/rag/pipeline.py`, `docker-compose.yml`
- **Ne Yapar:**
  - Markdown/metin belgelerini paragraf sınırlarına duyarlı, örtüşmeli (*overlapping*) parçalara böler (`chunk_size=650`, `overlap=120`).
  - Yerel Ollama `nomic-embed-text:latest` ile **768 boyutlu** vektörler üretir.
  - **Çift Vektör Deposu Mimarisi:** `docker compose up -d` ile Qdrant çalışıyorsa doğrudan Qdrant REST API'sine yazar/arar; Qdrant kapalıysa sıfır kurulumla yerleşik **NumPy Cosine Similarity JSON** deposuna düşer.

### 5. Yerel Sesli Asistan (STT → Ajan+RAG → TTS)
- **Dosyalar:** `src/local_ai_studio/voice/voice_pipeline.py`, `src/local_ai_studio/web/static/index.html`
- **Ne Yapar:** Tarayıcının Web Speech API mikrofonuyla konuşmayı metne çevirir (`tr-TR`), `RecursiveAgent` üzerinden araçları ve RAG'ı çalıştırır, Markdown işaretlerini temizler (`sanitize_for_speech`) ve yanıtı tarayıcı TTS veya Windows yerel `System.Speech` (SAPI) ile sesli okur.

### 6. Fine-Tuning Lab (LoRA, DoRA, QDoRA, PiSSA, Quantization, RLAIF)
- **Dosyalar:** `src/local_ai_studio/finetuning/lora_math.py`, `planner.py`, `dataset_tools.py`, `configs/`
- **Gerçek NumPy Matris Matematiği (`lora_math.py`):**
  - **LoRA:** $W_{\text{new}} = W + \frac{\alpha}{r}(B \cdot A)$ — düşük rank adaptörleriyle >%95 parametre azalması.
  - **DoRA:** $W_{\text{new}} = m \cdot \frac{W + \Delta W}{\|W + \Delta W\|_c}$ — büyüklük (*magnitude*) ve yön (*direction*) ayrıştırması.
  - **PiSSA:** $W = U \Sigma V^T$ (SVD) — rastgele gürültü yerine en yüksek tekil değerlerden başlayarak hızlı yakınsama ve sıfır yeniden inşa hatası doğrulaması.
- **VRAM Planlayıcı & Kod Üretici (`planner.py`):**
  - `full`, `lora`, `qlora`, `dora`, `qdora`, `pissa` yöntemleri için temel ağırlık, adaptör/optimizer ve aktivasyon VRAM kırılımı hesaplar; RTX 3050 Ti (4 GB), RTX 5060 (8 GB) ve RTX 3090 (24 GB) uyumluluğunu raporlar.
  - Seçilen ayarlara göre hazır **HuggingFace PEFT + TRL `SFTTrainer`** Python eğitim betiği ve **Ollama `Modelfile`** üretir.
- **Hazır Yapılandırmalar & Veri Setleri:**
  - `configs/llamafactory_rtx3050ti.yaml`: 4 GB VRAM için optimize edilmiş QDoRA LLaMA-Factory yapılandırması.
  - `configs/Modelfile.ai-mentor`: Özel sistem istemli yerel Ollama modeli oluşturma şablonu.
  - `data/finetune/ai_engineer_dataset.jsonl` + `dataset_tools.py`: ChatML şema doğrulayıcı ve **RLAIF / Anayasal Yapay Zekâ** (`chosen` / `rejected`) tercih çiftleri.

### 7. LLM Inference Fiziği (KV Cache, Roofline, MoE, Sistem-1 Karar Motoru)
- **Dosyalar:** `src/local_ai_studio/inference/kv_cache.py`, `roofline.py`, `decision_engine.py`, `benchmark.py`
- **KV Cache Duvarı & PagedAttention (`kv_cache.py`):**
  $$\text{kv\_bytes\_per\_token} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{dtype\_bytes}$$
  - FP16, FP8, INT4 ve TurboQuant (2-bit/3-bit) sıkıştırma oranlarını karşılaştırır; RTX 3050 Ti'dan H100'e kadar sığan eşzamanlı sohbet sayısını ve statik bellek israfı (~%60) vs PagedAttention (<%1) farkını gösterir.
- **Roofline Bellek Bant Genişliği & Küme Simülatörü (`roofline.py`):**
  $$\text{time\_per\_token} = \frac{\text{active\_bytes\_per\_token}}{\text{effective\_bandwidth}} + t_{\text{network}}$$
  - Sıkı birim disiplini (`GiB = 2^{30}` model dosyaları vs `GB = 10^9` bant genişliği).
  - **Single Machine (VRAM + CPU RAM Offload):** 30B-A3B MoE (~3B aktif) vs 27B Dense (~27B aktif) hız farkını ispatlar.
  - **Pipeline vs Tensor Parallelism:** Çoklu düğümde TCP (~300 µs) vs RDMA (<50 µs) kolektif ağ gecikmesi duvarını modeller.
- **Sistem-1 Yapılandırılmış Karar Motoru (`decision_engine.py`):** Uzun metin üretmek yerine katı JSON şemasıyla düşük gecikmeli, sıfır format hatalı sınıflandırma/yönlendirme yapar.
- **Canlı Yerel Benchmark & Donanım Tarayıcı (`benchmark.py`):** `nvidia-smi` + Ollama API üzerinden gerçek `prefill_tok/s` ve `decode_tok/s` ölçer.

### 8. 7/24 Kişisel Uzak AI Geliştirme Sunucusu Altyapısı
- **Dosyalar:** `infra/wsl-remote-setup.sh`, `infra/tmux-ai-farm.sh`, `docker-compose.yml`
- **Ne Yapar:** Windows üzerinde WSL2 Ubuntu + `systemd` + sıfır port yönlendirmeli **Tailscale VPN** + bağlantı kopsa bile çalışan kalıcı **`tmux` oturumları** kurulum betikleri sunar.

---

## Proje Dizin Yapısı

```text
local-ai-engineering-lab/
├── .github/workflows/ci.yml           # GitHub Actions CI (Python 3.11 & 3.12 pytest)
├── configs/
│   ├── llamafactory_rtx3050ti.yaml    # 4 GB VRAM için LLaMA-Factory QDoRA şablonu
│   └── Modelfile.ai-mentor            # Ollama özel persona / sistem istemi Modelfile
├── data/
│   ├── finetune/
│   │   └── ai_engineer_dataset.jsonl  # ChatML eğitim veri seti örneği
│   └── knowledge_base/                # RAG vektör deposu için 4 teknik rehber dokümanı
├── infra/
│   ├── rest_api_examples.ps1          # Saf HTTP PowerShell REST örnekleri
│   ├── tmux-ai-farm.sh                # 7/24 kalıcı tmux oturum başlatıcı
│   └── wsl-remote-setup.sh            # WSL2 + systemd + Tailscale + SSH kurulum betiği
├── src/local_ai_studio/
│   ├── config.py                      # Merkezi ayarlar (Ollama, Qdrant, dosya yolları)
│   ├── cli.py                         # Birleşik komut satırı arayüzü
│   ├── core/ollama_client.py          # Saf HTTP client, streaming, stateless deneyi
│   ├── agents/
│   │   ├── tools.py                   # 5 gerçek aracı bağlayan ToolRegistry
│   │   ├── recursive_agent.py         # Sıfırdan manuel özyinelemeli ajan döngüsü
│   │   ├── state_graph.py             # StateGraph + SQLiteCheckpointer + HITL
│   │   └── multi_agent.py             # 3-Ajanlı Crew (Researcher -> Engineer -> Reviewer)
│   ├── rag/
│   │   ├── vector_store.py            # Qdrant REST + Local Cosine JSON deposu
│   │   └── pipeline.py                # Parçalama, embedding, arama ve RAG yanıtı
│   ├── voice/voice_pipeline.py        # STT -> Agent+RAG -> TTS ses hattı
│   ├── finetuning/
│   │   ├── lora_math.py               # NumPy LoRA / DoRA / PiSSA (SVD) matematiği
│   │   ├── planner.py                 # VRAM planlayıcı, quantization, script & Modelfile üretici
│   │   └── dataset_tools.py           # ChatML doğrulayıcı & RLAIF tercih çiftleri
│   ├── inference/
│   │   ├── kv_cache.py                # KV Cache duvarı & PagedAttention hesaplayıcı
│   │   ├── roofline.py                # Bellek bant genişliği & küme hız simülatörü
│   │   ├── decision_engine.py         # Yapılandırılmış hızlı JSON karar motoru
│   │   └── benchmark.py               # Donanım tarayıcı & canlı Ollama benchmark
│   └── web/
│       ├── app.py                     # FastAPI REST API sunucusu
│       └── static/index.html          # 7 sekmeli etkileşimli Web Çalışma Masası
├── tests/                             # Otomatik birim & API entegrasyon testleri
├── docker-compose.yml                 # Opsiyonel Qdrant vektör veritabanı servisi
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Hızlı Başlangıç ve Kurulum

### 1. Ön Koşullar
- **Python 3.11+**
- **[Ollama](https://ollama.com/)** (yerel model sunucusu)
- *(Opsiyonel)* Qdrant vektör veritabanı için **Docker Desktop**

```powershell
# Gerekli yerel Ollama modellerini indirin:
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

### 2. Projeyi Klonlayın ve Ortamı Kurun

```powershell
git clone https://github.com/hndnacar/local-ai-engineering-lab.git
cd local-ai-engineering-lab

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e . --no-deps
```

### 3. *(Opsiyonel)* Qdrant Vektör Veritabanını Başlatın

```powershell
docker compose up -d
```
> Qdrant çalıştırılmasa bile sistem otomatik olarak dahili **Local Cosine JSON Vector Store** ile eksiksiz çalışır.

---

## Etkileşimli Web Çalışma Masası

Sunucuyu başlatın (8000 portunda başka bir Docker servisiniz varsa `--port 8500` kullanabilirsiniz):

```powershell
python -m local_ai_studio serve --host 127.0.0.1 --port 8500
```

Tarayıcıda **`http://127.0.0.1:8500`** adresini açın (OpenAPI/Swagger dokümantasyonu: `http://127.0.0.1:8500/docs`).

7 etkileşimli sekme üzerinden şunları tek tıkla deneyebilirsiniz:
1. **Genel & Donanım:** Gerçek GPU/VRAM/Ollama algılama ve canlı `tok/s` benchmark.
2. **1. LLM Temelleri:** Ham HTTP JSON inceleme, canlı token streaming, Stateless vs Stateful deneyi.
3. **2. Ajanlar & Graf:** Adım izli Recursive Agent, SQLite Checkpoint + Human-in-the-Loop durdur/devam ettir, 3-Ajanlı Crew.
4. **3. RAG & Vektör:** Tek tıkla indeksleme, özel metin ekleme, Cosine skorlu kaynaklı RAG soru-cevap.
5. **4. Sesli Asistan:** Mikrofonla Türkçe konuşma (Web Speech API) → Ajan+RAG → Sesli yanıt.
6. **5. Fine-Tuning Lab:** LoRA/DoRA/QDoRA/PiSSA VRAM planlayıcı, canlı NumPy SVD/DoRA matris demosu, otomatik PEFT/TRL kodu, Modelfile ve ChatML/RLAIF veri seti.
7. **6. Inference Fiziği:** KV Cache duvarı hesaplayıcı, Roofline & Küme hız simülatörü, Sistem-1 hızlı karar motoru.

---

## REST API Kataloğu

| Metod | Uç Nokta | Açıklama |
|---|---|---|
| `GET` | `/` | Etkileşimli Web Çalışma Masası |
| `GET` | `/api/health` | GPU, Ollama modelleri, RAG backend ve model preset durumu |
| `POST` | `/api/llm/chat` | Saf HTTP `/api/chat` çağrısı + hız metrikleri + ham istek yükü |
| `POST` | `/api/llm/stream` | Gerçek zamanlı token akışı (`StreamingResponse`) |
| `POST` | `/api/llm/stateless-demo` | 3 turlu Stateless vs Stateful canlı kanıtı |
| `POST` | `/api/agents/recursive` | Sıfırdan manuel özyinelemeli araç çağıran ajan |
| `POST` | `/api/agents/workflow/invoke` | StateGraph çalıştırma (opsiyonel HITL duraklatma) |
| `POST` | `/api/agents/workflow/resume` | SQLite checkpoint'ten insan onayı ile devam ettirme |
| `GET` | `/api/agents/workflow/checkpoints` | Kayıtlı workflow thread listesi |
| `POST` | `/api/agents/crew` | 3-Ajanlı ekip (Researcher → Engineer → Reviewer) |
| `POST` | `/api/rag/ingest-default` | `data/knowledge_base/` dokümanlarını vektörleştirme |
| `POST` | `/api/rag/ingest-text` | Özel metni parçalayıp vektör deposuna ekleme |
| `POST` | `/api/rag/ask` | Anlamsal arama + kaynaklı RAG cevabı |
| `POST` | `/api/voice/turn` | Sesli asistan konuşma turu (temizlenmiş TTS metni döner) |
| `POST` | `/api/finetune/plan` | VRAM hesabı + Quantization tablosu + PEFT script + Modelfile |
| `POST` | `/api/finetune/math` | Canlı NumPy LoRA / DoRA / PiSSA (SVD) matris deneyi |
| `GET` | `/api/finetune/dataset` | ChatML veri seti doğrulama + RLAIF tercih çiftleri |
| `POST` | `/api/inference/kv-cache` | KV Cache duvarı, GPU kapasitesi ve PagedAttention raporu |
| `POST` | `/api/inference/roofline` | Bellek bant genişliği & küme `tok/s` simülasyonu |
| `POST` | `/api/inference/decide` | Sistem-1 yapılandırılmış JSON sınıflandırma/karar motoru |
| `POST` | `/api/inference/benchmark` | Yerel Ollama üzerinde canlı `prefill` ve `decode tok/s` testi |

---

## Komut Satırı (CLI) Rehberi

```powershell
# Donanım, Ollama ve RAG durumu
python -m local_ai_studio status

# Stateless vs Stateful canlı kanıt
python -m local_ai_studio stateless

# Bilgi bankasını indeksle ve RAG ile sor
python -m local_ai_studio rag-ingest
python -m local_ai_studio rag-ask "PiSSA neden standart LoRA'dan daha hizli yakinsar?"

# Sıfırdan Recursive Agent, StateGraph ve 3-Ajanlı Crew
python -m local_ai_studio agent "Qwen/Qwen3-0.6B icin QDoRA fine-tuning VRAM ihtiyacini hesapla."
python -m local_ai_studio workflow "32K baglamda KV Cache neden VRAM'i patlatir?"
python -m local_ai_studio crew "4 GB VRAM dizustunde yerel RAG ve ajan kurulumu"

# Fine-Tuning Matematiği, Veri Seti ve VRAM Planlayıcı
python -m local_ai_studio finetune-math
python -m local_ai_studio finetune-dataset
python -m local_ai_studio finetune-plan --model Qwen/Qwen3-0.6B --method qdora --rank 16

# LLM Inference Fiziği ve Canlı Benchmark
python -m local_ai_studio kv-cache --preset qwen3-8b --seq 32768 --dtype fp16
python -m local_ai_studio roofline --model-gib 17 --active-frac 0.1 --offload 0.65
python -m local_ai_studio benchmark --model llama3.2:latest
```

---

## Ölçülen Yerel Donanım Benchmark Sonuçları

Test ortamı: **Windows 11 · NVIDIA GeForce RTX 3050 Ti Laptop (4 GB VRAM) · 16 GB RAM · Ollama**

| Test Senaryosu | Model / Motor | Ölçülen Sonuç |
|---|---|---|
| **RAG İndeksleme** | `nomic-embed-text:latest` | 4 Markdown rehber → **21 parça**, **768 boyutlu** vektör |
| **Canlı Ollama Benchmark** | `llama3.2:latest` (3.2B Q4_K_M) | **62.96 tok/s** prefill · **12.36 tok/s** decode *(eski CUDA 11.2 sürücüsünde CPU fallback; güncel NVIDIA sürücüsüyle tam GDDR6 hızına çıkar)* |
| **Recursive Tool-Calling Agent** | `llama3.2:latest` + `plan_finetuning` | 2 adımda özerk araç çağrısı → `Qwen3-0.6B QDoRA` = **0.70 GB VRAM** (4 GB GPU'ya sığar) |
| **Roofline Referans (MoE vs Dense)** | `30B-A3B MoE` vs `27B Dense` (8 GB GPU) | MoE mimarisi token başına yalnızca ~3B aktif ağırlık okuduğu için **~5x–6x** hız avantajı |

---

## Testler ve CI/CD

Tüm birim ve FastAPI entegrasyon testleri dış Ollama/Qdrant servisine ihtiyaç duymadan deterministik olarak çalışır:

```powershell
pytest -v
```

- `tests/test_core_and_rag.py` — Sliding-window bellek, metin parçalama, Cosine vektör deposu ve RAG hattı.
- `tests/test_agents.py` — Recursive Agent araç döngüsü, StateGraph SQLite Checkpointer + HITL durdur/devam ettir, Multi-Agent Crew ve Voice Markdown temizleyici.
- `tests/test_finetuning_inference_api.py` — NumPy LoRA/DoRA/PiSSA SVD matematiği, VRAM planlayıcı, Quantization tablosu, KV Cache duvarı, Roofline (MoE vs Dense & TCP vs RDMA) ve FastAPI uçları.

Her `push` ve `pull_request` işleminde [`.github/workflows/ci.yml`](.github/workflows/ci.yml) Python 3.11 ve 3.12 üzerinde otomatik `pytest` çalıştırır.

---

## Kaynak, İlham ve Lisans

- Bu çalışma masasının teknik kapsamı ve öğrenme felsefesi [Beyhan MEYRALI](https://github.com/beyhanmeyrali)'nın açık kaynaklı [all-about-ai](https://github.com/beyhanmeyrali/all-about-ai) deposundan esinlenerek uçtan uca tek bir yerel mühendislik uygulamasına dönüştürülmüştür.
- **Lisans:** [MIT License](LICENSE)
