<div align="center">

# ⚡ LocalAI Engineering Lab

### API Anahtarsız · %100 Yerel · Uçtan Uca Yapay Zekâ Mühendisliği Çalışma Masası

**Saf HTTP LLM Çekirdeği · Sıfırdan Recursive Ajan · StateGraph (HITL) & Multi-Agent Crew · Qdrant/Cosine RAG · Yerel Sesli Asistan · Fine-Tuning (LoRA/DoRA/QDoRA/PiSSA) · LLM Inference Fiziği**

[![CI](https://github.com/hndnacar/local-ai-engineering-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hndnacar/local-ai-engineering-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20100%25%20Local-000000?style=flat-square)](https://ollama.com/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20%2B%20Cosine-DC244C?style=flat-square)](https://qdrant.tech/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

<p>
  <a href="#-neden-bu-projeyi-yaptık">Neden Bu Proje?</a> •
  <a href="#-8-canlı-ekran-görüntüsü-ile-adım-adım-rehber">Canlı Ekran Görüntüleri</a> •
  <a href="#-sistem-mimarisi">Mimari</a> •
  <a href="#-8-mühendislik-sütunu">8 Modül</a> •
  <a href="#-3-adımda-hızlı-başlangıç">Kurulum</a> •
  <a href="#-rest-api-ve-cli-rehberi">API & CLI</a> •
  <a href="#-testler-ve-cicd">Testler</a>
</p>

<img src="docs/screenshots/01_genel_donanim_benchmark.png" alt="LocalAI Engineering Lab Ana Ekran ve Canlı Açıklamalı Benchmark" width="98%"/>

</div>

---

## 🎯 Neden Bu Projeyi Yaptık?

Modern yapay zekâ eğitimlerinin çoğu ya **"şu kütüphaneyi import et ve çalıştır"** seviyesinde kara kutu kalır ya da birbirinden kopuk not defterlerine dağılır. **LocalAI Engineering Lab**, tüm modern AI mühendisliği konularını **tek bir çalışan, etkileşimli ve %100 yerel platformda** birleştirmek için tasarlandı:

> [!IMPORTANT]
> **Sıfır Bulut Maliyeti · Sıfır API Anahtarı · Tam Şeffaflık**
> Tüm LLM çağrıları, vektör embedding'leri, ajan araç döngüleri, sesli asistan ve donanım benchmark'ları doğrudan kendi bilgisayarındaki **Ollama** ve yerel GPU/CPU üzerinde çalışır.

| Klasik AI Eğitimleri | ⚡ LocalAI Engineering Lab |
|---|---|
| Dağınık Jupyter notebook'ları ve kopuk teoriler | **7 sekmeli tek Web Çalışma Masası** + **20+ REST API** + **Birleşik CLI** |
| Ham ve anlaşılması zor JSON terminal çıktıları | **Rehberli Çıktı Sistemi:** Her ekranda *"🎯 Nereye Odaklanmalısın?"*, vurgu kartları ve `//` satır içi açıklamalar |
| Kara kutu ajan framework'leri | Önce **sıfırdan saf Python Recursive Agent**, sonra **SQLite Checkpoint + Human-in-the-Loop StateGraph** ve **3-Ajanlı Crew** |
| Sadece sözel Fine-Tuning ve VRAM anlatımı | Gerçek **NumPy SVD / LoRA / DoRA / PiSSA** matris hesabı, **KV Cache duvarı**, **MoE vs Dense Roofline** ve canlı `tok/s` ölçümü |

> [!TIP]
> **Rehberli Öğrenme Arayüzü:** Uygulamadaki her buton çalıştırıldığında karmaşık JSON yığınları yerine önce **"🎯 Nereye Odaklanmalısın?"** özetini, renkli metrik kartlarını ve **satır satır `//` açıklama yorumlu çıktıları** gösterir. İsteyen geliştiriciler tek tıkla **"🔎 Ham JSON Çıktısını Gör"** bölümünü açabilir.

---

## 📸 8 Canlı Ekran Görüntüsü ile Adım Adım Rehber

Aşağıdaki **8 yüksek çözünürlüklü (Retina @2x) ekran görüntüsü**, yerel ortamda çalışan canlı sistemden (**Windows 11 · NVIDIA GeForce RTX 3050 Ti Laptop 4 GB VRAM · Ollama `llama3.2:latest` + `nomic-embed-text:latest` + `mistral:latest`**) alınmıştır. Her sekmede **ne yapman gerektiğini** ve **nereye odaklanman gerektiğini** aşağıda görebilirsin.

---

### 🖥️ Ana Sayfa — Genel Bakış, Donanım Algılama & Canlı Ollama Benchmark
- **👉 Ne yapmalısın?** Üstteki sistem rozetlerinden GPU/VRAM ve Ollama durumunu doğrula, bir yerel model seçip **`Benchmark Başlat`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** **`decode_tok_per_sec`** (yazma hızı) asıl akıcılık ölçütüdür; **`prefill_tok_per_sec`** (okuma hızı) paralel çalıştığı için her zaman daha yüksektir. 4 GB VRAM'e sığan `llama3.2:latest` (1.88 GB) ile RAM'e taşan `mistral:latest` (4.07 GB) arasındaki hız farkını canlı karşılaştırabilirsin.

<img src="docs/screenshots/01_genel_donanim_benchmark.png" alt="Genel Bakış ve Açıklamalı Canlı Ollama Benchmark" width="98%"/>

---

### 💬 1. Sayfa — LLM Temelleri: Saf HTTP İsteği & Stateless vs Stateful Canlı Kanıtı
- **👉 Ne yapmalısın?** Solda **`JSON İstek Gönder`** veya **`Canlı Stream Başlat`** ile saf `/api/chat` çağrısını izle. Sağda bir bilgi yazıp **`Deneyi Çalıştır`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** Sağ paneldeki **Tur 2 (Stateless ❌)** ile **Tur 3 (Stateful ✅)** farkına bak: geçmiş gönderilmeden sorulduğunda model **`"I don't know."`** diyerek unutur; konuşma geçmişi tekrar gönderildiğinde ise eksiksiz hatırlar. LLM'lerin dahili hafızası olmadığı canlı olarak kanıtlanır.

<img src="docs/screenshots/02_llm_temelleri_stateless.png" alt="LLM Temelleri ve Stateless vs Stateful Kanıtı" width="98%"/>

---

### 🤖 2. Sayfa — Sıfırdan Recursive Tool-Calling Agent, StateGraph (HITL) & 3-Ajanlı Crew
- **👉 Ne yapmalısın?** Üstte **`Recursive Ajanı Çalıştır`** diyerek ajanın kendi kendine araç seçmesini izle. Alt solda **Human-in-the-Loop** kutusunu işaretleyip **`Workflow Başlat`** de, durunca **`✅ Onayla & Devam Et`** ile devam ettir. Alt sağda **`Ekibi Çalıştır`** ile `Researcher → Engineer → Reviewer` akışını dene.
- **🎯 Nereye odaklanmalısın?** Üstte ajanın framework olmadan `plan_finetuning` aracını kendi seçip **2 adımda** yanıt üretmesine; altta ise StateGraph'ın `inference_specialist` düğümünden sonra **`waiting_human_approval`** durumunda SQLite checkpoint'e kaydedilip insan onayı beklemesine odaklan.

<img src="docs/screenshots/03_recursive_agent_workflow.png" alt="Recursive Tool-Calling Agent ve StateGraph Human-in-the-Loop" width="98%"/>

---

### 📚 3. Sayfa — Embeddings & Hibrit RAG (Qdrant + Local Cosine)
- **👉 Ne yapmalısın?** Solda **`Varsayılan 4 Rehberi İndeksle`** butonuna bas (veya kendi özel notunu ekleyip **`Metni İndeksle`** de). Sonra sağda **`RAG ile Sor`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** 4 teknik rehberin `nomic-embed-text` ile **21 anlamsal parçaya (768 boyutlu vektör)** ayrılıp indekslendiğine ve sağdaki yanıtta modelin ezberden değil, **Cosine Similarity skoru (örn. `0.638`)** en yüksek gerçek kaynak parçalarından cevap ürettiğine bak.

<img src="docs/screenshots/04_rag_vektor_arama.png" alt="RAG Vektör İndeksleme ve Kaynaklı Anlamsal Arama" width="98%"/>

---

### 🎙️ 4. Sayfa — Yerel Sesli Asistan (STT → Ajan+RAG → Markdown Temizleme → TTS)
- **👉 Ne yapmalısın?** **`🎤 Mikrofonla Konuş (TR)`** ile doğrudan Türkçe konuş veya metin kutusundan **`Yazılı Metni Sesli Yanıtla`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** Sorunun arka planda **`search_knowledge_base`** aracıyla yerel RAG bilgisini çektiğine, ardından `sanitize_for_speech` ile `**`, `#` gibi Markdown işaretlerinin temizlenip doğal sesli okumaya uygun **`spoken_text`** metnine dönüştürüldüğüne bak.

<img src="docs/screenshots/08_sesli_asistan.png" alt="Yerel Sesli Asistan STT Ajan RAG ve TTS Boru Hattı" width="98%"/>

---

### 🎯 5. Sayfa — Fine-Tuning Lab: QDoRA VRAM Planlayıcı & Canlı NumPy LoRA/DoRA/PiSSA Matematiği
- **👉 Ne yapmalısın?** Solda `Qwen/Qwen3-0.6B` + `QDoRA` seçip **`Planı & Kodu Üret`** de, ardından yöntemi **`Full Fine-Tuning`** yapıp VRAM'in nasıl fırladığını karşılaştır. Sağda **`Matris Matematiğini Çalıştır`** ve **`ChatML & RLAIF Veri Setini İncele`** butonlarını dene.
- **🎯 Nereye odaklanmalısın?** `Qwen3-0.6B QDoRA` eğitiminin sadece **0.7 GB VRAM** (ağırlıkların yalnızca **%0.631**'i) ile 4 GB RTX 3050 Ti GPU'ya sığdığına ve sağda `512×512` matriste **%96.88 parametre azalması** ile PiSSA SVD'nin ilk 8 bileşende **%59.37 spektral enerji** yakaladığına odaklan.

<img src="docs/screenshots/05_finetuning_lab_lora_dora_pissa.png" alt="Fine-Tuning Lab VRAM Planlayıcı ve Canlı NumPy Matematiği" width="98%"/>

---

### ⚡ 6. Sayfa — LLM Inference Fiziği: KV Cache Duvarı, Roofline (MoE vs Dense) & Sistem-1 Karar Motoru
- **👉 Ne yapmalısın?** Sol üstte `qwen3-8b`, `32768` token, `fp16` ile hesapla; sonra `int4` veya `turboquant-2bit` seçip farkı gör. Sağ üstte **Aktif Oran** değerini `0.1` (MoE) yerine `1.0` (Dense) yapıp hız düşüşünü gör. Altta **`Karar Ver`** ile sıfır format hatalı JSON sınıflandırmayı test et.
- **🎯 Nereye odaklanmalısın?** 32K bağlamda **tek sohbetin yalnızca KV Cache için 4.83 GB VRAM** yediğine, PagedAttention'ın bellek israfını **%60'tan %0.024'e** indirdiğine, MoE mimarisinin aynı GPU'da Dense modele göre **5.98x daha hızlı** çalıştığına ve Sistem-1 motorunun yalnızca **26 token** ile geçerli JSON kararı verdiğine bak.

<img src="docs/screenshots/06_inference_kv_roofline.png" alt="LLM Inference Fiziği KV Cache Roofline ve Sistem-1 Karar Motoru" width="98%"/>

---

### 📘 OpenAPI 3.1 / Swagger Etkileşimli API Dokümantasyonu (`/docs`)
Projenin tüm **20+ REST uç noktası** otomatik üretilen standart Swagger arayüzünden doğrudan test edilebilir.

<img src="docs/screenshots/07_fastapi_openapi_docs.png" alt="FastAPI OpenAPI Swagger Dokümantasyonu" width="98%"/>

---

## 🏗️ Sistem Mimarisi

```mermaid
flowchart TD
    subgraph Client["🖥️ İstemci Katmanı"]
        WEB["Web Çalışma Masası<br/>(7 Sekme + Rehberli Çıktı UI)"]
        CLI["Birleşik CLI<br/>(python -m local_ai_studio)"]
        DOCS["OpenAPI / Swagger (/docs)"]
    end

    subgraph Core["🤖 Çekirdek & Ajan Katmanı"]
        HTTP["1. Saf HTTP Ollama Client<br/>Chat, Streaming, Stateless Kanıtı, Sliding Window"]
        REC["2. Recursive Tool-Calling Agent<br/>Sıfırdan Özyinelemeli Döngü + Adım İzi"]
        GRAPH["3a. StateGraph Engine<br/>Koşullu Yönlendirme + SQLite Checkpointer + HITL"]
        CREW["3b. Multi-Agent Crew<br/>Researcher -> Engineer -> Reviewer (İzole Bağlam)"]
        VOICE["5. Voice Pipeline<br/>Web Speech STT -> Agent+RAG -> TTS / SAPI"]
    end

    subgraph Engines["⚙️ Bilgi, Eğitim & Fizik Motorları"]
        RAG["4. RAG Pipeline<br/>Chunking + 768d Embeddings + Cosine Search"]
        FT["6. Fine-Tuning Lab<br/>NumPy LoRA/DoRA/PiSSA + VRAM Planlayıcı<br/>+ PEFT/TRL Script & Ollama Modelfile"]
        INF["7. LLM Inference Lab<br/>KV Cache Wall + Roofline/Cluster<br/>+ Sistem-1 Karar Motoru + Live Benchmark"]
        TOOLS["Shared Tool Registry (5 Araç)"]
    end

    subgraph Infra["🧱 Yerel Servisler & Altyapı"]
        OLLAMA[("Ollama REST API :11434<br/>llama3.2 · mistral · nomic-embed-text")]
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

## 🧩 8 Mühendislik Sütunu

| # | Modül | Ana Dosyalar | Ne Öğretir / Ne Yapar? |
|---|---|---|---|
| **1** | **Saf HTTP LLM Çekirdeği** | `src/local_ai_studio/core/ollama_client.py`<br/>`infra/rest_api_examples.ps1` | SDK'sız `/api/chat`, NDJSON token streaming, 3 turlu **Stateless vs Stateful** kanıtı, `ConversationMemory` sliding-window bellek yönetimi. |
| **2** | **Recursive Tool-Calling Agent** | `src/local_ai_studio/agents/recursive_agent.py`<br/>`src/local_ai_studio/agents/tools.py` | Framework'süz özyinelemeli araç çağırma döngüsü + 5 gerçek araç (`search_knowledge_base`, `calculate_kv_cache`, `predict_decode_speed`, `plan_finetuning`, `inspect_local_hardware`). |
| **3** | **StateGraph (HITL) & Crew** | `src/local_ai_studio/agents/state_graph.py`<br/>`src/local_ai_studio/agents/multi_agent.py` | `router → specialist → (HITL SQLite Checkpoint) → reviewer` graf motoru ve bağlam izolasyonlu 3-ajanlı `Researcher → Engineer → Reviewer` ekibi. |
| **4** | **Embeddings & Hibrit RAG** | `src/local_ai_studio/rag/pipeline.py`<br/>`src/local_ai_studio/rag/vector_store.py` | Örtüşmeli metin parçalama (`650/120`), `nomic-embed-text` (768d), Docker Qdrant açıksa Qdrant'a, kapalıysa dahili **Local Cosine JSON** deposuna otomatik geçiş. |
| **5** | **Yerel Sesli Asistan** | `src/local_ai_studio/voice/voice_pipeline.py` | Tarayıcı Web Speech API (`tr-TR`) → `RecursiveAgent` + RAG → Markdown temizleme (`sanitize_for_speech`) → Tarayıcı TTS / Windows SAPI. |
| **6** | **Fine-Tuning Lab** | `src/local_ai_studio/finetuning/lora_math.py`<br/>`planner.py` · `dataset_tools.py` · `configs/` | Canlı NumPy **LoRA / DoRA / PiSSA (SVD)** hesabı, GPU VRAM planlayıcı, otomatik **PEFT + TRL** eğitim kodu, Ollama `Modelfile`, ChatML & **RLAIF** veri seti, 4 GB RTX 3050 Ti için `llamafactory_rtx3050ti.yaml`. |
| **7** | **LLM Inference Fiziği** | `src/local_ai_studio/inference/kv_cache.py`<br/>`roofline.py` · `decision_engine.py` · `benchmark.py` | KV Cache duvarı & PagedAttention, Roofline bant genişliği (MoE vs Dense, Pipeline & Tensor Parallel TCP/RDMA), Sistem-1 JSON karar motoru, canlı `nvidia-smi` + Ollama benchmark. |
| **8** | **7/24 Uzak Geliştirme Sunucusu** | `infra/wsl-remote-setup.sh`<br/>`infra/tmux-ai-farm.sh` · `docker-compose.yml` | WSL2 Ubuntu + `systemd` + sıfır port açmalı **Tailscale VPN** + kalıcı **`tmux`** AI çalışma çiftliği kurulum şablonları. |

### StateGraph + Human-in-the-Loop Akışı
```mermaid
flowchart LR
    START((Başlangıç)) --> ROUTER["router"]
    ROUTER -->|"KV / VRAM / MoE"| INF["inference_specialist"]
    ROUTER -->|"LoRA / DoRA / Quant"| FT["finetune_specialist"]
    ROUTER -->|"Genel / RAG"| RAGN["rag_specialist"]
    INF & FT & RAGN --> HITL{"⏸️ Human-in-the-Loop<br/>(SQLite Checkpoint)"}
    HITL -->|"✅ Onayla & Devam Et"| REV["reviewer"]
    REV --> END((Bitiş))
```

---

## 🚀 3 Adımda Hızlı Başlangıç

### Ön Koşullar
- **Python 3.11+**
- **[Ollama](https://ollama.com/)** (yerel LLM & Embedding sunucusu)
- *(Opsiyonel)* Qdrant vektör veritabanı için **Docker Desktop**

### Adım 1 — Yerel Ollama Modellerini İndir
```powershell
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

### Adım 2 — Depoyu Klonla ve Sanal Ortamı Kur
```powershell
git clone https://github.com/hndnacar/local-ai-engineering-lab.git
cd local-ai-engineering-lab

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e . --no-deps
```

### Adım 3 — Web Çalışma Masasını Başlat
```powershell
python -m local_ai_studio serve --host 127.0.0.1 --port 8500
```

Tarayıcıda aç:
- **Web Çalışma Masası:** `http://127.0.0.1:8500`
- **Swagger / OpenAPI Dokümantasyonu:** `http://127.0.0.1:8500/docs`

> [!NOTE]
> **Qdrant isteğe bağlıdır:** İstersen `docker compose up -d` ile Qdrant'ı başlatabilirsin; başlatmazsan sistem otomatik olarak sıfır kurulumlu **Local Cosine JSON** vektör deposuyla eksiksiz çalışır. Ayrıca Fine-Tuning ve Inference fizik hesaplayıcıları Ollama kapalıyken bile anında çalışır.

---

## 🔌 REST API ve CLI Rehberi

<details>
<summary><b>📡 Tüm REST API Uç Noktaları Kataloğu (21 Endpoint — Açmak için tıkla)</b></summary>

| Metod | Uç Nokta | Açıklama |
|---|---|---|
| `GET` | `/` | 7 sekmeli rehberli Web Çalışma Masası |
| `GET` | `/api/health` | GPU, Ollama modelleri, RAG backend ve preset durumu |
| `POST` | `/api/llm/chat` | Saf HTTP `/api/chat` çağrısı + hız metrikleri + ham istek yükü |
| `POST` | `/api/llm/stream` | Gerçek zamanlı token akışı (`StreamingResponse`) |
| `POST` | `/api/llm/stateless-demo` | 3 turlu Stateless vs Stateful canlı kanıtı |
| `POST` | `/api/agents/recursive` | Sıfırdan manuel özyinelemeli araç çağıran ajan |
| `POST` | `/api/agents/workflow/invoke` | StateGraph çalıştırma (opsiyonel HITL duraklatma) |
| `POST` | `/api/agents/workflow/resume` | SQLite checkpoint'ten insan onayı ile devam ettirme |
| `GET` | `/api/agents/workflow/checkpoints` | Kayıtlı workflow thread listesi |
| `POST` | `/api/agents/crew` | 3-Ajanlı ekip (`Researcher → Engineer → Reviewer`) |
| `POST` | `/api/rag/ingest-default` | `data/knowledge_base/` dokümanlarını vektörleştirme |
| `POST` | `/api/rag/ingest-text` | Özel metni parçalayıp vektör deposuna ekleme |
| `POST` | `/api/rag/ask` | Anlamsal arama + Cosine skorlu kaynaklı RAG cevabı |
| `POST` | `/api/voice/turn` | Sesli asistan konuşma turu (`spoken_text` + araç izi) |
| `POST` | `/api/finetune/plan` | VRAM hesabı + Quantization tablosu + PEFT script + Modelfile |
| `POST` | `/api/finetune/math` | Canlı NumPy LoRA / DoRA / PiSSA (SVD) matris deneyi |
| `GET` | `/api/finetune/dataset` | ChatML veri seti doğrulama + RLAIF tercih çiftleri |
| `POST` | `/api/inference/kv-cache` | KV Cache duvarı, GPU kapasitesi ve PagedAttention raporu |
| `POST` | `/api/inference/roofline` | Bellek bant genişliği & küme `tok/s` simülasyonu |
| `POST` | `/api/inference/decide` | Sistem-1 yapılandırılmış JSON sınıflandırma/karar motoru |
| `POST` | `/api/inference/benchmark` | Yerel Ollama üzerinde canlı `prefill` ve `decode tok/s` testi |

</details>

<details>
<summary><b>💻 Komut Satırı (CLI) Hızlı Komutlar (Açmak için tıkla)</b></summary>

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

</details>

<details>
<summary><b>📂 Proje Dizin Yapısı (Açmak için tıkla)</b></summary>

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
├── docs/screenshots/                  # 8 adet canlı Retina (@2x) ekran görüntüsü
├── infra/
│   ├── rest_api_examples.ps1          # Saf HTTP PowerShell REST örnekleri
│   ├── tmux-ai-farm.sh                # 7/24 kalıcı tmux oturum başlatıcı
│   └── wsl-remote-setup.sh            # WSL2 + systemd + Tailscale + SSH kurulum betiği
├── src/local_ai_studio/
│   ├── config.py                      # Merkezi ayarlar (Ollama, Qdrant, dosya yolları)
│   ├── cli.py                         # Birleşik komut satırı arayüzü
│   ├── core/ollama_client.py          # Saf HTTP client, streaming, stateless deneyi
│   ├── agents/                        # Recursive Agent, StateGraph (HITL), Multi-Agent Crew, Tools
│   ├── rag/                           # Qdrant + Local Cosine Vector Store & RAG Pipeline
│   ├── voice/voice_pipeline.py        # STT -> Agent+RAG -> Markdown Temizleme -> TTS
│   ├── finetuning/                    # NumPy LoRA/DoRA/PiSSA, VRAM Planner, ChatML/RLAIF
│   ├── inference/                     # KV Cache, Roofline, Sistem-1 Decision Engine, Benchmark
│   └── web/                           # FastAPI REST API + Rehberli 7-Sekmeli Web UI
├── tests/                             # Otomatik birim & FastAPI entegrasyon testleri
├── docker-compose.yml                 # Opsiyonel Qdrant vektör veritabanı servisi
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

</details>

---

## 📊 Ölçülen Canlı Donanım Benchmark Sonuçları

Test ortamı: **Windows 11 · NVIDIA GeForce RTX 3050 Ti Laptop (4 GB VRAM) · 16 GB RAM · Yerel Ollama**

| Test Senaryosu | Model / Motor | Canlı Ölçülen Sonuç |
|---|---|---|
| **Canlı Benchmark (Hızlı Model)** | `llama3.2:latest` (3.2B Q4_K_M · 1.88 GB) | **43.78 tok/s** prefill · **10.52 tok/s** decode |
| **Canlı Benchmark (Büyük Model)** | `mistral:latest` (7.2B Q4_K_M · 4.07 GB) | **23.24 tok/s** prefill · **6.84 tok/s** decode *(4 GB VRAM aşıldığı için RAM offload etkisi)* |
| **RAG İndeksleme & Arama** | `nomic-embed-text:latest` (768d) | 4 Markdown rehber → **21 parça**, en iyi Cosine skoru **0.638** |
| **Recursive Tool-Calling Agent** | `llama3.2:latest` + `plan_finetuning` | **2 adımda** özerk araç çağrısı → `Qwen3-0.6B QDoRA` = **0.70 GB VRAM** (4 GB GPU'ya sığar ✅) |
| **NumPy PEFT Matematiği** | `512×512`, `rank=8` | **%96.88 parametre azalması** (`262.144 → 8.192`) · PiSSA **%59.37** spektral enerji |
| **KV Cache & Roofline Fiziği** | `qwen3-8b` (32K FP16) & `30B MoE` vs `27B Dense` | 32K KV = **4.83 GB** · PagedAttention israfı **%0.024** · MoE hız avantajı **5.98x** |

---

## 🧪 Testler ve CI/CD

Tüm birim ve FastAPI entegrasyon testleri dış Ollama/Qdrant servisine ihtiyaç duymadan deterministik olarak çalışır:

```powershell
pytest -v
```

- `tests/test_core_and_rag.py` — Sliding-window bellek, metin parçalama, Cosine vektör deposu ve RAG hattı.
- `tests/test_agents.py` — Recursive Agent araç döngüsü, StateGraph SQLite Checkpointer + HITL durdur/devam ettir, Multi-Agent Crew ve Voice Markdown temizleyici.
- `tests/test_finetuning_inference_api.py` — NumPy LoRA/DoRA/PiSSA SVD matematiği, VRAM planlayıcı, Quantization tablosu, KV Cache duvarı, Roofline (MoE vs Dense & TCP vs RDMA) ve FastAPI uçları.

Her `push` ve `pull_request` işleminde [`.github/workflows/ci.yml`](.github/workflows/ci.yml) Python 3.11 ve 3.12 üzerinde otomatik `pytest` çalıştırır.

---

## 🙌 Kaynak, İlham ve Lisans

- Bu çalışma masasının teknik kapsamı ve öğrenme felsefesi [Beyhan MEYRALI](https://github.com/beyhanmeyrali)'nın açık kaynaklı [all-about-ai](https://github.com/beyhanmeyrali/all-about-ai) deposundan esinlenerek uçtan uca tek bir yerel mühendislik uygulamasına dönüştürülmüştür.
- **Lisans:** [MIT License](LICENSE)
