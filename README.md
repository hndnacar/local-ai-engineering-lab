<div align="center">

# ⚡ LocalAI Engineering Lab

### API Anahtarsız · %100 Yerel · Uçtan Uca Yapay Zekâ Mühendisliği Çalışma Masası

**Saf HTTP LLM Çekirdeği · Sıfırdan Recursive Ajan · StateGraph (HITL) & Multi-Agent Crew · Qdrant/Cosine RAG · Yerel Sesli Asistan · Fine-Tuning (LoRA/DoRA/QDoRA/PiSSA) · LLM Inference Fiziği · Docker & Uzak AI Sunucusu**

[![CI](https://github.com/hndnacar/local-ai-engineering-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hndnacar/local-ai-engineering-lab/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/Version-v1.1.0-6366f1?style=flat-square)](CHANGELOG.md)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20100%25%20Local-000000?style=flat-square)](https://ollama.com/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20%2B%20Cosine-DC244C?style=flat-square)](https://qdrant.tech/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](Dockerfile)
[![Code style: Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64?style=flat-square&logo=ruff&logoColor=black)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

<p>
  <a href="#-neden-bu-projeyi-yaptık">Neden Bu Proje?</a> •
  <a href="#-8-canlı-ekran-görüntüsü-ile-adım-adım-rehber">Canlı Ekranlar</a> •
  <a href="#-sistem-mimarisi">Mimari</a> •
  <a href="#-8-mühendislik-sütunu">8 Sütun</a> •
  <a href="#-hızlı-başlangıç">Kurulum & Docker</a> •
  <a href="#-rest-api-ve-cli-rehberi">API & CLI</a> •
  <a href="#-ölçülen-canlı-donanım-benchmark-sonuçları">Benchmark</a> •
  <a href="#-testler-ve-cicd">Testler</a>
</p>

<img src="docs/screenshots/01_genel_donanim_benchmark.png" alt="LocalAI Engineering Lab Ana Ekran ve Canlı Açıklamalı Benchmark" width="98%"/>

</div>

---

## 🎯 Neden Bu Projeyi Yaptık?

Modern yapay zekâ kaynaklarının çoğu ya **"şu kütüphaneyi import et ve çalıştır"** seviyesinde kara kutu kalır ya da birbirinden kopuk onlarca not defterine dağılır. **LocalAI Engineering Lab**, modern AI mühendisliğinin 8 ana sütununu **tek bir çalışan, etkileşimli ve %100 yerel mühendislik platformunda** birleştirir:

> [!IMPORTANT]
> **Sıfır Bulut Maliyeti · Sıfır API Anahtarı · Tam Mühendislik Şeffaflığı**
> Tüm LLM çağrıları, 768 boyutlu embedding vektörleri, ajan araç döngüleri, sesli asistan, fine-tuning matematiği ve donanım benchmark'ları doğrudan kendi bilgisayarındaki **Ollama** ve yerel GPU/CPU üzerinde çalışır.

| Klasik AI Eğitimleri | ⚡ LocalAI Engineering Lab (`v1.1.0`) |
|---|---|
| Dağınık Jupyter notebook'ları ve kopuk teoriler | **7 sekmeli Web Çalışma Masası** + **21 REST API** + **`local-ai-lab` CLI** + **Docker** |
| Ham ve anlaşılması zor JSON terminal çıktıları | **Rehberli Türkçe Çıktı Sistemi:** Her ekranda *"🎯 Nereye Odaklanmalısın?"*, metrik kartları ve `//` satır içi açıklamalar |
| Kara kutu ajan framework'leri | Önce **sıfırdan saf Python Recursive Agent**, sonra **SQLite Checkpoint + HITL StateGraph** ve **3-Ajanlı Crew** |
| Sadece sözel Fine-Tuning ve VRAM anlatımı | Canlı **NumPy SVD / LoRA / DoRA / PiSSA** matris hesabı, **KV Cache duvarı**, **MoE vs Dense Roofline** ve gerçek `tok/s` ölçümü |
| Kırılgan demo script'leri | Otomatik **`.env` yükleyici**, **LLaMA-Factory Qwen3** paketi, **Ruff + Python 3.11–3.13 CI** ve **deterministik test paketi** |

> [!TIP]
> **✨ `v1.1.0` ile Neler Yeni?**
> - **Otomatik `.env` Yükleyici & Port Tutarlılığı:** `.env.example` → `.env` kopyalandığında `APP_HOST`, `APP_PORT`, `OLLAMA_TIMEOUT` ve model ayarları ek bağımlılık olmadan otomatik okunur.
> - **Canlı Paylaşımlı RAG + Sesli Asistan İyileştirmesi:** RAG sekmesinden eklenen yeni notlar sunucu yeniden başlatılmadan Recursive Agent ve Sesli Asistan tarafından anında kullanılır; Sesli Asistan kendi kısa/Markdown'sız sistem istemini korur.
> - **HITL Uzman Taslağı & Özel Geri Bildirim:** StateGraph insan onayı beklerken uzman taslağını (`draft_context`) canlı gösterir ve Reviewer'a kendi geri bildirim notunu göndermene izin verir.
> - **Tam Docker Desteği & Yeni CLI Komutları:** `Dockerfile`, `docker-compose.yml` (`--profile full`), `decide`, `voice`, `workflow --hitl`, `roofline --nodes/--layers/--latency`.
> - **LLaMA-Factory Hazır Veri Seti & 5. Bilgi Rehberi:** `dataset_info.json` + **16 çift dilli (EN/TR) ChatML örneği** + `05_voice_assistant_and_platform_guide.md`. Tüm detaylar için [CHANGELOG.md](CHANGELOG.md).

---

## 📸 8 Canlı Ekran Görüntüsü ile Adım Adım Rehber

Aşağıdaki **8 yüksek çözünürlüklü (Retina @2x) ekran görüntüsü**, yerel ortamda çalışan canlı sistemden (**Windows 11 · NVIDIA GeForce RTX 3050 Ti Laptop 4 GB VRAM · Ollama `llama3.2:latest` + `nomic-embed-text:latest` + `mistral:latest`**) alınmıştır.

---

### 🖥️ Ana Sayfa — Genel Bakış, Donanım Algılama & Canlı Ollama Benchmark
- **👉 Ne yapmalısın?** Üstteki sistem rozetlerinden GPU/VRAM, Ollama ve RAG durumunu doğrula, bir yerel model seçip **`Benchmark Başlat`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** **`decode_tok_per_sec`** (yazma hızı) asıl akıcılık ölçütüdür; **`prefill_tok_per_sec`** (okuma hızı) paralel çalıştığı için her zaman daha yüksektir. 4 GB VRAM'e sığan `llama3.2:latest` (1.88 GB) ile RAM'e taşan `mistral:latest` (4.07 GB) arasındaki hız farkını canlı karşılaştırabilirsin.

<img src="docs/screenshots/01_genel_donanim_benchmark.png" alt="Genel Bakış ve Açıklamalı Canlı Ollama Benchmark" width="98%"/>

---

### 💬 1. Sayfa — LLM Temelleri: Saf HTTP İsteği & Stateless vs Stateful Canlı Kanıtı
- **👉 Ne yapmalısın?** Solda **`JSON İstek Gönder`** veya **`Canlı Stream Başlat`** ile saf `/api/chat` çağrısını izle. Sağda istediğin herhangi bir özel bilgiyi yazıp **`Deneyi Çalıştır`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** Sağ paneldeki **Tur 2 (Stateless ❌)** ile **Tur 3 (Stateful ✅)** farkına bak: geçmiş gönderilmeden sorulduğunda model **`"I don't know."`** diyerek unutur; konuşma geçmişi tekrar gönderildiğinde eksiksiz hatırlar. LLM'lerin dahili hafızası olmadığı canlı kanıtlanır.

<img src="docs/screenshots/02_llm_temelleri_stateless.png" alt="LLM Temelleri ve Stateless vs Stateful Kanıtı" width="98%"/>

---

### 🤖 2. Sayfa — Sıfırdan Recursive Tool-Calling Agent, StateGraph (HITL) & 3-Ajanlı Crew
- **👉 Ne yapmalısın?** Üstte **`Recursive Ajanı Çalıştır`** diyerek ajanın kendi kendine araç seçmesini izle. Alt solda **Human-in-the-Loop** kutusunu işaretleyip **`Workflow Başlat`** de; durakladığında uzman taslağını incele, kendi onay notunu yazıp **`✅ Onayla & Devam Et`** ile devam ettir. Alt sağda **`Ekibi Çalıştır`** ile `Researcher → Engineer → Reviewer` akışını dene.
- **🎯 Nereye odaklanmalısın?** Üstte ajanın framework olmadan `plan_finetuning` aracını özerk seçip **2 adımda** yanıt üretmesine; altta ise StateGraph'ın `inference_specialist` düğümünden sonra **`waiting_human_approval`** durumunda SQLite checkpoint'e kaydedilip insan onayı beklemesine odaklan.

<img src="docs/screenshots/03_recursive_agent_workflow.png" alt="Recursive Tool-Calling Agent ve StateGraph Human-in-the-Loop" width="98%"/>

---

### 📚 3. Sayfa — Embeddings & Hibrit RAG (Qdrant + Local Cosine)
- **👉 Ne yapmalısın?** Solda **`Varsayılan 5 Rehberi İndeksle`** butonuna bas (veya kendi özel notunu ekleyip **`Metni İndeksle`** de — eklediğin not anında Ajan ve Sesli Asistan tarafından da kullanılabilir!). Sonra sağda **`RAG ile Sor`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** Teknik rehberlerin `nomic-embed-text` ile **768 boyutlu vektörlere** ayrılıp indekslendiğine ve sağdaki yanıtta modelin ezberden değil, **Cosine Similarity skoru** en yüksek gerçek kaynak parçalarından alıntı yaparak cevap ürettiğine bak.

<img src="docs/screenshots/04_rag_vektor_arama.png" alt="RAG Vektör İndeksleme ve Kaynaklı Anlamsal Arama" width="98%"/>

---

### 🎙️ 4. Sayfa — Yerel Sesli Asistan (STT → Ajan+RAG → Markdown Temizleme → TTS)
- **👉 Ne yapmalısın?** **`🎤 Mikrofonla Konuş (TR)`** ile doğrudan Türkçe konuş veya metin kutusundan **`Yazılı Metni Sesli Yanıtla`** butonuna bas.
- **🎯 Nereye odaklanmalısın?** Sorunun arka planda paylaşımlı **`search_knowledge_base`** aracıyla yerel RAG bilgisini çektiğine, ardından `sanitize_for_speech` ile `**`, `#` ve kod blokları temizlenip doğal sesli okumaya uygun **`spoken_text`** metnine dönüştürüldüğüne bak.

<img src="docs/screenshots/08_sesli_asistan.png" alt="Yerel Sesli Asistan STT Ajan RAG ve TTS Boru Hattı" width="98%"/>

---

### 🎯 5. Sayfa — Fine-Tuning Lab: QDoRA VRAM Planlayıcı & Canlı NumPy LoRA/DoRA/PiSSA Matematiği
- **👉 Ne yapmalısın?** Solda `Qwen/Qwen3-0.6B` + `QDoRA` seçip **`Planı & Kodu Üret`** de, ardından yöntemi **`Full Fine-Tuning`** yapıp VRAM'in nasıl fırladığını ve otomatik üretilen TRL kodunun nasıl değiştiğini karşılaştır. Sağda **`Matris Matematiğini Çalıştır`** ve **`ChatML & RLAIF Veri Setini İncele`** butonlarını dene.
- **🎯 Nereye odaklanmalısın?** `Qwen3-0.6B QDoRA` eğitiminin yalnızca **0.70 GB VRAM** (toplam ağırlıkların yalnızca **%0.631**'i) ile 4 GB RTX 3050 Ti GPU'ya sığdığına ve sağda `512×512` matriste **%96.88 parametre azalması** ile PiSSA SVD'nin ilk 8 bileşende **%59.37 spektral enerji** yakaladığına odaklan.

<img src="docs/screenshots/05_finetuning_lab_lora_dora_pissa.png" alt="Fine-Tuning Lab VRAM Planlayıcı ve Canlı NumPy Matematiği" width="98%"/>

---

### ⚡ 6. Sayfa — LLM Inference Fiziği: KV Cache Duvarı, Roofline (MoE vs Dense) & Sistem-1 Karar Motoru
- **👉 Ne yapmalısın?** Sol üstte `qwen3-8b`, `32768` token, `fp16` ile hesapla; sonra `int4` veya `turboquant-2bit` seçip farkı gör. Sağ üstte **Aktif Oran** değerini `0.1` (MoE) yerine `1.0` (Dense) yapıp hız düşüşünü gör. Altta **`Karar Ver`** ile sıfır format hatalı JSON sınıflandırmayı test et.
- **🎯 Nereye odaklanmalısın?** 32K bağlamda **tek sohbetin yalnızca KV Cache için 4.83 GB VRAM** yediğine, PagedAttention'ın bellek israfını **%60'tan %0.024'e** indirdiğine, MoE mimarisinin aynı GPU'da Dense modele göre **5.98x daha hızlı** çalıştığına ve Sistem-1 motorunun yalnızca **26 token** ile geçerli JSON kararı verdiğine bak.

<img src="docs/screenshots/06_inference_kv_roofline.png" alt="LLM Inference Fiziği KV Cache Roofline ve Sistem-1 Karar Motoru" width="98%"/>

---

### 📘 OpenAPI 3.1 / Swagger Etkileşimli API Dokümantasyonu (`/docs`)
Projenin tüm **21 REST uç noktası** otomatik üretilen standart Swagger arayüzünden tek tıkla test edilebilir.

<img src="docs/screenshots/07_fastapi_openapi_docs.png" alt="FastAPI OpenAPI Swagger Dokümantasyonu" width="98%"/>

---

## 🏗️ Sistem Mimarisi

```mermaid
flowchart TD
    subgraph Client["🖥️ İstemci Katmanı"]
        WEB["Web Çalışma Masası<br/>(7 Sekme + Rehberli Türkçe UI)"]
        CLI["Birleşik CLI<br/>(local-ai-lab / python -m local_ai_studio)"]
        DOCS["OpenAPI / Swagger (/docs)"]
    end

    subgraph Core["🤖 Çekirdek & Ajan Katmanı"]
        HTTP["1. Saf HTTP Ollama Client<br/>Chat, Streaming, Stateless Kanıtı, Sliding Window"]
        REC["2. Recursive Tool-Calling Agent<br/>Sıfırdan Özyinelemeli Döngü + max_steps"]
        GRAPH["3a. StateGraph Engine<br/>Koşullu Yönlendirme + SQLite Checkpointer + HITL"]
        CREW["3b. Multi-Agent Crew<br/>Researcher -> Engineer -> Reviewer (İzole Bağlam)"]
        VOICE["5. Voice Pipeline<br/>Web Speech STT -> Dedicated Voice Agent -> TTS / SAPI"]
    end

    subgraph Engines["⚙️ Bilgi, Eğitim & Fizik Motorları"]
        RAG["4. Hibrit RAG Pipeline<br/>Chunking + 768d Embeddings + Cosine Search"]
        FT["6. Fine-Tuning Lab<br/>NumPy LoRA/DoRA/PiSSA + VRAM Planlayıcı<br/>+ PEFT/TRL Script & Ollama Modelfile"]
        INF["7. LLM Inference Lab<br/>KV Cache Wall + Roofline/Cluster<br/>+ Sistem-1 Karar Motoru + Live Benchmark"]
        TOOLS["Paylaşımlı Tool Registry (5 Araç)"]
    end

    subgraph Infra["🧱 Yerel Servisler & Altyapı"]
        OLLAMA[("Ollama REST API :11434<br/>llama3.2 · mistral · nomic-embed-text")]
        QDRANT[("Qdrant :6333 (Docker)<br/>veya Local Cosine JSON")]
        SQLITE[("SQLite Checkpoints")]
    end

    WEB & CLI & DOCS --> HTTP & REC & GRAPH & CREW & VOICE & RAG & FT & INF
    REC & VOICE --> TOOLS
    TOOLS --> RAG & FT & INF
    GRAPH <--> SQLITE
    GRAPH & CREW --> RAG
    HTTP & RAG & INF --> OLLAMA
    RAG --> QDRANT
```

### StateGraph + Human-in-the-Loop (HITL) Akışı
```mermaid
flowchart LR
    START((Başlangıç)) --> ROUTER["router"]
    ROUTER -->|"KV / VRAM / MoE"| INF["inference_specialist"]
    ROUTER -->|"LoRA / DoRA / Quant"| FT["finetune_specialist"]
    ROUTER -->|"Genel / RAG"| RAGN["rag_specialist"]
    INF & FT & RAGN --> HITL{"⏸️ Human-in-the-Loop<br/>(Taslak Önizleme + SQLite Checkpoint)"}
    HITL -->|"✅ Onay + Özel Not"| REV["reviewer"]
    REV --> END((Bitiş))
```

---

## 🧩 8 Mühendislik Sütunu

| # | Modül | Ana Dosyalar | Ne Öğretir / Ne Yapar? |
|---|---|---|---|
| **1** | **Saf HTTP LLM Çekirdeği** | `core/ollama_client.py`<br/>`infra/rest_api_examples.ps1` | SDK'sız `/api/chat`, NDJSON token streaming, herhangi bir özel cümleyle 3 turlu **Stateless vs Stateful** kanıtı, `ConversationMemory` sliding-window bellek yönetimi. |
| **2** | **Recursive Tool-Calling Agent** | `agents/recursive_agent.py`<br/>`agents/tools.py` | Framework'süz özyinelemeli araç çağırma döngüsü, `max_steps` koruma mekanizması + 5 gerçek araç (`search_knowledge_base`, `calculate_kv_cache`, `predict_decode_speed`, `plan_finetuning`, `inspect_local_hardware`). |
| **3** | **StateGraph (HITL) & Crew** | `agents/state_graph.py`<br/>`agents/multi_agent.py` | `router → specialist → (HITL Taslak Önizleme + SQLite Checkpoint) → reviewer` graf motoru ve bağlam izolasyonlu 3-ajanlı `Researcher → Engineer → Reviewer` ekibi. |
| **4** | **Embeddings & Hibrit RAG** | `rag/pipeline.py`<br/>`rag/vector_store.py` | Örtüşmeli metin parçalama (`650/120`), `nomic-embed-text` (768d), 5 teknik rehber, Docker Qdrant açıksa Qdrant'a, kapalıysa **Local Cosine JSON** deposuna otomatik geçiş (TTL önbellekli). |
| **5** | **Yerel Sesli Asistan** | `voice/voice_pipeline.py` | Web Speech API (`tr-TR`) → Özel sesli istemli `RecursiveAgent` + paylaşımlı RAG → `sanitize_for_speech` → Tarayıcı TTS / güvenli `$env:` Windows SAPI. |
| **6** | **Fine-Tuning Lab** | `finetuning/lora_math.py`<br/>`planner.py` · `dataset_tools.py` · `configs/` | Canlı NumPy **LoRA / DoRA / PiSSA (SVD)** hesabı, GPU VRAM planlayıcı, otomatik **PEFT / Full TRL** eğitim kodu, Ollama `Modelfile`, **16 örneklik çift dilli ChatML** + **RLAIF** veri seti, LLaMA-Factory `dataset_info.json` ve `llamafactory_rtx3050ti.yaml`. |
| **7** | **LLM Inference Fiziği** | `inference/kv_cache.py`<br/>`roofline.py` · `decision_engine.py` · `benchmark.py` | KV Cache duvarı & PagedAttention, Roofline bant genişliği (MoE vs Dense, Pipeline & Tensor Parallel TCP/RDMA), Sistem-1 JSON Schema karar motoru, canlı `nvidia-smi` + Ollama benchmark. |
| **8** | **7/24 Uzak Sunucu & Docker** | `Dockerfile` · `docker-compose.yml`<br/>`infra/wsl-remote-setup.sh` · `tmux-ai-farm.sh` | Tek komutlu Docker/Compose kurulumu, WSL2 Ubuntu + `systemd` + sıfır port açmalı **Tailscale VPN** + kalıcı **`tmux`** AI çalışma çiftliği şablonları. |

---

## 🚀 Hızlı Başlangıç

### Ön Koşullar
- **Python 3.11+** (3.11, 3.12 veya 3.13)
- **[Ollama](https://ollama.com/)** (yerel LLM & Embedding sunucusu)
- *(Opsiyonel)* Qdrant veya tam konteyner kurulumu için **Docker Desktop**

### Adım 1 — Yerel Ollama Modellerini İndir
```bash
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

### Adım 2 — Depoyu Klonla ve Kur

**Windows (PowerShell):**
```powershell
git clone https://github.com/hndnacar/local-ai-engineering-lab.git
cd local-ai-engineering-lab

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e . --no-deps
Copy-Item .env.example .env
```

**Linux / macOS / WSL2:**
```bash
git clone https://github.com/hndnacar/local-ai-engineering-lab.git
cd local-ai-engineering-lab

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps
cp .env.example .env
```

### Adım 3 — Web Çalışma Masasını Başlat
```bash
local-ai-lab serve
# Alternatif (port 8000 doluysa örn. 8500 kullan):
python -m local_ai_studio serve --host 127.0.0.1 --port 8500
```

Tarayıcıda aç:
- **Web Çalışma Masası:** `http://127.0.0.1:8000`
- **Swagger / OpenAPI Dokümantasyonu:** `http://127.0.0.1:8000/docs`

### 🐳 Alternatif: Docker Compose ile Tek Komutta Başlat
```bash
# Yalnızca Qdrant vektör veritabanını başlat:
docker compose up -d qdrant

# Hem Qdrant hem de LocalAI Engineering Lab arayüzünü birlikte başlat:
docker compose --profile full up -d --build
```

> [!NOTE]
> **Sıfır Kurulum Esnekliği:** Qdrant tamamen isteğe bağlıdır; çalışmıyorsa sistem otomatik olarak dahili **Local Cosine JSON** deposuyla kesintisiz çalışır. Ayrıca **Fine-Tuning Lab** ve **LLM Inference Fizik** hesaplayıcıları Ollama kapalıyken bile anında sonuç verir.

<details>
<summary><b>⚙️ Ortam Değişkenleri Referansı (<code>.env.example</code> — Açmak için tıkla)</b></summary>

`src/local_ai_studio/config.py`, proje kökündeki `.env` dosyasını harici kütüphane gerektirmeden otomatik yükler:

| Değişken | Varsayılan Değer | Açıklama |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Yerel veya Docker host Ollama REST adresi |
| `OLLAMA_CHAT_MODEL` | `llama3.2:latest` | Varsayılan sohbet / ajan / karar modeli |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text:latest` | RAG için 768d embedding modeli |
| `OLLAMA_TIMEOUT` | `120` | HTTP istek zaman aşımı (saniye) |
| `QDRANT_URL` | `http://localhost:6333` | Opsiyonel Qdrant sunucu adresi |
| `QDRANT_API_KEY` | `qdrant_pass` | Qdrant REST API anahtarı |
| `QDRANT_COLLECTION` | `local_ai_engineering_kb` | Qdrant koleksiyon adı |
| `APP_HOST` | `127.0.0.1` | `local-ai-lab serve` varsayılan dinleme adresi |
| `APP_PORT` | `8000` | `local-ai-lab serve` varsayılan portu |

</details>

---

## 🔌 REST API ve CLI Rehberi

<details>
<summary><b>📡 Tüm REST API Uç Noktaları Kataloğu (21 Endpoint — Açmak için tıkla)</b></summary>

| Metod | Uç Nokta | Açıklama |
|---|---|---|
| `GET` | `/` | 7 sekmeli rehberli Türkçe Web Çalışma Masası |
| `GET` | `/api/health` | Sürüm, GPU, Ollama modelleri, RAG backend ve preset durumu |
| `POST` | `/api/llm/chat` | Saf HTTP `/api/chat` çağrısı + hız metrikleri + ham istek yükü |
| `POST` | `/api/llm/stream` | Gerçek zamanlı NDJSON token akışı (`StreamingResponse`) |
| `POST` | `/api/llm/stateless-demo` | Herhangi bir `secret_fact` ile 3 turlu Stateless vs Stateful kanıtı |
| `POST` | `/api/agents/recursive` | Sıfırdan manuel özyinelemeli araç çağıran ajan (`max_steps` korumalı) |
| `POST` | `/api/agents/workflow/invoke` | StateGraph çalıştırma (opsiyonel HITL duraklatma + taslak önizleme) |
| `POST` | `/api/agents/workflow/resume` | SQLite checkpoint'ten özel insan geri bildirimiyle devam ettirme |
| `GET` | `/api/agents/workflow/checkpoints` | Kayıtlı workflow thread listesi |
| `POST` | `/api/agents/crew` | 3-Ajanlı ekip (`Researcher → Engineer → Reviewer`) |
| `POST` | `/api/rag/ingest-default` | `data/knowledge_base/` (5 rehber) dokümanlarını vektörleştirme |
| `POST` | `/api/rag/ingest-text` | Özel metni parçalayıp canlı paylaşımlı vektör deposuna ekleme |
| `POST` | `/api/rag/ask` | Anlamsal arama + Cosine skorlu kaynaklı RAG cevabı |
| `POST` | `/api/voice/turn` | Sesli asistan konuşma turu (`spoken_text` + araç izi) |
| `POST` | `/api/finetune/plan` | VRAM hesabı + Quantization tablosu + PEFT/Full TRL script + Modelfile |
| `POST` | `/api/finetune/math` | Canlı NumPy LoRA / DoRA / PiSSA (SVD) matris deneyi |
| `GET` | `/api/finetune/dataset` | 16 örneklik ChatML veri seti doğrulama + RLAIF tercih çiftleri |
| `POST` | `/api/inference/kv-cache` | KV Cache duvarı, GPU kapasitesi ve PagedAttention raporu |
| `POST` | `/api/inference/roofline` | Bellek bant genişliği & çoklu düğüm küme `tok/s` simülasyonu |
| `POST` | `/api/inference/decide` | Sistem-1 yapılandırılmış JSON Schema sınıflandırma/karar motoru |
| `POST` | `/api/inference/benchmark` | Yerel Ollama üzerinde canlı `prefill` ve `decode tok/s` testi |

**Örnek `curl` Çağrısı:**
```bash
curl -s -X POST http://127.0.0.1:8000/api/inference/kv-cache \
  -H "Content-Type: application/json" \
  -d '{"preset":"qwen3-8b","seq_len":32768,"dtype":"turboquant-2bit","concurrent":4}'
```

</details>

<details>
<summary><b>💻 Komut Satırı (CLI — <code>local-ai-lab</code> / <code>python -m local_ai_studio</code>)</b></summary>

```bash
# Sürüm, donanım, Ollama ve RAG durumu
local-ai-lab --version
local-ai-lab status

# Özel bir bilgiyle Stateless vs Stateful canlı kanıt
local-ai-lab stateless --fact "Canlı yayın günümüz her Salı saat 14:00."

# Bilgi bankasını (5 rehber) indeksle ve RAG ile sor
local-ai-lab rag-ingest
local-ai-lab rag-ask "PiSSA neden standart LoRA'dan daha hizli yakinsar?"

# Sıfırdan Recursive Agent, HITL StateGraph, Multi-Agent Crew ve Sesli Asistan
local-ai-lab agent "Qwen/Qwen3-0.6B icin QDoRA fine-tuning VRAM ihtiyacini hesapla."
local-ai-lab workflow "32K baglamda KV Cache neden VRAM'i patlatir?" --hitl --thread-id demo-1
local-ai-lab workflow-resume demo-1 --feedback "Onaylandi, KV quantization onerisi ekle."
local-ai-lab crew "4 GB VRAM dizustunde yerel RAG ve ajan kurulumu"
local-ai-lab voice "Yerel sesli asistan Markdown isaretlerini nasil temizler?"

# Fine-Tuning Matematiği, Veri Seti ve VRAM Planlayıcı
local-ai-lab finetune-math
local-ai-lab finetune-dataset
local-ai-lab finetune-plan --model Qwen/Qwen3-0.6B --method qdora --rank 16

# LLM Inference Fiziği, Sistem-1 Karar Motoru ve Canlı Benchmark
local-ai-lab kv-cache --preset qwen3-8b --seq 32768 --dtype fp16
local-ai-lab roofline --model-gib 100 --active-frac 0.1 --mode tensor --nodes 4 --layers 94 --latency 30
local-ai-lab decide "Veritabani sunucusu 500 hatasi veriyor, musteriler giremiyor" --choices urgent,normal,low
local-ai-lab benchmark --model llama3.2:latest
```

</details>

<details>
<summary><b>📂 Proje Dizin Yapısı (Açmak için tıkla)</b></summary>

```text
local-ai-engineering-lab/
├── .github/
│   ├── ISSUE_TEMPLATE/                # Bug Report & Feature Request şablonları
│   ├── PULL_REQUEST_TEMPLATE.md       # PR doğrulama kontrol listesi
│   └── workflows/ci.yml               # GitHub Actions CI (Ruff + Python 3.11/3.12/3.13 pytest)
├── configs/
│   ├── llamafactory_rtx3050ti.yaml    # 4 GB VRAM RTX 3050 Ti için LLaMA-Factory Qwen3 QDoRA şablonu
│   └── Modelfile.ai-mentor            # Ollama özel persona / sistem istemi Modelfile
├── data/
│   ├── finetune/
│   │   ├── ai_engineer_dataset.jsonl  # 16 örneklik çift dilli (EN/TR) ChatML veri seti
│   │   └── dataset_info.json          # LLaMA-Factory veri seti kayıt dosyası
│   └── knowledge_base/                # RAG vektör deposu için 5 kapsamlı teknik rehber
├── docs/screenshots/                  # 8 adet canlı Retina (@2x) ekran görüntüsü
├── infra/
│   ├── rest_api_examples.ps1          # Saf HTTP PowerShell Ollama & Qdrant REST örnekleri
│   ├── tmux-ai-farm.sh                # 7/24 kalıcı tmux oturum başlatıcı
│   └── wsl-remote-setup.sh            # WSL2 + systemd + Tailscale + SSH kurulum betiği
├── src/local_ai_studio/
│   ├── config.py                      # Sıfır bağımlılıklı .env yükleyici ve merkezi ayarlar
│   ├── cli.py                         # Birleşik komut satırı arayüzü (local-ai-lab)
│   ├── core/ollama_client.py          # Saf HTTP client, streaming, stateless deneyi
│   ├── agents/                        # Recursive Agent, StateGraph (HITL), Multi-Agent Crew, Tools
│   ├── rag/                           # Qdrant + Local Cosine Vector Store & RAG Pipeline
│   ├── voice/voice_pipeline.py        # STT -> Voice Agent+RAG -> Markdown Temizleme -> TTS/SAPI
│   ├── finetuning/                    # NumPy LoRA/DoRA/PiSSA, VRAM Planner, ChatML/RLAIF
│   ├── inference/                     # KV Cache, Roofline, Sistem-1 Decision Engine, Benchmark
│   └── web/                           # FastAPI REST API + Rehberli 7-Sekmeli Web UI
├── tests/                             # 25+ deterministik birim, CLI & FastAPI entegrasyon testi
├── Dockerfile                         # Konteyner imajı (healthcheck dahil)
├── docker-compose.yml                 # Qdrant + opsiyonel full workbench profili
├── .env.example                       # Örnek ortam değişkenleri şablonu
├── pyproject.toml                     # Paketleme (package-data), CLI giriş noktası, Ruff ayarları
├── CHANGELOG.md · CONTRIBUTING.md · CODE_OF_CONDUCT.md · SECURITY.md · LICENSE
└── README.md
```

</details>

---

## 📊 Ölçülen Canlı Donanım Benchmark Sonuçları

Test ortamı: **Windows 11 · NVIDIA GeForce RTX 3050 Ti Laptop (4 GB VRAM) · 16 GB RAM · Yerel Ollama**

| Test Senaryosu | Model / Motor | Canlı Ölçülen Sonuç |
|---|---|---|
| **Canlı Benchmark (Hızlı Model)** | `llama3.2:latest` (3.2B Q4_K_M · 1.88 GB) | **43.78 tok/s** prefill · **10.52 tok/s** decode |
| **Canlı Benchmark (Büyük Model)** | `mistral:latest` (7.2B Q4_K_M · 4.07 GB) | **23.24 tok/s** prefill · **6.84 tok/s** decode *(4 GB VRAM aşıldığı için RAM offload etkisi)* |
| **RAG İndeksleme & Arama** | `nomic-embed-text:latest` (768d) | Teknik Markdown rehberler → **Cosine Similarity 0.638** ile kaynaklı yanıt |
| **Recursive Tool-Calling Agent** | `llama3.2:latest` + `plan_finetuning` | **2 adımda** özerk araç çağrısı → `Qwen3-0.6B QDoRA` = **0.70 GB VRAM** (4 GB GPU'ya sığar ✅) |
| **NumPy PEFT Matematiği** | `512×512`, `rank=8` | **%96.88 parametre azalması** (`262.144 → 8.192`) · PiSSA **%59.37** spektral enerji |
| **KV Cache & Roofline Fiziği** | `qwen3-8b` (32K FP16) & `30B MoE` vs `27B Dense` | 32K KV = **4.83 GB** · PagedAttention israfı **%0.024** · MoE hız avantajı **5.98x** |

---

## 🧪 Testler ve CI/CD

Tüm birim, CLI ve FastAPI entegrasyon testleri dış Ollama veya Qdrant servisine ihtiyaç duymadan deterministik olarak çalışır:

```bash
ruff check src tests
pytest -v
```

- [`tests/test_core_and_rag.py`](tests/test_core_and_rag.py) — `.env` yükleyici, sliding-window bellek, özel bilgiyle Stateless kanıtı, uzun paragraf chunking, bozuk JSON / boyut uyumsuzluğu toleransı ve RAG hattı.
- [`tests/test_agents.py`](tests/test_agents.py) — Recursive Agent araç döngüsü ve `max_steps` koruması, `ToolRegistry` hata yönetimi, StateGraph 3 uzman rotası + SQLite Checkpointer + HITL + `max_hops_reached`, Multi-Agent Crew ve Voice istem/Markdown temizleyici.
- [`tests/test_finetuning_inference_api.py`](tests/test_finetuning_inference_api.py) — Kare/dikdörtgen matrislerde NumPy LoRA/DoRA/PiSSA SVD matematiği, Full vs PEFT script üretimi, bozuk JSONL doğrulama, KV Cache özel katman doğrulaması, Roofline (tek düğüm & TCP vs RDMA), Sistem-1 Karar Motoru, CLI alt komutları ve FastAPI uçları (`200`/`400`/`404`).

Her `push` ve `pull_request` işleminde [`.github/workflows/ci.yml`](.github/workflows/ci.yml) `ruff` lint kontrolünü ve Python **3.11, 3.12 ve 3.13** üzerinde tam `pytest` paketini otomatik çalıştırır.

<details>
<summary><b>🛠️ Sorun Giderme (Troubleshooting — Açmak için tıkla)</b></summary>

- **Ollama `offline` görünüyor:** Ollama uygulamasının çalıştığını doğrulayın (`ollama list`). Farklı bir adres kullanıyorsanız `.env` içinde `OLLAMA_BASE_URL` değerini güncelleyin.
- **RAG indeksleme sırasında embedding hatası:** `ollama pull nomic-embed-text:latest` komutunu çalıştırın.
- **Port `8000` zaten kullanılıyor:** `.env` içinde `APP_PORT=8500` ayarlayın veya `local-ai-lab serve --port 8500` komutuyla başlatın.
- **Docker veya WSL2 içinden Windows'taki Ollama'ya erişim:** Docker Compose varsayılan olarak `http://host.docker.internal:11434` kullanır; Windows tarafında Ollama'nın yerel ağ dinlemesi için `OLLAMA_HOST=0.0.0.0:11434` tanımlanabilir (internete açık port açmayın, yalnızca yerel/Tailscale ağı kullanın).

</details>

---

## 🤝 Katkı, Topluluk ve Lisans

- Katkı sağlamak için [CONTRIBUTING.md](CONTRIBUTING.md) ve [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) rehberlerine göz atabilir, sürüm geçmişi için [CHANGELOG.md](CHANGELOG.md), güvenlik ilkeleri için [SECURITY.md](SECURITY.md) dosyasını inceleyebilirsiniz.
- Bu çalışma masasının teknik kapsamı ve öğrenme felsefesi [Beyhan MEYRALI](https://github.com/beyhanmeyrali)'nın açık kaynaklı [all-about-ai](https://github.com/beyhanmeyrali/all-about-ai) deposundan esinlenerek uçtan uca tek bir yerel mühendislik platformuna dönüştürülmüştür.
- **Lisans:** [MIT License](LICENSE)
