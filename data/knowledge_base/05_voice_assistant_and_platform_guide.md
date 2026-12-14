# Yerel Sesli Asistan (Voice AI) ve LocalAI Engineering Lab Platform Rehberi

## 1. %100 Yerel Sesli Asistan Mimarisi (Pillar 5)
LocalAI Engineering Lab'deki Sesli Asistan hiçbir ücretli konuşma API'si veya bulut anahtarı kullanmadan 4 aşamalı bir boru hattı çalıştırır:
1. **STT (Speech-to-Text):** Tarayıcıdaki **Web Speech API** (`tr-TR`) mikrofon konuşmasını anlık metne çevirir (veya CLI/REST üzerinden doğrudan metin transkripti verilir).
2. **Ajan + Paylaşımlı RAG (`RecursiveAgent` + `ToolRegistry`):** Transkript yerel `RecursiveAgent`'a gider. Sesli asistan kendisine özel kısa ve Markdown'sız `VOICE_SYSTEM_PROMPT` ile çalışır; gerektiğinde `search_knowledge_base`, `calculate_kv_cache` veya `plan_finetuning` araçlarını özerk olarak çağırır.
3. **Konuşma Temizleyici (`sanitize_for_speech`):** LLM yanıtındaki `**`, `#`, `` ` `` ve kod blokları (` ```...``` `) temizlenerek TTS motorunun "yıldız, diyez" demeden akıcı okuyabileceği `spoken_text` metnine dönüştürülür.
4. **TTS (Text-to-Speech):** Tarayıcıda `SpeechSynthesis` (`tr-TR`) veya Windows üzerinde çevrimdışı `System.Speech` (SAPI) motoru güvenli ortam değişkeni (`$env:LOCAL_AI_TTS_TEXT`) üzerinden metni sesli okur.

## 2. Rehberli Türkçe Öğrenme Arayüzü (Guided Output UI)
7 sekmeli Web Çalışma Masası (`src/local_ai_studio/web/static/index.html`) ham JSON terminali yerine mühendislik öğrenimini hızlandıran 3 katmanlı bir çıktı sistemi sunar:
- **🎯 Nereye Odaklanmalısın? Kutusu:** Her deneyin temel mühendislik çıkarımını ve sonraki deney önerisini özetler.
- **Vurgu Metrik Kartları & Satır İçi `//` Açıklamalar:** `decode_tok_per_sec`, `paged_attention_waste_pct`, `parameter_reduction_pct` gibi kritik alanları renkli rozetler ve Türkçe satır içi yorumlarla açıklar.
- **🔎 Ham JSON & Kod Çıktıları:** Geliştiriciler tek tıkla ham JSON yanıtını, üretilen PEFT+TRL Python eğitim kodunu ve Ollama `Modelfile` çıktısını inceleyebilir.

## 3. Birleşik CLI ve REST API (v1.1.0)
- **Komut Satırı (`local-ai-lab` veya `python -m local_ai_studio`):** `status`, `stateless --fact`, `rag-ingest`, `rag-ask`, `agent`, `workflow --hitl`, `workflow-resume`, `crew`, `voice`, `decide`, `finetune-math`, `finetune-dataset`, `finetune-plan`, `kv-cache`, `roofline --nodes --layers --latency`, `benchmark`, `serve`.
- **REST API & Swagger:** Varsayılan olarak `http://127.0.0.1:8000` (`.env` içindeki `APP_HOST`/`APP_PORT` ile özelleştirilebilir) ve otomatik OpenAPI 3.1 dokümantasyonu `/docs` altında sunulur.
- **Kalite ve Paketleme:** GitHub Actions CI üzerinde Python 3.11/3.12/3.13 matrisiyle `ruff` lint ve 25+ deterministik `pytest` testi her push işleminde otomatik çalışır.
