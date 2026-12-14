# Changelog

Bu proje [Semantic Versioning](https://semver.org/) ilkelerini takip eder.

## [1.1.0] - 2026-12-14

### Added
- **Sıfır Bağımlılıklı `.env` Otomatik Yükleyici:** `src/local_ai_studio/config.py` artık `.env` dosyasını otomatik okur ve `APP_HOST`, `APP_PORT`, `OLLAMA_TIMEOUT` ayarlarını destekler.
- **Yeni CLI Komutları ve Bayrakları:** `decide` (Sistem-1 JSON karar motoru), `voice` (yerel sesli asistan), `workflow --hitl` / `workflow-resume`, `stateless --fact`, `roofline --nodes --layers --latency` ve `--version`.
- **Web UI Human-in-the-Loop Geri Bildirim Kutusu:** StateGraph insan onayı için duraklatıldığında uzman taslağı (`draft_context`) artık canlı görüntülenir ve kullanıcı Reviewer'a özel geri bildirim notu girebilir.
- **Docker & Tam Yığın Compose:** Uygulama için `Dockerfile`, `.dockerignore` ve Qdrant healthcheck + opsiyonel `workbench` servis profili içeren güncel `docker-compose.yml`.
- **LLaMA-Factory Hazır Veri Seti Paketi:** `data/finetune/dataset_info.json` eklendi; `ai_engineer_dataset.jsonl` 6 örnekten 16 çift dilli (EN/TR) tüm sütunları kapsayan örneğe genişletildi; `llamafactory_rtx3050ti.yaml` Qwen3 (`template: qwen3`, `bf16: true`) için güncellendi.
- **5. Bilgi Bankası Rehberi:** `data/knowledge_base/05_voice_assistant_and_platform_guide.md` eklendi ve mevcut 4 teknik rehber zenginleştirildi.
- **Açık Kaynak Topluluk Dosyaları & CI Kalite Kapısı:** `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, GitHub Issue/PR şablonları ve CI'da `ruff` lint + Python 3.13 matrisi eklendi.
- **Genişletilmiş Test Paketi:** 8 testten 25+ deterministik birim, CLI ve FastAPI testine çıkarıldı.

### Fixed
- **Paylaşımlı RAG Deposu:** `RecursiveAgent` ve `VoiceAssistantPipeline` artık `app.py` içindeki canlı `rag_pipeline` örneğini paylaşır; yeni indekslenen notlar sunucu yeniden başlatılmadan ajan ve sesli asistan tarafından anında görülür.
- **Sesli Asistan İstem Koruması:** `VoiceAssistantPipeline` artık paylaşımlı araçlarla birlikte kendine özgü kısa/Markdown'sız sesli sistem istemini korur; Windows SAPI TTS metni güvenli ortam değişkeni (`$env:LOCAL_AI_TTS_TEXT`) ile aktarılır.
- **Stateless Kanıtı:** `demonstrate_statelessness()` artık kullanıcı tarafından girilen herhangi bir özel bilgiyi (`secret_fact`) doğru soruyla test eder.
- **Fine-Tuning & PEFT Düzeltmeleri:** `generate_training_script(method="full")` artık hatalı `LoraConfig` üretmez; `plan_finetuning` geçersiz yöntemleri doğrular; `lora_math.py` içinde DoRA büyüklük norm ekseni (`axis=1`) dikdörtgen matrisler için düzeltildi.
- **Inference & RAG Kenar Durumları:** `roofline.py` tek düğümlü `tensor` modunda yapay ağ gecikmesi eklemez; `kv_cache.py` özel katman/head parametrelerini doğrular; `rag/pipeline.py` uzun paragraf bölme ve Qdrant erişim önbelleğini (TTL) düzeltir; `state_graph.py` SQLite bağlantılarını temiz kapatır ve `max_hops_reached` durumunu raporlar.
- **Paketleme:** `pyproject.toml` içine `web/static/*.html` paket verisi eklendi (wheel kurulumlarında arayüz eksikliği önlendi).

## [1.0.0] - 2026-12-11

### Added
- İlk kararlı sürüm: 8 mühendislik sütunu, 7 sekmeli rehberli Türkçe Web UI, 21 REST uç noktası, birleşik CLI, 8 Retina ekran görüntüsü ve GitHub Actions CI.
