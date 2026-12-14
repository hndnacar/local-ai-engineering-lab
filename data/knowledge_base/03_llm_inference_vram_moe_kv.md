# LLM Inference Fiziği: VRAM, KV Cache, MoE, Roofline ve Sistem-1 Karar Motoru

## 1. Bellek Hiyerarşisi ve Decode Fiziği
Token üretimi (decode) işlem gücü (FLOPS) değil, **bellek bant genişliği (memory bandwidth)** sınırlıdır. Her tek bir token üretilirken, modelin tüm aktif ağırlık byte'larının bellekten okunması gerekir:
`time_per_token = active_bytes_per_token / effective_bandwidth`
`tok_per_sec = effective_bandwidth / active_bytes_per_token`
Örneğin 448 GB/s bant genişliğine sahip bir GPU, 2 GB aktif ağırlığı teorik olarak ~224 tok/s civarında (gerçek dünyada ~%72 verimle ~160 tok/s) okuyabilir. Ağırlıkların bir kısmı sistem RAM'ine (DDR4/DDR5, ~40-80 GB/s) taşarsa okuma süresi iki havuzun toplamı olur ve hız keskin biçimde düşer (örneğin 4 GB VRAM'li RTX 3050 Ti üzerinde `llama3.2` 10.52 tok/s iken, RAM'e taşan `mistral:latest` 6.84 tok/s hızına iner).

## 2. MoE (Mixture of Experts) vs Dense Modeller
Dense bir 27B/30B modelde her token için tüm parametreler bellekten okunur.
**MoE** (örneğin `Qwen3-30B-A3B`) toplamda 30B parametreye sahip olsa da her token için yalnızca ~3B aktif uzman parametresini çalıştırır. `llama.cpp` içinde `-ncmoe` bayrağıyla uzman katmanları RAM'e kaydırılarak aynı dizüstünde 27B Dense modele kıyasla **~6x daha yüksek** decode hızına ulaşılabilir.

## 3. KV Cache Duvarı ve PagedAttention
Her sohbetin bağlamını hatırlamak için tutulan KV (Key-Value) önbelleğinin token başına maliyeti:
`kv_bytes_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes`
Uzun bağlam (örneğin 32K token, `qwen3-8b` FP16 = **4.83 GB** tek sohbet!) ve yüksek eşzamanlılıkta KV Cache VRAM'i hızla doldurur.
- **KV Quantization / TurboQuant**: KV cache'i FP16 (2 byte) yerine FP8 (1 byte), INT4 (0.5 byte, 4x tasarruf) veya TurboQuant 2-bit (0.25 byte, 8x tasarruf) ile sıkıştırmak uzun bağlamı mümkün kılar.
- **PagedAttention (vLLM)**: İşletim sistemlerindeki sanal bellek (virtual memory) sayfalaması gibi KV cache'i küçük sabit bloklara bölerek bellek parçalanmasını %60'lardan ~%0.02 seviyesine indirir.
- **Continuous Batching**: Biten istekleri anında sıradaki yeni istekle değiştirerek GPU kullanımını maksimize eder.

## 4. Kümeleme (Cluster): Pipeline vs Tensor Parallelism
- **Pipeline Parallelism**: Katmanları düğümler arasında böler. Sıralı çalıştığı için hız kazandırmaz (`nodes - 1` ağ atlaması ekler), sadece tek makineye sığmayan dev modeller için **kapasite** sağlar.
- **Tensor Parallelism**: Her katmanı tüm düğümlere böler ve paralel okur (`1/N` okuma süresi). Ancak 2+ düğümde katman başına 2 adet kolektif ağ senkronizasyonu (`2 * layers` all-reduce) gerektirir; standart Ethernet (300 µs) üzerinde gecikme duvarına çarpar, düşük gecikmeli RDMA (<50 µs) gerektirir. Tek düğümde (`nodes=1`) ağ maliyeti 0 ms'dir.

## 5. Sistem-1 Karar Motorları (Structured JSON Decision Engine)
LLM'in uzun metin yazması değil, hızlıca sınıflandırma, önceliklendirme, yönlendirme (routing) veya skorlama yapması gerektiğinde **Sistem-1 (hızlı) karar motoru** kullanılır:
- Ollama'nın `format` JSON Schema kısıtlaması (`enum: choices`, `confidence`, `reason`) ile modelin izin verilen etiketler dışına çıkması ve bozuk JSON üretmesi engellenir.
- `temperature=0.0` ve kısa token bütçesi (`num_predict=80`) sayesinde yalnızca ~20–30 token ile sıfır format hatalı, düşük gecikmeli kurumsal sınıflandırma elde edilir.
- Hem Web UI (6. Sekme), hem `POST /api/inference/decide` hem de `local-ai-lab decide "..." --choices urgent,normal,low` CLI komutuyla çalıştırılabilir.
