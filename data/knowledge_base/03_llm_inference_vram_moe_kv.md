# LLM Inference Fiziği: VRAM, KV Cache, MoE, Roofline ve Ölçeklendirme

## 1. Bellek Hiyerarşisi ve Decode Fiziği
Token üretimi (decode) işlem gücü (FLOPS) değil, **bellek bant genişliği (memory bandwidth)** sınırlıdır. Her tek bir token üretilirken, modelin tüm aktif ağırlık byte'larının bellekten okunması gerekir:
`time_per_token = active_bytes_per_token / effective_bandwidth`
`tok_per_sec = effective_bandwidth / active_bytes_per_token`
Örneğin 448 GB/s bant genişliğine sahip bir GPU, 2 GB aktif ağırlığı teorik olarak ~224 tok/s civarında (gerçek dünyada %60-75 verimle ~140-165 tok/s) okuyabilir. Ağırlıkların bir kısmı sistem RAM'ine (DDR4/DDR5, ~40-80 GB/s) taşarsa okuma süresi iki havuzun toplamı olur ve hız keskin biçimde düşer.

## 2. MoE (Mixture of Experts) vs Dense Modeller
Dense bir 30B modelde her token için 30B parametrenin tamamı okunur.
**MoE** (örneğin Qwen3-30B-A3B) toplamda 30B parametreye sahip olsa da her token için yalnızca ~3B aktif uzman parametresini çalıştırır. `llama.cpp` içinde `-ncmoe` bayrağıyla uzman katmanları RAM'e kaydırılarak 8 GB VRAM'li bir dizüstünde bile 50+ tok/s hızına ulaşılabilir.

## 3. KV Cache Duvarı ve PagedAttention
Her sohbetin bağlamını hatırlamak için tutulan KV (Key-Value) önbelleğinin token başına maliyeti:
`kv_bytes_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes`
Uzun bağlam (örneğin 32K token) ve yüksek eşzamanlılıkta KV Cache VRAM'i hızla doldurur.
- **KV Quantization / TurboQuant**: KV cache'i FP16 (2 byte) yerine FP8 (1 byte) veya INT4 / TurboQuant (~0.25-0.5 byte) ile sıkıştırmak uzun bağlamı mümkün kılar.
- **PagedAttention (vLLM)**: İşletim sistemlerindeki sanal bellek (virtual memory) sayfalaması gibi KV cache'i küçük sabit bloklara bölerek bellek parçalanmasını (fragmentation) neredeyse sıfıra indirir.
- **Continuous Batching**: Biten istekleri anında sıradaki yeni istekle değiştirerek GPU kullanımını maksimize eder.

## 4. Kümeleme (Cluster): Pipeline vs Tensor Parallelism
- **Pipeline Parallelism**: Katmanları düğümler arasında böler. Sıralı çalıştığı için hız kazandırmaz, sadece tek makineye sığmayan dev modeller için kapasite sağlar.
- **Tensor Parallelism**: Her katmanı tüm düğümlere böler ve paralel okur. Ancak katman başına 2 adet kolektif ağ senkronizasyonu (all-reduce) gerektirir; standart Ethernet (300 us) üzerinde gecikme duvarına çarpar, düşük gecikmeli RDMA (<50 us) gerektirir.

## 5. Karar Motorları (System-One / DiffusionGemma & Jev Yaklaşımı)
LLM'in uzun metin yazması değil, hızlıca sınıflandırma, yönlendirme (routing) veya skorlama yapması gerektiğinde düşük gecikmeli, sıfır format hatalı yapılandırılmış karar motorları (structured decision classifiers) kullanılır.
