# Fine-Tuning Devrimi: LoRA, DoRA, QDoRA, PiSSA ve RLAIF

## 1. Neden Tam Fine-Tuning Yerine PEFT?
Büyük bir dil modelinin tüm ağırlıklarını yeniden eğitmek devasa GPU belleği ve bütçe gerektirir. PEFT (Parameter-Efficient Fine-Tuning) yöntemleri ana ağırlıkları dondurur ve sadece küçük eğitilebilir adaptör katmanları ekler. Tam eğitimde (`method="full"`) adaptör kullanılmaz ve çok daha düşük öğrenme oranı (`learning_rate=2e-5`) gerekir.

## 2. LoRA (Low-Rank Adaptation)
Microsoft Research (Edward Hu) tarafından geliştirilen LoRA, büyük bir ağırlık matrisi güncellemesini (`ΔW`) iki küçük düşük dereceli (low-rank) matrisin çarpımına böler:
`W_new = W + (B @ A) * (alpha / r)`
- Bellek kullanımını ~%95'e kadar azaltır.
- `B` sıfır matrisiyle başlatıldığı için eğitim başında `ΔW = 0` olur ve temel model bozulmaz.
- Toplam parametrelerin yalnızca **%0.1 – %1**'i eğitilir (örneğin `Qwen3-0.6B` QDoRA'da ~%0.63).

## 3. DoRA (Weight-Decomposed Low-Rank Adaptation)
NVIDIA araştırmacıları LoRA'nın yalnızca ağırlıkların *yönünü* güncellediğini fark etti. DoRA ağırlığı çıkış kanalı bazında iki bileşene ayırır:
`W = m * (V + ΔV) / ||V + ΔV||`
Hem **büyüklük vektörü (magnitude `m`, boyut: `out_features`)** hem **yön (`V`)** güncellenerek ek bellek maliyeti olmadan akıl yürütme görevlerinde belirgin doğruluk artışı sağlanır.

## 4. Quantization, QLoRA ve QDoRA
Quantization (nicemleme), model ağırlıklarını 16-bit (FP16/BF16) yerine 8-bit veya 4-bit (NF4 - Normalized Float 4 + Double Quantization) hassasiyette tutarak bellek ihtiyacını ~4 kat azaltır.
- **QLoRA**: 4-bit nicemlenmiş temel model + LoRA adaptörü.
- **QDoRA**: 4-bit nicemlenmiş temel model + DoRA adaptörü (4 GB RTX 3050 Ti gibi tüketici GPU'larında en iyi verimlilik/kalite dengesi: `Qwen3-0.6B` yalnızca ~0.70 GB VRAM!).

## 5. PiSSA (Principal Singular Values and Singular Vectors Adaptation)
Standart LoRA adaptör matrislerini rastgele Gauss gürültüsü ile başlatır. PiSSA, orijinal ağırlık matrisine Tekil Değer Ayrışımı (SVD) uygular ve en yüksek `r` tekil değer/vektörü başlangıç adaptörü olarak kullanır (`W = W_res + B @ A`, yeniden inşa hatası ≈ 0). Bu sayede ilk adımdan yüksek spektral enerji yakalanır ve eğitim çok daha hızlı yakınsar.

## 6. RLAIF, ChatML Veri Seti ve LLaMA-Factory
İnsan geri bildirimiyle hizalama (RLHF) pahalı ve yavaştır. RLAIF (Reinforcement Learning from AI Feedback), etik ve mühendislik kurallarını (anayasa) tanımlayarak güçlü bir modelin tercih çiftleri (`chosen` vs `rejected`) üretmesini sağlar.
- Projede `data/finetune/ai_engineer_dataset.jsonl` (16 çift dilli EN/TR ChatML örneği) ve LLaMA-Factory kaydı için `data/finetune/dataset_info.json` hazırdır.
- 4 GB RTX 3050 Ti için `configs/llamafactory_rtx3050ti.yaml` şablonu `template: qwen3`, `bf16: true`, `use_dora: true` ve `gradient_checkpointing: true` ayarlarıyla doğrudan kullanılabilir.

## 7. Hibrit Dağıtım (HuggingFace -> GGUF -> Ollama)
İnce ayar (LoRA/QLoRA/QDoRA) HuggingFace Transformers + PEFT + TRL veya LLaMA-Factory ile yapılır. Ardından adaptör ana modelle birleştirilir (merge), GGUF formatına dönüştürülür ve `configs/Modelfile.ai-mentor` benzeri bir `Modelfile` ile yerel Ollama sunucusuna `ollama create` komutuyla dağıtılır.
