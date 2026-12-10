# Fine-Tuning Devrimi: LoRA, DoRA, QDoRA, PiSSA ve RLAIF

## 1. Neden Tam Fine-Tuning Yerine PEFT?
Büyük bir dil modelinin tüm ağırlıklarını yeniden eğitmek devasa GPU belleği ve bütçe gerektirir. PEFT (Parameter-Efficient Fine-Tuning) yöntemleri ana ağırlıkları dondurur ve sadece küçük eğitilebilir adaptör katmanları ekler.

## 2. LoRA (Low-Rank Adaptation)
Microsoft Research (Edward Hu) tarafından geliştirilen LoRA, büyük bir ağırlık matrisi güncellemesini (`ΔW`) iki küçük düşük dereceli (low-rank) matrisin çarpımına böler:
`W_new = W + (B @ A) * (alpha / r)`
- Bellek kullanımını ~%95'e kadar azaltır.
- Eğitim süresini ciddi oranda düşürür.
- Sadece eğitilebilir parametrelerin %0.1 - %1'i güncellenir.

## 3. DoRA (Weight-Decomposed Low-Rank Adaptation)
NVIDIA araştırmacıları LoRA'nın yalnızca ağırlıkların *yönünü* güncellediğini fark etti. DoRA ağırlığı iki bileşene ayırır:
`W = m * (V + ΔV) / ||V + ΔV||`
Hem **büyüklük (magnitude `m`)** hem **yön (direction `V`)** güncellenerek ek bellek maliyeti olmadan akıl yürütme görevlerinde belirgin doğruluk artışı sağlanır.

## 4. Quantization, QLoRA ve QDoRA
Quantization (nicemleme), model ağırlıklarını 16-bit (FP16/BF16) yerine 8-bit veya 4-bit (NF4 - Normalized Float 4 + Double Quantization) hassasiyette tutarak bellek ihtiyacını ~4 kat azaltır.
- **QLoRA**: 4-bit nicemlenmiş temel model + LoRA adaptörü.
- **QDoRA**: 4-bit nicemlenmiş temel model + DoRA adaptörü (tüketici GPU'larında en iyi verimlilik/kalite dengesi).

## 5. PiSSA (Principal Singular Values and Singular Vectors Adaptation)
Standart LoRA adaptör matrislerini rastgele gürültü ile başlatır. PiSSA, orijinal ağırlık matrisine Tekil Değer Ayrışımı (SVD) uygular ve en yüksek tekil değerleri/vektörleri başlangıç adaptörü olarak kullanır. Bu sayede model çok daha hızlı yakınsar ve eğitim daha kararlı olur.

## 6. RLAIF ve Anayasal Yapay Zeka (Constitutional AI)
İnsan geri bildirimiyle hizalama (RLHF) pahalı ve yavaştır. RLAIF (Reinforcement Learning from AI Feedback), etik ve davranış kurallarını (anayasa) tanımlayarak güçlü bir modelin yanıtları değerlendirip tercih çiftleri (`chosen` vs `rejected`) üretmesini sağlar.

## 7. Hibrit Dağıtım (HuggingFace -> GGUF -> Ollama)
İnce ayar (LoRA/QLoRA) HuggingFace Transformers + PEFT + TRL veya LLaMA-Factory ile yapılır. Ardından adaptör ana modelle birleştirilir (merge), GGUF formatına dönüştürülür ve bir `Modelfile` ile yerel Ollama sunucusuna `ollama create` komutuyla dağıtılır.
