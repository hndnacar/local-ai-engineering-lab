# LocalAI Engineering Lab'e Katkı Rehberi (Contributing Guide)

Bu projeye katkı sağlamayı düşündüğün için teşekkürler! Küçük bir dokümantasyon düzeltmesinden yeni bir mühendislik modülüne kadar her katkı değerlidir.

## Geliştirme Ortamı Kurulumu

```bash
git clone https://github.com/hndnacar/local-ai-engineering-lab.git
cd local-ai-engineering-lab

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS / WSL2: source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
cp .env.example .env
```

## Katkı Akışı

1. Depoyu fork'la ve `main` dalından anlamlı bir dal aç (`feat/yeni-ozellik`, `fix/hata-duzeltmesi`, `docs/rehber`).
2. Kod değişikliklerini yaparken mevcut mimari kurallara uy:
   - Tüm yeni özelliklerin deterministik (Ollama/Qdrant'a bağımlı olmayan) birim testleri olmalıdır.
   - Harici ücretli API anahtarı gerektiren zorunlu bağımlılık ekleme; %100 yerel çalışma ilkesini koru.
   - Yeni veya değişen REST uç noktalarını hem `src/local_ai_studio/web/app.py` hem de `README.md` içinde güncel tut.
3. Göndermeden önce testleri ve lint kontrolünü çalıştır:
   ```bash
   ruff check src tests
   pytest -v
   ```
4. Kısa, açık ve [Conventional Commits](https://www.conventionalcommits.org/) biçimine uygun commit mesajları kullan (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
5. Pull Request şablonunu doldurarak PR aç.

## Sorun Bildirimi & Özellik Önerisi

- Hata bildirirken Python sürümünü, işletim sistemini, Ollama sürümünü ve yeniden üretme adımlarını ekle.
- Yeni bir modül veya büyük mimari değişiklik için önce bir **Feature Request** açıp yaklaşımı konuşmak süreci hızlandırır.
