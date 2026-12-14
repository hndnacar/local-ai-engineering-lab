# 7/24 Kişisel Uzak AI Geliştirme Sunucusu (Perfect Setup) ve Docker Dağıtımı

## 1. Mimari Özeti
Windows bilgisayarını WSL2 Ubuntu üzerinde çalışan, dünyanın her yerinden güvenli biçimde erişilebilen kişisel bir AI geliştirme sunucusuna dönüştürme yaklaşımıdır:
- **WSL2 Ubuntu + systemd**: `/etc/wsl.conf` içinde `[boot]\nsystemd=true` ile Windows üzerinde tam Linux çekirdeği ve servis yönetimi.
- **Tailscale VPN**: Modemde port yönlendirme (port forwarding) veya statik IP gerektirmeden sıfır yapılandırmalı şifreli özel ağ (Mesh VPN). Ollama (`11434`) ve FastAPI (`8000`) hiçbir zaman genel internete açılmaz.
- **tmux (Kalıcı Oturumlar)**: SSH bağlantısı kopsa veya telefon/tablet kapansa bile AI kodlama ajanlarının (Claude Code, Gemini CLI, Copilot CLI) ve LocalAI sunucusunun 7/24 kesintisiz çalışmaya devam etmesi.
- **Docker Compose (Qdrant + Opsiyonel Workbench)**: `docker compose up -d qdrant` ile yalnızca Qdrant vektör veritabanını, `docker compose --profile full up -d --build` ile hem Qdrant'ı hem de LocalAI Engineering Lab konteynerini birlikte başlatabilirsiniz.

## 2. Somut Kurulum Komutları
1. **WSL2 Kurulum Betiği:** `bash infra/wsl-remote-setup.sh` (apt araçları, `systemd=true`, Tailscale ve SSH servisi).
2. **Tailscale Bağlantısı:** `sudo tailscale up` ardından `tailscale ip -4` ile özel VPN IP'sini alın.
3. **Ortam Değişkenleri (`.env`):** `.env.example` dosyasını `.env` olarak kopyalayın; `config.py` bunu otomatik yükler (`OLLAMA_BASE_URL`, `APP_HOST`, `APP_PORT`, `OLLAMA_TIMEOUT`, `QDRANT_URL`).
   - WSL2 veya Docker içinden Windows'taki Ollama'ya erişmek için Windows tarafında `OLLAMA_HOST=0.0.0.0:11434` tanımlanabilir (yalnızca yerel/Tailscale ağına açık tutun) ve konteynerde `OLLAMA_BASE_URL=http://host.docker.internal:11434` kullanılır.
4. **7/24 AI Çiftliğini Başlatma:** `bash infra/tmux-ai-farm.sh` → `workbench`, `qdrant` ve `agent-shell` olmak üzere 3 kalıcı tmux penceresi açar (`tmux attach -t ai-lab`).

## 3. Günlük İş Akışı
1. Farklı projeler için ayrı `tmux` oturumları başlatılır.
2. Her oturumda bir AI kodlama ajanı görevlendirilir.
3. Geliştirici telefondan, tabletten veya başka bir bilgisayardan Tailscale üzerinden bağlanıp çıktıları inceler, test eder ve yeni görevler atar.
