# 7/24 Kişisel Uzak AI Geliştirme Sunucusu (Perfect Setup)

## Mimari Özeti
Windows bilgisayarını WSL2 Ubuntu üzerinde çalışan, dünyanın her yerinden güvenli biçimde erişilebilen kişisel bir AI geliştirme sunucusuna dönüştürme yaklaşımıdır:
- **WSL2 Ubuntu + systemd**: Windows üzerinde tam Linux çekirdeği ve servis yönetimi.
- **Tailscale VPN**: Port yönlendirme (port forwarding) veya statik IP gerektirmeden sıfır yapılandırmalı şifreli özel ağ (Mesh VPN).
- **tmux (Kalıcı Oturumlar)**: SSH bağlantısı kopsa veya telefon/tablet kapansa bile AI kodlama ajanlarının (Claude Code, Gemini CLI, Copilot CLI) 7/24 kesintisiz çalışmaya devam etmesi.
- **VS Code Server & SSH**: Tarayıcıdan veya herhangi bir cihazdan tam IDE ve terminal erişimi.
- **Docker + Qdrant + Ollama (GPU Passthrough)**: Yerel LLM ve vektör veritabanı servislerinin izole ve yüksek performanslı çalıştırılması.

## Temel İş Akışı
1. Farklı projeler için ayrı `tmux` oturumları başlatılır.
2. Her oturumda bir AI kodlama ajanı görevlendirilir.
3. Geliştirici telefondan, tabletten veya başka bir bilgisayardan Tailscale üzerinden bağlanıp çıktıları inceler, test eder ve yeni görevler atar.
