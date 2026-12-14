# Güvenlik Politikası (Security Policy)

## Desteklenen Sürümler

| Sürüm | Destek Durumu |
|---|---|
| `1.1.x` | ✅ Aktif destek |
| `< 1.1.0` | ⚠️ En güncel `1.1.x` sürümüne yükseltilmesi önerilir |

## Yerel Çalıştırma Güvenlik İlkeleri

- **Varsayılan Dinleme Adresi:** Sunucu varsayılan olarak yalnızca `127.0.0.1:8000` (localhost) üzerinde dinler.
- **İnternete Açık Port Kullanmayın:** Ollama (`11434`), Qdrant (`6333`) veya LocalAI Engineering Lab (`8000`) portlarını kimlik doğrulama olmadan doğrudan genel internete açmayın. Uzaktan erişim için `infra/wsl-remote-setup.sh` içindeki **Tailscale VPN** yaklaşımını kullanın.
- **Ortam Değişkenleri:** Kişisel anahtar veya özel yapılandırmalarınızı `.env` dosyasında tutun (`.gitignore` tarafından otomatik hariç tutulur).

## Güvenlik Açığı Bildirimi

Bir güvenlik zafiyeti tespit ederseniz lütfen herkese açık Issue açmak yerine GitHub **Security Advisories (Private Vulnerability Reporting)** üzerinden veya doğrudan depo sahibiyle özel olarak iletişime geçerek bildirin. Bildiriminize en geç 72 saat içinde dönüş yapılacaktır.
