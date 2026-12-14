# LLM Temelleri ve AI Ajan Mimarileri (LLM Basics & AI Agents)

## 1. LLM'ler Neden Durumsuz (Stateless) Çalışır?
Büyük Dil Modelleri (LLM) bir veritabanı değil, matematiksel bir örüntü eşleştirme motorudur. Her HTTP API çağrısı birbirinden bağımsızdır. Bir önceki mesajda herhangi bir bilgi (`secret_fact`) söyleseniz bile, bir sonraki istekte tüm konuşma geçmişini (`messages` listesini) tekrar göndermediğiniz sürece model sizi hatırlamaz. LocalAI Engineering Lab'deki **Stateless vs Stateful** deneyi bunu herhangi bir özel cümleyle 3 turda canlı kanıtlar.

## 2. Her Yazılım AI Kullanabilir (Saf HTTP REST API)
LLM'leri kullanmak için özel bir framework veya sadece Python kullanmak zorunda değilsiniz. Ollama veya OpenAI uyumlu sunucular standart HTTP POST (`/api/chat`, `/api/embeddings`) ile çalışır. C#, Java, Go, Node.js, PowerShell (`infra/rest_api_examples.ps1`) hatta `curl` ile doğrudan çağrılabilir. NDJSON streaming sayesinde yanıt tamamlanmadan token token canlı akış alınabilir.

## 3. Tool Calling ve Özyinelemeli Ajan Döngüsü (Recursive Agent Loop)
Bir chatbot'u **AI Agent** haline getiren temel mekanizma araç çağırma (Tool Calling) ve özyinelemeli döngüdür:
1. Kullanıcı sorusu ve kullanılabilir araçların JSON şeması LLM'e gönderilir.
2. LLM doğrudan cevap vermek yerine bir `tool_call` (örneğin `calculate_kv_cache`, `plan_finetuning` veya `search_knowledge_base`) üretir.
3. Uygulama bu fonksiyonu yerel olarak çalıştırır ve sonucunu `role: "tool"` mesajı olarak geçmişe ekler.
4. LLM yeni sonuçla tekrar çağrılır; başka araç gerekmiyorsa nihai cevabı üretir (`max_steps` koruma sınırı sonsuz döngüyü engeller).

## 4. Neden Framework (LangGraph / CrewAI) Kullanılır?
Manuel özyinelemeli döngüler basit görevlerde harikadır. Ancak çok adımlı dallanma, hata kurtarma, checkpointing (kaldığı yerden devam etme), Human-in-the-Loop (insan onayı bekleme) ve çoklu ajan (Researcher, Engineer, Reviewer) işbirliği gerektiğinde manuel `if/else` yönetimi spagetti koda dönüşür.
- **StateGraph (LangGraph yaklaşımı)**: Tipli State (durum), düğümler (`router → specialist → reviewer`), koşullu kenarlar ve kalıcı SQLite checkpoint mekanizması sağlar. İnsan onayı (`require_human_approval=True`) aktifken uzman düğümün ürettiği taslak (`draft_context`) kaydedilip duraklatılır; kullanıcı onay ve özel geri bildirim notuyla akışı kaldığı yerden devam ettirir.
- **Multi-Agent Crew (CrewAI yaklaşımı)**: Rol, hedef ve bağlam izolasyonu (context isolation) ile birden fazla uzman ajanın birlikte çalışmasını yönetir.

## 5. Bağlam Şişmesi (Context Bloat) ve Paylaşımlı RAG
Her araç çağrısı ve uzun konuşma geçmişi context penceresini şişirir. Çözüm:
- **Sliding Window / Özetleme (`ConversationMemory`)**: Sistem istemini sabit tutup aktif pencerede yalnızca son N mesajı tutmak.
- **RAG (Retrieval-Augmented Generation)**: Belgeleri örtüşmeli parçalara (chunk) ayırıp embedding vektörlerine çevirmek (`nomic-embed-text`, 768 boyut), Qdrant açıksa Qdrant'a, kapalıysa yerel Cosine JSON vektör deposuna kaydetmek ve sadece soruyla anlamsal olarak en alakalı parçaları kaynak göstererek LLM'e bağlam olarak vermektir.
- **Canlı Paylaşım (v1.1.0):** Web sunucusundaki `RAGPipeline`, `ToolRegistry` üzerinden hem `RecursiveAgent` hem de `VoiceAssistantPipeline` ile paylaşılır; yeni eklenen notlar sunucu yeniden başlatılmadan anında ajan ve sesli asistan tarafından bulunabilir.
