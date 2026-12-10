# LLM Temelleri ve AI Ajan Mimarileri (LLM Basics & AI Agents)

## 1. LLM'ler Neden Durumsuz (Stateless) Çalışır?
Büyük Dil Modelleri (LLM) bir veritabanı değil, matematiksel bir örüntü eşleştirme motorudur. Her HTTP API çağrısı birbirinden bağımsızdır. Bir önceki mesajda adınızı söyleseniz bile, bir sonraki istekte tüm konuşma geçmişini (`messages` listesini) tekrar göndermediğiniz sürece model sizi hatırlamaz.

## 2. Her Yazılım AI Kullanabilir (Saf HTTP REST API)
LLM'leri kullanmak için özel bir framework veya sadece Python kullanmak zorunda değilsiniz. Ollama veya OpenAI uyumlu sunucular standart HTTP POST (`/api/chat`, `/api/embeddings`) ile çalışır. C#, Java, Go, Node.js, hatta `curl` ile doğrudan çağrılabilir.

## 3. Tool Calling ve Özyinelemeli Ajan Döngüsü (Recursive Agent Loop)
Bir chatbot'u **AI Agent** haline getiren temel mekanizma araç çağırma (Tool Calling) ve özyinelemeli döngüdür:
1. Kullanıcı sorusu ve kullanılabilir araçların JSON şeması LLM'e gönderilir.
2. LLM doğrudan cevap vermek yerine bir `tool_call` (örneğin `calculate_kv_cache` veya `search_knowledge_base`) üretir.
3. Uygulama bu fonksiyonu yerel olarak çalıştırır ve sonucunu `role: "tool"` mesajı olarak geçmişe ekler.
4. LLM yeni sonuçla tekrar çağrılır; başka araç gerekmiyorsa nihai cevabı üretir.

## 4. Neden Framework (LangGraph / CrewAI) Kullanılır?
Manuel özyinelemeli döngüler basit görevlerde harikadır. Ancak çok adımlı dallanma, hata kurtarma, checkpointing (kaldığı yerden devam etme), Human-in-the-Loop (insan onayı bekleme) ve çoklu ajan (Researcher, Architect, Reviewer) işbirliği gerektiğinde manuel `if/else` yönetimi spagetti koda dönüşür.
- **LangGraph yaklaşımı**: Tipli State (durum), düğümler (nodes), koşullu kenarlar (conditional edges) ve kalıcı checkpoint mekanizması sağlar.
- **CrewAI yaklaşımı**: Rol, hedef ve bağlam izolasyonu (context isolation) ile birden fazla uzman ajanın birlikte çalışmasını yönetir.

## 5. Bağlam Şişmesi (Context Bloat) ve RAG
Her araç çağrısı ve uzun konuşma geçmişi context penceresini şişirir. Çözüm:
- **Sliding Window / Özetleme**: Aktif pencerede yalnızca son N mesajı tutmak.
- **RAG (Retrieval-Augmented Generation)**: Belgeleri parçalara (chunk) ayırıp embedding vektörlerine çevirmek (`nomic-embed-text`, `qwen3-embedding`), Qdrant gibi bir vektör veritabanında saklamak ve sadece soruyla anlamsal olarak en alakalı parçaları LLM'e bağlam olarak vermektir.
