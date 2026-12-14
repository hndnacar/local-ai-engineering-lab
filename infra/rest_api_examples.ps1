# Pillar 1 (00-llm-basics) & Pillar 4 (Qdrant): Raw HTTP REST API Examples (No Python / No Framework!)
# Demonstrates that ANY language or shell can talk directly to local Ollama & Qdrant.

$OllamaUrl  = if ($env:OLLAMA_BASE_URL) { $env:OLLAMA_BASE_URL.TrimEnd('/') } else { "http://localhost:11434" }
$ChatModel  = if ($env:OLLAMA_CHAT_MODEL) { $env:OLLAMA_CHAT_MODEL } else { "llama3.2:latest" }
$EmbedModel = if ($env:OLLAMA_EMBED_MODEL) { $env:OLLAMA_EMBED_MODEL } else { "nomic-embed-text:latest" }
$QdrantUrl  = if ($env:QDRANT_URL) { $env:QDRANT_URL.TrimEnd('/') } else { "http://localhost:6333" }
$QdrantKey  = if ($env:QDRANT_API_KEY) { $env:QDRANT_API_KEY } else { "qdrant_pass" }

Write-Host "`n=== 1. List Local Ollama Models ($OllamaUrl) ===" -ForegroundColor Cyan
Invoke-RestMethod -Uri "$OllamaUrl/api/tags" | ConvertTo-Json -Depth 3

Write-Host "`n=== 2. Raw /api/chat Call ($ChatModel) ===" -ForegroundColor Cyan
$chatBody = @{
    model    = $ChatModel
    messages = @(
        @{ role = "system"; content = "Answer in one short sentence." }
        @{ role = "user";   content = "Why are LLMs stateless?" }
    )
    stream   = $false
} | ConvertTo-Json -Depth 4

$chatResp = Invoke-RestMethod -Method Post -Uri "$OllamaUrl/api/chat" -ContentType "application/json" -Body $chatBody
Write-Host $chatResp.message.content -ForegroundColor Green

Write-Host "`n=== 3. Raw /api/embeddings Call ($EmbedModel, 768-dim vector) ===" -ForegroundColor Cyan
$embedBody = @{
    model  = $EmbedModel
    prompt = "LoRA adapts large language models with low-rank matrices."
} | ConvertTo-Json

$embedResp = Invoke-RestMethod -Method Post -Uri "$OllamaUrl/api/embeddings" -ContentType "application/json" -Body $embedBody
Write-Host ("Embedding vector length: " + $embedResp.embedding.Count) -ForegroundColor Green

Write-Host "`n=== 4. Raw Qdrant /collections Check ($QdrantUrl) ===" -ForegroundColor Cyan
try {
    $qHeaders = @{ "api-key" = $QdrantKey }
    Invoke-RestMethod -Uri "$QdrantUrl/collections" -Headers $qHeaders | ConvertTo-Json -Depth 4
} catch {
    Write-Host "Qdrant offline (optional). Start with: docker compose up -d qdrant" -ForegroundColor Yellow
}
