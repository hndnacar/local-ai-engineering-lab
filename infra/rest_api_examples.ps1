# Pillar 1 (00-llm-basics): Raw HTTP REST API Examples (No Python / No Framework Required!)
# Demonstrates that ANY language or shell can talk directly to local Ollama & Qdrant.

Write-Host "`n=== 1. List Local Ollama Models ===" -ForegroundColor Cyan
Invoke-RestMethod -Uri "http://localhost:11434/api/tags" | ConvertTo-Json -Depth 3

Write-Host "`n=== 2. Raw /api/chat Call ===" -ForegroundColor Cyan
$chatBody = @{
    model    = "llama3.2:latest"
    messages = @(
        @{ role = "system"; content = "Answer in one short sentence." }
        @{ role = "user";   content = "Why are LLMs stateless?" }
    )
    stream   = $false
} | ConvertTo-Json -Depth 4

$chatResp = Invoke-RestMethod -Method Post -Uri "http://localhost:11434/api/chat" -ContentType "application/json" -Body $chatBody
Write-Host $chatResp.message.content -ForegroundColor Green

Write-Host "`n=== 3. Raw /api/embeddings Call (768-dim vector) ===" -ForegroundColor Cyan
$embedBody = @{
    model  = "nomic-embed-text:latest"
    prompt = "LoRA adapts large language models with low-rank matrices."
} | ConvertTo-Json

$embedResp = Invoke-RestMethod -Method Post -Uri "http://localhost:11434/api/embeddings" -ContentType "application/json" -Body $embedBody
Write-Host ("Embedding vector length: " + $embedResp.embedding.Count) -ForegroundColor Green
