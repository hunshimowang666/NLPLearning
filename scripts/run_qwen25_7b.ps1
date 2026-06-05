$ErrorActionPreference = "Continue"
$env:OLLAMA_MODELS = "E:\OllamaModels"

Write-Host "Qwen2.5 7B local chat"
Write-Host "Type /bye to exit. Closing this window ends the chat."
Write-Host ""

try {
    & "E:\Ollama\ollama.exe" run qwen2.5:7b --keepalive 0s
}
finally {
    & "E:\Ollama\ollama.exe" stop qwen2.5:7b 2>$null | Out-Null
}
