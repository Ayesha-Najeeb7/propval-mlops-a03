# Milestone 2 (d): local Docker container serving a valid /predict request.
Write-Host "> docker images propval-api" -ForegroundColor Yellow
docker images propval-api

Write-Host ""
Write-Host "> docker ps --filter name=propval-api" -ForegroundColor Yellow
docker ps --filter name=propval-api --format "table {{.Names}}`t{{.Image}}`t{{.Status}}`t{{.Ports}}"

Write-Host ""
Write-Host "> docker exec propval-api id" -ForegroundColor Yellow
docker exec propval-api id

Write-Host ""
Write-Host "> curl.exe -s http://127.0.0.1:8000/health" -ForegroundColor Yellow
curl.exe -s http://127.0.0.1:8000/health

Write-Host ""
Write-Host ""
Write-Host "> curl.exe -s -X POST http://127.0.0.1:8000/predict -d `@client/sample_payload.json" -ForegroundColor Yellow
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@client/sample_payload.json"
Write-Host ""
