#!/usr/bin/env bash
# PropVal Analytics — EC2 (Ubuntu 24.04 LTS, t3.micro) bootstrap
# Usage on the instance:
#   chmod +x scripts/ec2_bootstrap.sh && ./scripts/ec2_bootstrap.sh
set -euo pipefail

echo "==> Installing Docker Engine"
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update -y
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker "$USER" || true

echo "==> Building the PropVal API image"
docker build -t propval-api:latest .

echo "==> Running the container on host port 8000"
docker rm -f propval-api 2>/dev/null || true
docker run -d --name propval-api --restart unless-stopped -p 8000:8000 \
  -e INFERENCE_MODE="${INFERENCE_MODE:-local}" \
  -e SAGEMAKER_ENDPOINT_NAME="${SAGEMAKER_ENDPOINT_NAME:-}" \
  -e AWS_REGION="${AWS_REGION:-us-east-1}" \
  propval-api:latest

sleep 5
echo "==> Health check"
curl -s http://127.0.0.1:8000/health; echo
echo "Open http://<EC2_PUBLIC_IP>:8000/docs from your laptop."
