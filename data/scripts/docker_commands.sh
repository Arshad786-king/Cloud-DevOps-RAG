#!/usr/bin/env bash
# docker_commands.sh
# Read-only Docker examples. This script inspects the local Docker engine.
# It does not start, stop or delete containers.
# Run it with: bash docker_commands.sh

set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed. Install Docker Desktop and try again."
  exit 1
fi

echo "== Docker version =="
docker version

echo
echo "== Engine information =="
docker info --format 'Containers: {{.Containers}}  Images: {{.Images}}  Driver: {{.Driver}}'

echo
echo "== Running containers =="
docker ps

echo
echo "== All containers =="
docker ps -a

echo
echo "== Local images =="
docker images

echo
echo "== Disk usage =="
docker system df

echo
echo "== Compose projects (if Docker Compose is installed) =="
if docker compose version >/dev/null 2>&1; then
  docker compose ls || echo "No Compose projects found"
else
  echo "Docker Compose is not available"
fi

echo
echo "Done. No container was started, stopped or removed."
