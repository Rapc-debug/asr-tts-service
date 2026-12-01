#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -r "$1" ]]; then
    printf 'Usage: bash scripts/smoke-docker.sh /path/to/speech.wav\n' >&2
    exit 2
fi

audio="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ASR_HOST_PORT="${ASR_SMOKE_PORT:-18081}"
if [[ ! "$ASR_HOST_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( ASR_HOST_PORT > 65535 )); then
    printf 'ASR_SMOKE_PORT must be between 1 and 65535\n' >&2
    exit 2
fi

compose=(docker compose --project-directory "$project_root" -f "$project_root/docker-compose.yml" -p "asr-smoke-$$-$RANDOM")
url="http://127.0.0.1:$ASR_HOST_PORT"

# Fail before registering cleanup if the machine has no Docker engine.
docker info >/dev/null

cleanup() {
    status=$?
    if (( status != 0 )); then
        "${compose[@]}" logs --no-color --tail 80 || true
    fi
    "${compose[@]}" down --timeout 10
}
trap cleanup EXIT

"${compose[@]}" up --build --wait --wait-timeout 300
curl -fsS --max-time 10 "$url/health" |
    python3 -c 'import json, sys; h = json.load(sys.stdin); assert h["status"] == "ok" and h["worker_status"] == "ready" and h["cuda_available"], h'
curl -fsS --max-time 10 "$url/api/v1/asr/health" |
    python3 -c 'import json, sys; assert json.load(sys.stdin)["model_loaded"]'
curl -fsS --max-time 120 -F "file=@$audio" "$url/api/v1/asr/recognize" |
    python3 -c 'import json, sys; r = json.load(sys.stdin); assert r["success"] and r["text"].strip(); assert any(s["end"] > s["start"] for s in r["sentences"]); print("GPU container ASR verified:", len(r["text"]), "characters,", len(r["sentences"]), "sentences")'
