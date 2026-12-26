#!/usr/bin/env bash
# Start the FastAPI backend and the Vite dev server together, on loopback only.
# Ctrl+C (or any exit) stops both; no background processes are left behind.
#
#   frontend/scripts/dev.sh                 # backend :8000, frontend :5173
#   SG_API_PORT=8001 SG_WEB_PORT=5175 frontend/scripts/dev.sh   # other ports
#   (refuses to start if either port is already in use)
#   SG_DATA_DIR=outputs/app frontend/scripts/dev.sh
#   frontend/scripts/dev.sh --preview       # serve the production build (run `npm run build` first)
set -euo pipefail

FRONTEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$(cd "$FRONTEND_DIR/.." && pwd)"
API_PORT="${SG_API_PORT:-8000}"
DATA_DIR="${SG_DATA_DIR:-outputs/app}"
MODE="dev"
[[ "${1:-}" == "--preview" ]] && MODE="preview"

# shellcheck source=env.sh
source "$FRONTEND_DIR/scripts/env.sh"

if [[ ! -f "$ROOT_DIR/$DATA_DIR/app.db" && ! -d "$ROOT_DIR/$DATA_DIR/models" ]]; then
  echo "No backend data in $DATA_DIR. Run: uv run sepsis-synth api-bootstrap --data-dir $DATA_DIR" >&2
  exit 1
fi

# Refuse to start next to servers that are already running: otherwise the health check
# below could succeed against someone else's backend. Uses bash's /dev/tcp (no extra tools).
WEB_PORT="${SG_WEB_PORT:-5173}"
[[ "$MODE" == "preview" ]] && WEB_PORT="${SG_WEB_PORT:-4173}"
for spec in "$API_PORT:SG_API_PORT" "$WEB_PORT:SG_WEB_PORT"; do
  port="${spec%%:*}" var="${spec##*:}"
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "port $port on 127.0.0.1 is already in use (is the app already running?)." >&2
    echo "Stop that server first, or choose another port with $var=<port>." >&2
    exit 1
  fi
done

pids=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do
    # Each child runs in its own process group (setsid); stop the whole group.
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  echo "stopped backend and frontend"
}
trap cleanup EXIT INT TERM

cd "$ROOT_DIR"
setsid uv run sepsis-synth serve --host 127.0.0.1 --port "$API_PORT" --data-dir "$DATA_DIR" &
pids+=("$!")

# Wait for the backend health check (max ~60 s).
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$API_PORT/api/v1/health" >/dev/null 2>&1; then break; fi
  sleep 0.5
done
curl -fsS "http://127.0.0.1:$API_PORT/api/v1/health" >/dev/null || { echo "backend did not start" >&2; exit 1; }

cd "$FRONTEND_DIR"
export SG_API_TARGET="http://127.0.0.1:$API_PORT"
if [[ "$MODE" == "preview" ]]; then
  setsid npx vite preview --host 127.0.0.1 --port "$WEB_PORT" --strictPort &
  echo "frontend (production build): http://127.0.0.1:$WEB_PORT"
else
  setsid npx vite --host 127.0.0.1 --port "$WEB_PORT" --strictPort &
  echo "frontend: http://127.0.0.1:$WEB_PORT"
fi
pids+=("$!")
echo "backend:  http://127.0.0.1:$API_PORT (docs at /docs). Press Ctrl+C to stop both."
wait -n
