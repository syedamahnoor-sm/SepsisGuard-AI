#!/usr/bin/env bash
# Backend for browser tests: a fresh copy of the bootstrapped data directory, so tests
# never modify outputs/app. Started and stopped by Playwright (playwright.config.ts).
set -euo pipefail
FRONTEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$(cd "$FRONTEND_DIR/.." && pwd)"
SRC="$ROOT_DIR/${SG_E2E_SOURCE:-outputs/app}"
DATA="$FRONTEND_DIR/e2e/.data"
PORT="${SG_E2E_API_PORT:-8765}"

[[ -f "$SRC/app.db" ]] || { echo "missing $SRC; run: uv run sepsis-synth api-bootstrap" >&2; exit 1; }
rm -rf "$DATA"
mkdir -p "$DATA"
cp -a "$SRC/." "$DATA/"
mkdir -p "$FRONTEND_DIR/test-results"
cd "$ROOT_DIR"
# Structured backend log for debugging failed browser tests (gitignored).
exec uv run sepsis-synth serve --host 127.0.0.1 --port "$PORT" --data-dir "$DATA" >"$FRONTEND_DIR/test-results/backend.log" 2>&1
