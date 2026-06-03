#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "[ColorPush] setup started"

if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        if ! command -v curl >/dev/null 2>&1; then
            echo "curl is required to install uv. Please install curl first."
            exit 1
        fi
        echo "[ColorPush] uv not found. Installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv installation finished, but uv is still not on PATH."
    echo "Run: source \$HOME/.local/bin/env"
    exit 1
fi

mkdir -p models runs

echo "[ColorPush] using uv: $(uv --version)"
if [ -f uv.lock ]; then
    uv sync --frozen
else
    uv sync
fi

echo "[ColorPush] setup complete"