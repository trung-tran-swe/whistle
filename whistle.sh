#!/usr/bin/env bash
set -euo pipefail

ProjectRoot="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
Python="$ProjectRoot/.venv/bin/python"
Receipt="$ProjectRoot/installation.json"

if [[ ! -f "$Python" ]]; then
    echo "whistle: virtual environment not found: $Python" >&2
    exit 1
fi

exec "$Python" -m whistle run --receipt "$Receipt" --hotkey "<ctrl>+<space>" --mode hold "$@"
