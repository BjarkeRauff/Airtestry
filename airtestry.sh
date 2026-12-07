#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    echo "[Airtestry] Launching with .venv/bin/python..."
    exec "$SCRIPT_DIR/.venv/bin/python" -u "$SCRIPT_DIR/main.py" "$@"
fi

echo "[Airtestry] Could not find .venv/bin/python."
echo "Please create the virtual environment first (see README.md)."
exit 1
