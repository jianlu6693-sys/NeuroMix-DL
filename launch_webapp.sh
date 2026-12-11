#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7860}"

echo "Launching NeuroMix-DL Interactive SMILES Web Server on http://${HOST}:${PORT}"
exec python3 app/app.py --host "${HOST}" --port "${PORT}"
