#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/web"
if [ ! -d node_modules ]; then
  echo "Installing web dependencies..."
  npm install
fi
if [ ! -d dist ]; then
  echo "Building REMUS-JAX Telemetry Workbench..."
  npm run build
fi
echo "Starting REMUS-JAX Telemetry Workbench at http://127.0.0.1:4173 ..."
(sleep 1 && open "http://127.0.0.1:4173") &
npx vite preview --port 4173 --host 127.0.0.1
