#!/usr/bin/env bash
# Check for optional external tools and print warnings (non-fatal)
set -euo pipefail

missing=()

check() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[WARN] Optional tool not found: $1"
    missing+=("$1")
  else
    echo "[OK] Found optional tool: $1"
  fi
}

check lake
check pandoc
check xelatex
check pdftotext

if [ ${#missing[@]} -gt 0 ]; then
  echo "Some optional tools are missing: ${missing[*]}" >&2
  echo "These tools are optional; the pipeline will continue but some features may be reduced." >&2
fi

exit 0


