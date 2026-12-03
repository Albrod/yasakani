#!/usr/bin/env bash
# YASAKANI quickstart launcher for Linux (Ubuntu / Debian / Rocky / WSL2)
# Apache License 2.0 - part of https://github.com/yasakani-dev/yasakani
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "${SCRIPT_DIR}/quickstart/quickstart.py" ]]; then
  QS_PY="${SCRIPT_DIR}/quickstart/quickstart.py"
elif [[ -f "${SCRIPT_DIR}/quickstart.py" ]]; then
  QS_PY="${SCRIPT_DIR}/quickstart.py"
else
  echo "Error: quickstart.py was not found next to START.sh." >&2
  exit 1
fi

PY=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      PY="$cand"
      break
    fi
  fi
done

if [[ -z "$PY" ]]; then
  echo ""
  echo "  Python 3.10 or newer was not found on this computer."
  echo ""
  echo "  Install Python 3.10+ and venv support, then run ./START.sh again:"
  echo "    Ubuntu / Debian : sudo apt update && sudo apt install -y python3 python3-venv python3-pip"
  echo "    Fedora / Rocky  : sudo dnf install -y python3 python3-pip"
  echo ""
  exit 1
fi

exec "$PY" "$QS_PY" "$@"
