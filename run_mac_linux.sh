#!/usr/bin/env bash
# Mac / Linux: bash run_mac_linux.sh   (installs, runs the tests and an offline demo; no API key needed)
set -e
cd "$(dirname "$0")"
[ -f .venv/installed.txt ] || { python3 -m venv .venv; .venv/bin/python -m pip install -q -r requirements.txt; echo ok > .venv/installed.txt; }
.venv/bin/python -m pytest -q
.venv/bin/python demo.py --case "${1:-H04}" --offline
