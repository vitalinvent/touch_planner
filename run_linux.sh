#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Create the virtual environment and install requirements first:"
  echo "python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi
exec .venv/bin/python main.py
