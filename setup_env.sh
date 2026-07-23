#!/usr/bin/env bash
# =============================================================================
# One-shot reproducible environment setup.
#   ./setup_env.sh          create venv + install pinned deps
# =============================================================================
set -euo pipefail

PY="${PYTHON:-python3}"

echo ">> Creating virtual environment (venv/) ..."
"$PY" -m venv venv

echo ">> Upgrading pip ..."
./venv/bin/python -m pip install --upgrade pip -q

echo ">> Installing dependencies from requirements.txt ..."
./venv/bin/pip install -r requirements.txt

echo ">> Freezing exact versions to requirements-lock.txt ..."
./venv/bin/pip freeze > requirements-lock.txt

echo ""
echo ">> Done. Activate with:  source venv/bin/activate"
echo ">> Run the study with:   python run_pipeline.py"
