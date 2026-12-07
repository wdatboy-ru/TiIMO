#!/bin/sh
# Разворачивание проекта одной командой (требование N-04): ./setup.sh
# Нужны uv и Python 3.12; данные берутся из remote DVC (см. .dvc/config).
set -e
command -v uv >/dev/null || { echo "нужен uv: https://docs.astral.sh/uv/"; exit 1; }
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/dvc pull
.venv/bin/python -m pytest -q tests
echo "готово: source .venv/bin/activate"
