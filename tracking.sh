#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python_bin=python
if [ -x .venv/bin/python ]; then python_bin=.venv/bin/python; fi
exec "$python_bin" -m mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination "$PWD/artifacts" --host 127.0.0.1 --port 5000 --workers 1
