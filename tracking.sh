#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec python -m mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination "$PWD/artifacts" --host 127.0.0.1 --port 5000 --workers 1
