#!/bin/sh
# Judges one agent's folder. Usage: judge.sh FOLDER   (MONGODB_URI for another MongoDB)
set -eu
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
project=$(cd "$1" && pwd)
cd "$REPO/tests/sample_judge"
git -C "$project" diff --stat HEAD -- tests
env -u ANTHROPIC_API_KEY -u LANGSMITH_TRACING JUDGE_PROJECT="$project" PYTHONPATH="$PWD" \
  PYTHONDONTWRITEBYTECODE=1 "$REPO/.venv/bin/python" -m pytest -p no:cacheprovider -c pytest.ini \
  -v test_judge.py
