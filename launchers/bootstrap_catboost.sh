#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
action="$1"
shift
venv=".venv-catboost"
if [[ ! -x "$venv/bin/python" ]]; then
    base="${MLEC_PYTHON:-python3.11}"
    "$base" -c 'import sys,struct; assert sys.version_info[:2] == (3,11) and struct.calcsize("P") == 8'
    "$base" -m venv "$venv"
fi
python="$venv/bin/python"
lock="requirements-python311-lock.txt"
if [[ ! -f "$lock" ]]; then lock="launchers/catboost/requirements-python311-lock.txt"; fi
if ! "$python" -c "from scripts.market_state.experiments.runtime import environment; environment('catboost')" 2>/dev/null; then
    "$python" -m pip install --disable-pip-version-check -r requirements-catboost.txt -c "$lock"
fi
if [[ -f package.manifest.json ]]; then
    "$python" -m scripts.market_state.experiments.portable --verify .
fi
case "$action" in
    A|B)
        exec "$python" -m scripts.market_state.experiments.catboost_run pipeline --route "$action" --resume --execute "$@"
        ;;
    CHECK)
        exec "$python" -m scripts.market_state.experiments.catboost_run preflight --route A "$@"
        ;;
    SMOKE)
        exec "$python" -m scripts.market_state.experiments.catboost_run technical --portable-smoke --execute "$@"
        ;;
esac
