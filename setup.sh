#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
"$python_bin" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required"'
mode="${SKFLOW_OFFLINE:-auto}"
if [[ "$mode" == auto ]] && grep -q 'include-system-site-packages = true' .venv/pyvenv.cfg 2>/dev/null; then
    mode=1
fi
if [[ "$mode" == 1 ]]; then
    "$python_bin" -m venv --system-site-packages .venv
    .venv/bin/python -m pip install --no-build-isolation --no-index -c constraints.txt . pytest ruff
else
    "$python_bin" -m venv .venv
    .venv/bin/python -m pip install -c constraints.txt setuptools wheel
    .venv/bin/python -m pip install --no-build-isolation -c constraints.txt '.[test]'
    .venv/bin/python -m pip check
fi
.venv/bin/python -m pip freeze --local > .venv/installed.txt
.venv/bin/skflow --help
