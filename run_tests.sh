#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p evidence
py=.venv/bin/python
{
    # An activated venv can see system packages without their console scripts.
    lint=.venv/bin/ruff
    if [[ ! -x "$lint" ]]; then
        lint=$(command -v ruff || "$py" -c 'import sys; print(sys.base_prefix + "/bin/ruff")')
    fi
    if [[ ! -x "$lint" ]]; then
        echo "Ruff missing. Run .venv/bin/python -m pip install --ignore-installed --no-deps 'ruff>=0.11,<0.12'" >&2
        exit 1
    fi
    "$lint" check skflow_dsml tests benchmarks ./*.py
    if "$py" -c 'import coverage' 2>/dev/null; then
        "$py" -m coverage run --source=skflow_dsml -m pytest -q
        "$py" -m coverage report -m --precision=2 --fail-under=95
    else
        "$py" line_coverage.py
    fi
} 2>&1 | tee evidence/tests.txt
