"""Offline fallback for environments without coverage.py. Counts traced source lines."""

from __future__ import annotations

import sys
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest


def executable(code: CodeType) -> set[int]:
    """Collect positive line numbers from bytecode, excluding synthetic resume lines."""
    lines = {
        line for _, _, line in code.co_lines() if line and line != code.co_firstlineno
    }
    for const in code.co_consts:
        if isinstance(const, CodeType):
            lines.update(executable(const))
    return lines


def main() -> int:
    """Trace only package frames during pytest and report coverage by source file."""
    files = sorted(Path("skflow_dsml").resolve().glob("*.py"))
    hits: dict[str, set[int]] = {str(f): set() for f in files}

    def trace(frame: FrameType, event: str, arg: Any) -> Any:
        """Track executed lines for package frames only."""
        name = frame.f_code.co_filename
        if name not in hits:
            return None
        if event == "line":
            hits[name].add(frame.f_lineno)
        return trace

    sys.settrace(trace)
    try:
        status = pytest.main(["-v"])
    finally:
        sys.settrace(None)
    total = seen = 0
    print("\nstdlib bytecode line coverage (main thread)")
    for f in files:
        lines = executable(compile(f.read_text(encoding="utf-8"), str(f), "exec"))
        covered = lines & hits[str(f)]
        total += len(lines)
        seen += len(covered)
        print(
            f"{f.name:22} {len(covered):4}/{len(lines):4}  "
            f"{len(covered) / max(1, len(lines)):.1%}"
        )
    print(f"TOTAL {seen}/{total}  {seen / total:.1%}")
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())
