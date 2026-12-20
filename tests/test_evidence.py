"""Benchmark integrity and release gate behavior."""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import fetch_data as fd
from benchmarks.run import delta, path, samples, summarize


@pytest.mark.parametrize("improvement,want", [(0, "tie"), (1, "win"), (-1, "loss")])
def test_interval(improvement: int, want: str) -> None:
    before = np.arange(5)
    assert delta(before + improvement, before, True)[1] == want
    assert delta(before - improvement, before, False)[1] == want


def test_gate(tmp_path: Path) -> None:
    for mode, score in (("v06", 0.85), ("v07", 0.65)):
        rows = [
            dict(seed=s, fold=f, score=score, seconds=0.2, fits=3, allowed=4)
            for s in range(42, 47)
            for f in (0, 1)
        ]
        d = dict(mode=mode, name="Wine", cls=True, rows=178, peak=20, runs=rows)
        path(tmp_path, "Wine", mode).write_text(json.dumps(d))
    assert summarize(tmp_path, ["Wine"], ["v06", "v07"], tmp_path, "v06") == 2
    with pytest.raises(ValueError):
        samples({**d, "runs": rows[::-1]})


def test_tamper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fd, "CACHE", tmp_path)
    (tmp_path / "CPU.csv").write_text("bad")
    with pytest.raises(ValueError, match="Corrupted"):
        fd.cached("CPU")
