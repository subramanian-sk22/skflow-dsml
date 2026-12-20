"""Command-level checks with real CSV files."""

import json
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest

from demo import tickets
from skflow_dsml.cli import main


def test_all_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Train twice, predict, render a report and compare local history."""
    monkeypatch.chdir(tmp_path)
    f = tickets(n=200)
    f.to_csv("data.csv", index=False)
    f[["age", "channel", "minutes", "note"]].head().to_csv("rows.csv", index=False)
    Path("rules.json").write_text(json.dumps({"ranges": {"age": [18, 90]}}))
    for seed in ("41", "42"):
        main(
            [
                "train",
                "data.csv",
                "resolved",
                "classification",
                "--seed",
                seed,
                "--time-col",
                "when",
                "--audit",
                "region",
                "--history",
                "runs.jsonl",
                "--rules",
                "rules.json",
                "--text",
                "note",
                "--max-candidates",
                "1",
                "-o",
                seed + ".json",
            ]
        )
    assert len(Path("runs.jsonl").read_text().splitlines()) == 2
    main(["predict", "data.csv", "42.json", "rows.csv", "-o", "answers.csv"])
    main(["predict", "data.csv", "42.json", "rows.csv", "-o", "prob.csv", "--proba"])
    assert pd.read_csv("answers.csv").shape == (5, 1)
    assert pd.read_csv("prob.csv").shape == (5, 2)
    main(["report", "42.json", "-o", "report.md"])
    assert "Group error" in Path("report.md").read_text()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["skflow", "compare", "41.json", "42.json"])
    runpy.run_module("skflow_dsml", run_name="__main__")
    output = capsys.readouterr().out
    assert "| 41 |" in output and "| 42 |" in output
    with pytest.raises(SystemExit):
        main(["predict", "data.csv", "42.json", "rows.csv", "-o", "answers.csv"])
    with pytest.raises(SystemExit):
        main(["compare", "42.json"])
