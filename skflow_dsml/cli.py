"""CSV training, batch scoring and JSON report utilities."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Sequence

import pandas as pd

from .analysis import Analysis, analyze
from .api import AutoML, refit
from .dataset import read_csv
from .insights import clean, drift_check, leakage_check
from .optimization import GOALS, find, improve_model
from .provenance import environment
from .quickstart import train as quick_train
from .registry import REGISTRY
from .reporting import compare, explain_run, markdown, write_report
from .specialized import forecast


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch one local operation. Training and prediction delegate to the API."""
    p = argparse.ArgumentParser(prog="skflow", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Fit a CSV and save .skf or .json")
    train.add_argument("--save", type=Path, help="Also save the fitted model as .skf")
    train.add_argument("csv", type=Path)
    train.add_argument("target")
    profile = sub.add_parser(
        "analyze",
        aliases=["analiyes", "analyse"],
        help="Profile a CSV without training",
    )
    profile.add_argument("csv", type=Path)
    profile.add_argument("target", nargs="?")
    profile.add_argument("--text")
    for action in ("find", "leakage_check", "clean", "forecast"):
        parser = sub.add_parser(action)
        parser.add_argument("csv", type=Path)
        parser.add_argument("target")
        if action == "forecast":
            parser.add_argument("--time-col")
            parser.add_argument("--horizon", type=int, default=1)
        if action == "find":
            parser.add_argument("--text")
    drift = sub.add_parser("drift_check")
    drift.add_argument("reference", type=Path)
    drift.add_argument("incoming", type=Path)
    for action in ("improve_model", "export_code", "dashboard"):
        parser = sub.add_parser(action)
        parser.add_argument("source", type=Path)
        if action == "improve_model":
            parser.add_argument("csv", type=Path)
            parser.add_argument("--max-attempts", type=int, default=3)
        parser.add_argument("-o", "--output", type=Path, required=True)
    train.add_argument("--resources", choices=["auto"])
    train.add_argument("--optimization", choices=list(GOALS))
    train.add_argument("--memory", type=Path)
    train.add_argument("--engineer", action="store_true", default=None)
    train.add_argument("--mode", choices=("automatic", "manual", "suggestion"))
    train.add_argument(
        "--policy", choices=("adaptive", "confidence", "exhaustive", "pilots", "legacy")
    )
    train.add_argument("--config", type=Path)
    train.add_argument("--preset", choices=["quick", "balanced", "thorough"])
    train.add_argument("--progress", action="store_true", default=None)
    train.add_argument("task", nargs="?", choices=("classification", "regression"))
    train.add_argument("-o", "--output", type=Path, required=True)
    train.add_argument("--history", type=Path)
    train.add_argument("--rules", type=Path, help="JSON with ranges, allowed, required")
    for name in ("text", "audit", "group", "time-col"):
        train.add_argument("--" + name)
    for name, default in (
        ("seed", None),
        ("min-group", None),
        ("max-candidates", None),
        ("gap", None),
        ("top-k", None),
    ):
        train.add_argument("--" + name, type=int, default=default)
    train.add_argument("--ram-mb", type=float)
    train.add_argument("--time-budget")
    train.add_argument("--memory-ceiling-mb", type=float)
    train.add_argument("--one-se", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--train-mask", type=float)
    train.add_argument("--category-cap", type=int)
    train.add_argument("--text-mode", choices=("words", "chars", "both"))
    train.add_argument("--trials", type=int, default=None)
    train.add_argument("--n-jobs", type=int, default=None)
    train.add_argument(
        "--models",
        nargs="+",
        choices=list(REGISTRY),
        default=None,
    )
    train.add_argument("--exclude", nargs="+", default=None)
    train.add_argument("--strict", action="store_true", default=None)
    pred = sub.add_parser("predict", help="Predict from a trusted .skf and feature CSV")
    pred.add_argument("source", type=Path)
    pred.add_argument("rows", type=Path)
    pred.add_argument("legacy_rows", type=Path, nargs="?", help=argparse.SUPPRESS)
    pred.add_argument("-o", "--output", type=Path, required=True)
    pred.add_argument("--proba", action="store_true")
    report = sub.add_parser("report", help="Render a run as Markdown")
    report.add_argument("recipe", type=Path)
    report.add_argument("-o", "--output", type=Path)
    comp = sub.add_parser("compare", help="Compare saved runs")
    comp.add_argument("runs", type=Path, nargs="+")
    sub.add_parser("doctor", help="Check dependencies and run a local smoke test")
    init = sub.add_parser("init", help="Create a starter configuration")
    init.add_argument("-o", "--output", type=Path, default=Path("skflow.yaml"))
    explain = sub.add_parser("explain-run", help="Explain selection and eliminations")
    explain.add_argument("recipe", type=Path)
    examples = dict(
        analyze="analyze data.csv label",
        find="find data.csv label",
        leakage_check="leakage_check data.csv label",
        clean="clean data.csv label",
        forecast="forecast data.csv value --time-col date",
        drift_check="drift_check before.csv after.csv",
        improve_model="improve_model model.skf data.csv -o tuned.skf",
        export_code="export_code model.skf -o pipeline.py",
        dashboard="dashboard model.skf -o dashboard.html",
        train="train data.csv label classification -o model.skf",
        predict="predict model.skf rows.csv -o predictions.csv",
        report="report run.json -o run.md",
        compare="compare a.json b.json",
        init="init -o skflow.yaml",
        doctor="doctor",
    )
    examples["explain-run"] = "explain-run model.skf"
    for name, parser in sub.choices.items():
        parser.epilog = "Example: skflow " + examples.get(name, examples["analyze"])
    p.epilog = train.epilog
    args = vars(p.parse_args(argv))
    command = args.pop("command")
    dest = args.pop("output", None)
    try:
        if command == "find":
            print(find(args["csv"], args["target"], text=args["text"]))
            return
        if command in ("leakage_check", "clean", "drift_check"):
            if command == "drift_check":
                result = drift_check(**args)
            elif command == "clean":
                result = clean(args["csv"], target=args["target"])
            else:
                result = leakage_check(args["csv"], args["target"])
            print(json.dumps(result, indent=2, allow_nan=False))
            return
        if command == "forecast":
            print(forecast(args.pop("csv"), **args).to_json(orient="records"))
            return
        if command in ("improve_model", "dashboard", "export_code"):
            fitted = AutoML.load(args["source"]).model
            if command == "improve_model":
                if (
                    dest.suffix != ".skf"
                    or dest.exists()
                    or any(
                        Path(str(dest) + s).exists() for s in (".card.json", ".card.md")
                    )
                ):
                    raise ValueError("Use a new .skf destination")
                tuned = improve_model(
                    fitted, args["csv"], max_attempts=args["max_attempts"]
                )
                tuned.save(dest)
                print(json.dumps(tuned.run_info["improvement"]))
            else:
                print(getattr(fitted, command)(dest))
            return
        if command in ("analyze", "analyse", "analiyes"):
            print(analyze(args["csv"], args["target"], text=args["text"]))
            return
        if command == "train":
            csv = args.pop("csv")
            rules = args.pop("rules")
            snapshot = args.pop("save")
            if dest.suffix == ".skf" and snapshot is None:
                snapshot = dest
                dest = None
            outputs = [f for f in (snapshot, dest) if f]
            if snapshot:
                outputs.extend(
                    Path(str(snapshot) + suffix)
                    for suffix in (".card.json", ".card.md")
                )
            if (
                len({v.resolve() for v in outputs}) != len(outputs)
                or (dest and dest.suffix != ".json")
                or (snapshot and snapshot.suffix != ".skf")
                or {f.resolve() for f in outputs}
                & {
                    path.resolve()
                    for path in (csv, rules, args["history"], args["config"])
                    if path is not None
                }
            ):
                raise ValueError(
                    "Use distinct .json and .skf outputs to preserve inputs."
                )
            if args.get("memory") and args["memory"].resolve() in {
                f.resolve()
                for f in (csv, rules, args["config"], args["history"], *outputs)
                if f
            }:
                raise ValueError("Use a separate SQLite memory file")
            if args["history"] and args["history"].resolve() in {
                f.resolve() for f in (csv, rules, args["config"]) if f
            }:
                raise ValueError("History would overwrite input. Use a separate JSONL.")
            if rules:
                values = json.loads(rules.read_text(encoding="utf-8"))
                if not isinstance(values, dict) or set(values) - {
                    "allowed",
                    "ranges",
                    "required",
                }:
                    raise ValueError("Invalid rule file")
                args.update(values)
            args = {k: v for k, v in args.items() if v is not None}
            if (
                bool(
                    set(args)
                    & {
                        "mode",
                        "optimization",
                        "resources",
                        "memory",
                        "engineer",
                        "policy",
                    }
                )
                or "config" in args
                or "preset" in args
                or "task" not in args
            ):
                model = quick_train(csv, **args)
            else:
                model = read_csv(csv).train(**args)
            if isinstance(model, Analysis):
                if snapshot:
                    raise ValueError(
                        "Suggestion mode requires JSON output without --save"
                    )
                dest.write_text(str(model) + "\n", encoding="utf-8")
                print(model.summary())
                return
            if snapshot:
                model.save(snapshot)
            if dest:
                model.report(dest)
            print(markdown(model.summary()), end="")
        elif command == "predict":
            if args["legacy_rows"]:
                warnings.warn(
                    "CSV refit is deprecated. Use predict model.skf rows.csv.",
                    FutureWarning,
                    stacklevel=2,
                )
                model = refit(read_csv(args["source"]), args["rows"])
                args["rows"] = args["legacy_rows"]
            else:
                model = AutoML.load(args["source"]).model
            rows = pd.read_csv(args["rows"])
            out = (
                model.predict_proba(rows) if args["proba"] else model.predict_many(rows)
            )
            out.to_csv(dest, index=False, mode="x")
            print(f"Scored {len(rows)} rows")
        elif command == "doctor":
            from sklearn.datasets import load_iris

            x, y = load_iris(as_frame=True, return_X_y=True)
            fitted = AutoML(max_candidates=1, models=["linear"]).fit(x, y)
            print(json.dumps(environment()), "Self-test OK", len(fitted.predict(x)))
        elif command == "init":
            with dest.open("x", encoding="utf-8") as out:
                print('{"preset": "balanced", "seed": 42}', file=out)
            print("Created", dest)
        elif command in ("report", "explain-run"):
            doc = (
                AutoML.load(args["recipe"]).model.summary()
                if args["recipe"].suffix == ".skf"
                else json.loads(args["recipe"].read_text(encoding="utf-8"))
            )
            if command == "explain-run":
                print(explain_run(doc))
                return
            if dest:
                if (
                    dest.suffix not in (".md", ".html")
                    or dest.resolve() == args["recipe"].resolve()
                ):
                    raise ValueError("Use a distinct .md or .html output")
                write_report(doc, dest)
            print(markdown(doc), end="")
        else:
            if len(args["runs"]) < 2:
                raise ValueError("Supply at least two runs")
            print(
                compare(
                    [json.loads(f.read_text(encoding="utf-8")) for f in args["runs"]]
                )
            )
    except OSError as exc:
        p.exit(1, f"{exc}. Check paths and choose a new writable output.\n")
    except (KeyError, ValueError, TypeError, TimeoutError, MemoryError) as exc:
        p.error(f"{exc}. Check input columns and settings with skflow {command} --help")
