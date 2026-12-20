"""Human-readable Markdown and machine-readable JSON output."""

from __future__ import annotations

import json
from collections import deque
from html import escape
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

Row = dict[str, Any]


def iter_history(path: Path) -> Iterator[Row]:
    """Stream history. O(B) time and O(L) space for maximum record length L."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def history_rows(path: Path | None) -> list[Row]:
    """Keep up to 19 prior entries. O(B) time and O(19L) space for longest line L."""
    if not path or not path.exists():
        return []
    return list(deque(iter_history(path), maxlen=19))


def cell(value: Any) -> str:
    """Escape a Markdown table cell. O(B) time and space."""
    s = f"{value:.5f}" if isinstance(value, float) else str(value)
    return escape(s).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")


def table(rows: Iterable[Row], cols: Sequence[str]) -> str:
    """Render selected columns. O(B) time and space in rendered bytes."""
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines.extend(
        "| " + " | ".join(cell(row.get(c, "–")) for c in cols) + " |" for row in rows
    )
    return "\n".join(lines)


def compare(docs: Sequence[Row]) -> str:
    """Show run metrics side by side. O(r) time and space for r reports."""
    rows = [
        dict(
            dataset=d["run"]["data_sha256"][:12],
            seed=d["run"]["config"]["seed"],
            scheme=d["run"]["scheme"],
            pipeline=d["pipeline"],
            metric=d["metric"],
            score=d["diagnosis"]["holdout"],
        )
        for d in docs
    ]
    return table(rows, ["dataset", "seed", "scheme", "pipeline", "metric", "score"])


def markdown(doc: Row) -> str:
    """Build a report without dependencies. O(B) time and space in output bytes."""
    run = doc["run"]
    audit = run["audit"]
    b = run["budget"]
    cfg = run["config"]
    env = run["environment"]
    quality = (
        "Balanced accuracy averages recall across classes. Higher is better."
        if cfg["task"] == "classification"
        else "MAE is the average absolute error in target units. Lower is better."
    )
    reason = (
        "A three-model vote improved validation accuracy."
        if run.get("members")
        else "The reference won. Review weak inputs before deployment."
        if doc["pipeline"].endswith("/baseline")
        else "Selection used validation performance among surviving candidates."
        if "expected" in run
        else "Selection weighed CV, stress, memory and dropped rows."
        + (
            " A simpler contender can win within one standard error."
            if cfg.get("policy", "legacy") != "legacy"
            else ""
        )
    )
    result = [
        "# SKFlow run",
        f"{run['development']} development rows, {run['holdout']} unseen rows, "
        f"{len(doc['fields'])} features. Tried {b['candidates_used']} candidates.",
        quality,
        reason,
        "CV averages validation folds. Stress repeats validation with random missing "
        "cells. Utility combines quality and penalties. Higher utility is preferred.",
        f"**{doc['pipeline']}** · holdout "
        f"{doc['metric']} {doc['diagnosis']['holdout']:.5f}",
        f"Validation: {run['scheme']} · {len(run['split_sizes'])} folds · "
        f"gap {cfg['gap']} · "
        f"split leakage check: {run['leakage']} (rows and split boundaries).",
        f"SHA-256: `{run['data_sha256']}` · seed {cfg['seed']}",
        f"Python {env['python']} · {env['system']} · SKFlow {env['skflow']}  \n"
        + " · ".join(f"{k} {v}" for k, v in env["packages"].items()),
        "## Ranked finalists and reference",
        table(
            run["leaderboard"],
            ["pipeline", "cv", "stress", "utility", "folds", "status"],
        ),
        "## Search rounds",
        table(run["events"], ["pipeline", "folds", "cv", "utility", "status"]),
        "## Resource plan",
        f"Candidates {b['candidates_used']}/{b['candidates_allowed']} · "
        f"CV fits {b['cv_fits_used']}/{b['cv_fits_allowed']} "
        f"+ {b.get('refit_count', 1)} refit(s) · largest estimate "
        f"{b['largest_estimate_MiB']:.2f}/{b['ram_limit_MiB']:g} MiB · "
        f"LRU hits {b['cache_hits']}",
        "## Feature sensitivity",
        "Mean label flip rate"
        if cfg["task"] == "classification"
        else "Mean absolute prediction change",
        table(run["sensitivity"], ["feature", "change"]),
        "## Group error",
    ]
    if ev := run.get("expected"):
        notes = doc["diagnosis"]["warnings"]
        main = notes[0] if notes else "No automatic warning."
        result.insert(
            1,
            "Main warning — "
            + cell(main)
            + "\n\nRecommended next step — "
            + (
                "Check the flagged issue before deployment."
                if notes
                else "Verify the score on a new labeled batch."
            ),
        )
        result.insert(
            1,
            f"Expected {doc['metric']} {ev['score']:.5f} on reserved data. "
            f"Approximate 95% interval {ev['ci95'][0]:.5f} to {ev['ci95'][1]:.5f}.",
        )
        if "recall" in ev:
            result.insert(
                2,
                f"Macro F1 {ev['macro_f1']:.5f}. Per-class recall "
                + ", ".join(f"{cell(k)} {v:.4f}" for k, v in ev["recall"].items()),
            )
    if "expected" in run:
        result.insert(4, cell(explain_run(doc).splitlines()[1]))
    if profile := run.get("analysis"):
        factors = profile["quality_factors"]
        result.insert(
            -1,
            f"## Development data quality ({profile['quality_score']}/100)\n\n"
            f"Usable cells {factors['usable_cells']:.1%}, "
            f"unique rows {factors['unique_rows']:.1%}, "
            f"varying features {factors['varying_features']:.1%}. "
            + " ".join(map(cell, profile["advice"])),
        )
    if tests := run.get("stress_tests"):
        result.insert(
            -1,
            "## Holdout stress tests\n\n"
            + table(
                [dict(pattern=name, **r) for name, r in tests.items()],
                ["pattern", "field", "score", "drop"],
            ),
        )
    if audit:
        result.extend(
            [
                f"{audit['metric']} · omitted {audit['omitted_rows']} · "
                f"gap {cell(audit['gap'])}",
                table(audit["groups"], ["group", "n", "error", "ci95"]),
            ]
        )
    else:
        result.append("No audit column selected.")
    result.extend(
        [
            "## Experiment history",
            table(
                run["history"], ["task", "seed", "candidates", "pipeline", "holdout"]
            ),
        ]
    )
    if doc["diagnosis"]["warnings"]:
        result.extend(
            [
                "## Warnings",
                "\n".join("- " + cell(w) for w in doc["diagnosis"]["warnings"]),
            ]
        )
    result.extend(
        [
            "## Next steps",
            "Review errors on fresh labeled examples before deployment. "
            "Check group sizes and whether inputs exist at prediction time.",
        ]
    )
    return "\n\n".join(result) + "\n"


def write_report(doc: Row, path: str | Path) -> None:
    """Write a report via atomic replacement. O(B) time and space."""
    from tempfile import NamedTemporaryFile

    dest = Path(path)
    content = (
        html_report(doc)
        if dest.suffix == ".html"
        else markdown(doc)
        if dest.suffix == ".md"
        else json.dumps(
            doc, indent=2, allow_nan=False, default=lambda value: value.item()
        )
        + "\n"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=dest.parent, delete=False
    ) as out:
        out.write(content)
    Path(out.name).replace(dest)


def html_report(doc: Row) -> str:
    """Render a self-contained report with escaped labels and real tables."""
    blocks = []
    in_table = False
    for line in markdown(doc).splitlines():
        if line.startswith("|"):
            if not in_table:
                blocks.append("<table>")
            if line.startswith("|---"):
                continue
            tag = "td" if in_table else "th"
            items = line.strip("|").split("|")
            blocks.append(
                "<tr>"
                + "".join(f"<{tag}>{item.strip()}</{tag}>" for item in items)
                + "</tr>"
            )
            in_table = True
        else:
            if in_table:
                blocks.append("</table>")
                in_table = False
            if line:
                tag = (
                    "h2"
                    if line.startswith("##")
                    else "h1"
                    if line.startswith("#")
                    else "p"
                )
                safe = escape(line.lstrip("# ").replace("**", "").replace("`", ""))
                blocks.append(f"<{tag}>{safe}</{tag}>")
    if in_table:
        blocks.append("</table>")
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<title>SKFlow evaluation</title><style>
body{font:16px/1.5 system-ui;color:#163543;max-width:64rem;margin:auto;padding:2rem}
h1,h2{color:#06645e}table{border-collapse:collapse;width:100%}
td,th{padding:.5rem;text-align:left;border-bottom:1px solid #ccdedb}
th{background:#e6f7f2}p{overflow-wrap:anywhere}
</style><body>"""
        + "\n".join(blocks)
        + "</body></html>"
    )


class Report:
    """Rich report view. Example: display(model.view())."""

    def __init__(self, doc: Row) -> None:
        """Retain a serializable experiment summary."""
        self.doc = doc

    def __repr__(self) -> str:
        """Render Markdown in text notebooks."""
        return markdown(self.doc)

    def _repr_html_(self) -> str:
        """Render inline HTML in Jupyter."""
        return html_report(self.doc)


def explain_run(doc: Row) -> str:
    """Summarize selection and eliminations in O(c) time and space."""
    run = doc["run"]
    leader = run["leaderboard"][0]
    decision = leader.get("decision")
    lines = [f"Selected {doc['pipeline']}."]
    if run.get("members"):
        lines.append("Voting improved cross-validation over each single model.")
    elif decision:
        margin = decision["margin"]
        gain = decision["improvement"]
        lines.append(
            f"Best untuned finalist {decision['default']}. "
            f"Best challenger {decision['challenger']}. "
            f"Validation gain {gain:.5f}. Required margin {margin:.5f}."
        )
        lines.append(
            "The improvement cleared the margin."
            if gain > margin
            else "Kept the untuned model because the gain did not clear the margin."
        )
    elif leader["status"] == "budget fallback":
        lines.append("The budget ended. This is an already completed partial fit.")
    else:
        lines.append(
            "The recorded ranking selected this candidate by validation utility."
        )
    for item in run["plan"]:
        if item.get("decision", "search") != "search":
            lines.append(f"Skipped {item['pipeline']} — {item['decision']}.")
    for e in run["events"]:
        status = e["status"]
        if e["pipeline"] == doc["pipeline"] or status == "promoted":
            continue
        if status == "final":
            status = "did not win the final comparison"
        detail = f" on {e['rows']} training rows" if "rows" in e else ""
        lines.append(f"{e['pipeline']} — {status}{detail}.")
    return "\n".join(lines)


def cards(doc: Row, dest: Path) -> None:
    """Save aggregate metrics, versions and limits alongside a model."""
    from tempfile import NamedTemporaryFile

    run = doc["run"]
    data = {k: run[k] for k in ("development", "holdout", "scheme", "data_sha256")}
    limits = [
        "Only load trusted snapshots.",
        "Recheck performance on new labeled data.",
        "The holdout interval assumes independent rows.",
    ] + doc["diagnosis"]["warnings"]
    metrics = run.get("expected", {"score": doc["diagnosis"]["holdout"]})
    card = dict(
        pipeline=doc["pipeline"],
        fields=doc["fields"],
        data=data,
        metric=doc["metric"],
        metrics=metrics,
        stress=run.get("stress_tests", {}),
        versions=run["environment"],
        limits=limits,
    )
    md = [
        "# Model card",
        cell(doc["pipeline"]),
        f"{doc['metric']} {metrics['score']:.5f}",
        "## Data",
        table([data], list(data)),
        "Features " + ", ".join(map(cell, doc["fields"])),
        "## Metrics",
        cell(metrics),
        "## Limits",
        *map(cell, limits),
        "## Versions",
        cell(card["versions"]),
    ]
    for ext, body in [
        (".card.json", json.dumps(card, indent=2, allow_nan=False)),
        (".card.md", "\n\n".join(md)),
    ]:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=dest.parent, delete=False
        ) as f:
            f.write(body + "\n")
        Path(f.name).replace(Path(str(dest) + ext))
