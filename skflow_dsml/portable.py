"""Local, self-contained exploration and Python recipe export."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from .reporting import html_report


def dashboard(model, path):
    """Generate a filterable offline evaluation dashboard with escaped user text."""
    dest = Path(path)
    if dest.suffix != ".html":
        raise ValueError("Choose an HTML path")
    info = model.run_info
    quality = info.get("analysis", {}).get("quality_score", "—")
    budget = info["budget"]
    rows = "".join(
        f"<tr><td>{escape(str(r.pipeline))}</td><td>{r.cv:.5g}</td>"
        f"<td>{r.stress:.5g}</td><td>{r.seconds:.3f}</td></tr>"
        for r in model.results.itertuples()
    )
    panel = f"""<section><small>SKFLOW / EXPERIMENT</small>
<h1>{escape(model.selection)}</h1>
<p>Quality {quality}/100 · {budget["cv_fits_used"]} validation fits ·
Held-out {"balanced accuracy" if model.cls else "MAE"} {model.score:.5g}</p>
<label>Filter pipelines <input type="search" id="query"></label>
<table><thead><tr><th>Pipeline</th><th>Validation</th><th>Stress</th>
<th>Seconds</th></tr></thead><tbody id="runs">{rows}</tbody></table></section>
<script>document.querySelector('#query').oninput=function(){{
for(const r of document.querySelectorAll('#runs tr'))
r.hidden=!r.cells[0].textContent.toLowerCase().includes(this.value.toLowerCase());
}}</script><details><summary>Full evaluation and data quality</summary>"""
    html = html_report(model.summary()).replace("<body>", "<body>" + panel)
    with dest.open("x", encoding="utf-8") as out:
        out.write(html.replace("</body>", "</details></body>"))
    return dest


def export_code(model, path):
    """Export a single Python script with vendored source for offline refitting."""
    dest = Path(path)
    if dest.suffix != ".py" or not model.run_info["budget"]["refit_count"]:
        raise ValueError("Use a .py file and a completed refit")
    # Ship source as text, never weights or pickled objects.
    root = Path(__file__).parent
    sources = {p.name: p.read_text(encoding="utf-8") for p in sorted(root.glob("*.py"))}
    doc = model.summary()
    doc["run"] = {**doc["run"], "history": []}
    recipe = json.dumps(doc, default=lambda v: v.item(), allow_nan=False)
    script = (
        '''"""Offline SKFlow refit. Inputs are training, feature and output CSVs.
Requires matching NumPy, pandas, SciPy and scikit-learn versions.
Embedded SKFlow DSML source is licensed under Apache-2.0.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

RECIPE = '''
        + repr(recipe)
        + """


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_csv")
    parser.add_argument("features_csv")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "skflow_dsml"
        package.mkdir()
        for name, source in SOURCES.items():
            (package / name).write_text(source, encoding="utf-8")
        sys.path.insert(0, tmp)
        import skflow_dsml as sk
        report = root / "recipe.json"
        report.write_text(RECIPE, encoding="utf-8")
        model = sk.refit(sk.read_csv(args.training_csv), report)
        features = pd.read_csv(args.features_csv)
        predictions = model.predict_many(features)
        predictions.to_csv(args.output_csv, index=False, mode="x")
        print(model.selection, model.score)


SOURCES = """
        + repr(sources)
        + """

if __name__ == "__main__":
    main()
"""
    )
    with dest.open("x", encoding="utf-8") as out:
        out.write(script)
    return dest
