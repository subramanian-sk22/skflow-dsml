"""Dataset preparation, resource planning and regression tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from skflow_dsml import Dataset, read_csv


def housing_sample() -> Dataset:
    """Generate a reproducible housing example."""
    rng = np.random.default_rng(77)
    size = rng.uniform(500, 2400, 360)
    rooms = np.round(size / 470 + rng.normal(0, 0.45, len(size)))
    zone = rng.choice(["A", "B", "C"], len(size))
    price = (
        42 * size
        + 5000 * rooms
        + 13000 * (zone == "A")
        + rng.normal(0, 3200, len(size))
    )
    size[rng.random(len(size)) < 0.16] = np.nan
    return Dataset(pd.DataFrame(dict(size=size, rooms=rooms, zone=zone, price=price)))


class Checks(unittest.TestCase):
    def setUp(self) -> None:
        """Set up the test fixture."""
        self.data = Dataset(
            pd.DataFrame(
                dict(
                    id=range(60),
                    size=range(60),
                    zone=[" A ", "B", None] * 20,
                    price=np.arange(60) * 3 + 10,
                )
            )
        )

    def test_modes(self) -> None:
        """Check modes."""
        d = self.data
        self.assertEqual(d.clean("suggest")["missing"]["zone"], 20)
        self.assertEqual(d.clean().frame.zone[0], "A")
        self.assertEqual(d.frame.zone[0], " A ")
        self.assertNotIn("zone", d.clean("manual", drop=["zone"]).frame)

    def test_index(self) -> None:
        """Check index."""
        with self.assertRaises(ValueError):
            self.data.set_index("zone")
        self.assertNotIn("id", self.data.set_index("id").frame)

    def test_regression(self) -> None:
        """Check regression."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            self.data.frame.to_csv(path, index=False)
            d = read_csv(path).clean().set_index("id")
            d.frame.loc[4, "size"] = np.nan
            m = d.train("price", "regression")
            self.assertTrue(np.isfinite(m.predict(dict(size=10, zone="unseen"))))
            with self.assertRaises(ValueError):
                m.predict({"size": 10})

    def test_history(self) -> None:
        """Check history."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.jsonl"
            d = Dataset(load_iris(as_frame=True).frame).clean(
                "manual", deduplicate=True
            )
            for _ in range(2):
                m = d.train("target", "classification", path)
                self.assertGreater(m.score, 0.7)
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_missing_label(self) -> None:
        """Check missing label."""
        self.data.frame.loc[2, "price"] = np.nan
        with self.assertRaises(ValueError):
            self.data.train("price", "regression")

    def test_plan_never_fits(self) -> None:
        """Check plan never fits."""
        from unittest.mock import patch

        with patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError):
            p = self.data.recommend("price", "regression", ram_mb=0.1)
            self.assertTrue(p.eligible.any())
            self.assertFalse(p.eligible.all())

    def test_history_changes_priority(self) -> None:
        """Check history changes priority."""
        import json

        from skflow_dsml import Study

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.jsonl"
            study = Study(self.data.frame, "price", "regression", path, ram_mb=256)
            self.assertEqual(study.plan().iloc[0].pipeline, "median/linear")
            r = dict(task="regression", profile=study.profile.tolist(), winner="forest")
            path.write_text(json.dumps(r) + "\n")
            self.assertEqual(study.plan().iloc[0].pipeline, "median/forest")

    def test_budget(self) -> None:
        """Check budget."""
        with self.assertRaises(ValueError):
            self.data.train("price", "regression", ram_mb=0.00001)
        with self.assertRaises(ValueError):
            self.data.recommend("price", "regression", mask=1)

    def test_stress(self) -> None:
        """Check stress."""
        d = housing_sample()
        m = d.train("price", "regression", ram_mb=256, max_candidates=1)
        self.assertEqual(len(m.results), 2)
        self.assertGreater(m.diagnose()["stress"], m.diagnose()["validation"])
        self.assertEqual(len(m.sensitivity(dict(size=1500, rooms=3, zone="B"))), 3)
        self.assertGreater(m.results.iloc[0].stress_damage, 0)

    def test_impact(self) -> None:
        """Check impact."""
        t = housing_sample().cleaning_impact("price", "regression", ram_mb=0.5)
        self.assertTrue((t[t.pipeline.str.startswith("drop")].loss > 0).all())
        self.assertTrue(
            {"mean/linear", "median/linear", "drop/linear"} <= set(t.pipeline)
        )
