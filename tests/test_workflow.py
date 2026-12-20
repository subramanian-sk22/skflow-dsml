"""Workflow reuse, inference and report tests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_iris

from skflow_dsml import Dataset


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        """Set up the test fixture."""
        self.df = load_iris(as_frame=True).frame.drop_duplicates()
        self.x = self.df.drop(columns="target").iloc[:6]
        self.flow = Dataset(self.df).workflow(
            "target", "classification", max_candidates=1
        )

    def test_reuse(self) -> None:
        """Check reuse."""
        with patch.object(self.flow, "evaluate", wraps=self.flow.evaluate) as spy:
            table = self.flow.compare()
            count = spy.call_count
            self.assertGreater(count, 0)
            table.loc[0, "pipeline"] = "changed"
            model = self.flow.run()
            self.assertNotEqual(model.selection, "changed")
            self.assertIs(model, self.flow.run())
            self.assertEqual(count, spy.call_count)

    def test_batch(self) -> None:
        """Check batch."""
        model = self.flow.run()
        batch = model.predict_many(self.x.iloc[:, ::-1])
        self.assertTrue(batch.index.equals(self.x.index))
        self.assertEqual(
            batch.tolist(), [model.predict(r) for r in self.x.to_dict("records")]
        )
        with self.assertRaises(ValueError):
            model.predict_many(self.df)

    def test_report(self) -> None:
        """Check report."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            model = self.flow.run()
            model.report(path)
            self.assertEqual(
                json.loads(path.read_text())["diagnosis"]["holdout"], model.score
            )

    def test_duplicate_target(self) -> None:
        """Check duplicate target."""
        flow = Dataset(self.df.assign(copy=self.df.target)).workflow(
            "target", "classification"
        )
        self.assertTrue(any("leakage: copy" in w for w in flow.warnings))
