"""Split policies, input validation and recipe checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import skflow_dsml as ds


class Policies(unittest.TestCase):
    def setUp(self) -> None:
        """Set up the test fixture."""
        i = np.arange(120)
        self.df = pd.DataFrame(
            dict(
                id=i // 4,
                when=pd.Timestamp("2020-01-01") + pd.to_timedelta(i // 2, unit="D"),
                age=20 + i % 30,
                site=np.where(i % 3, "N", "S"),
                notes=np.where(i % 2, "good item", "broken part"),
                label=i % 2,
            )
        )
        self.data = ds.Dataset(self.df)

    def flow(self, **options: object) -> ds.Study:
        """Build the workflow under test."""
        return self.data.workflow(
            "label",
            "classification",
            models=["linear"],
            stable=True,
            text="notes",
            audit="site",
            min_group=3,
            ranges={"age": [18, 90]},
            **options,
        )

    def test_group(self) -> None:
        """Check group."""
        f = self.flow(group="id", exclude=["when"])
        for a, b in [(f.train_idx, f.test_idx)] + [
            (f.train_idx[i], f.train_idx[j]) for i, j in f.folds
        ]:
            self.assertFalse(set(self.df.id.iloc[a]) & set(self.df.id.iloc[b]))
        self.assertEqual(set(f.a), {"notes", "age"})

    def test_time(self) -> None:
        """Check time."""
        self.data = ds.Dataset(self.df.sample(frac=1, random_state=2))
        f = self.flow(time_col="when", exclude=["id"])
        times = self.data.frame.when
        for a, b in [(f.train_idx, f.test_idx)] + [
            (f.train_idx[i], f.train_idx[j]) for i, j in f.folds
        ]:
            self.assertLess(times.iloc[a].max(), times.iloc[b].min())
        self.assertGreater(f.run().score, 0.9)

    def test_recipe(self) -> None:
        """Check recipe."""
        f = self.flow(group="id", exclude=["when"])
        m = f.run()
        self.assertEqual(len(m.run_info["audit"]["groups"]), 2)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "run.json"
            m.report(p)
            x = self.df[m.fields]
            saved = ds.refit(self.data, p)
            pd.testing.assert_series_equal(m.predict_many(x), saved.predict_many(x))
            self.data.frame.loc[0, "age"] = 24
            with self.assertRaisesRegex(ValueError, "changed"):
                ds.refit(self.data, p)

    def test_rules(self) -> None:
        """Check rules."""
        f = self.flow(group="id", exclude=["when"])
        with self.assertRaisesRegex(ValueError, "outside"):
            f.run().predict(dict(age=110, notes="ok"))
        self.data.frame.loc[2, "age"] = -2
        with self.assertRaisesRegex(ValueError, "outside"):
            self.flow(group="id", exclude=["when"])

    def test_strict(self) -> None:
        """Check strict."""
        self.data.frame["copy"] = self.df.label
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.flow(strict=True, exclude=["when", "id"])

    def test_text_vocab(self) -> None:
        """Check text vocab."""
        f = self.flow(time_col="when", exclude=["id"])
        f.b.loc[:, "notes"] = "forbiddenword"
        model = f.run()
        vocab = model.pipeline[0].named_transformers_["text"][-1].vocabulary_
        self.assertNotIn("forbiddenword", vocab)

    def test_batch_debug(self) -> None:
        """Check batch debug."""
        x = np.ones((4, 3))
        self.assertEqual(
            ds.check_batch(x, x, shape=(3,), gradients=[np.array([3, 4])])[
                "gradient_norm"
            ],
            5,
        )
        for bad in (
            dict(shape=(2,)),
            dict(gradients=[x], max_norm=1),
            dict(gradients=[[np.nan]]),
        ):
            with self.assertRaises(ValueError):
                ds.check_batch(x, x, **bad)

    def test_guards(self) -> None:
        """Check guards."""
        for kw in (
            dict(seconds=3),
            dict(group="id", time_col="when"),
            dict(group="label"),
        ):
            with self.assertRaises(ValueError):
                self.flow(**kw)

    def test_repeat(self) -> None:
        """Check repeat."""
        a, b = [self.flow(group="id", exclude=["when"]).run() for _ in range(2)]
        pd.testing.assert_frame_equal(
            a.results.drop(columns="seconds"), b.results.drop(columns="seconds")
        )
