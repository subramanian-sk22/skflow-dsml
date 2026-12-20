"""Real-data demo. The tickets helper remains for historical regression tests."""

import numpy as np
import pandas as pd


def tickets(seed: int = 42, n: int = 600) -> pd.DataFrame:
    """Generate noisy support ticket signals. O(n) time and space."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 76, n).astype(float)
    region = rng.choice(["north", "south"], n)
    label = rng.integers(0, 2, n)
    signal = label ^ (rng.random(n) < np.where(region == "north", 0.12, 0.21))
    age[rng.random(n) < 0.08] = np.nan
    return pd.DataFrame(
        dict(
            when=pd.date_range("2025-01-01", periods=n, freq="h"),
            region=region,
            age=age,
            channel=rng.choice(["app", "email"], n),
            note=np.where(signal, "resolved thanks", "still waiting"),
            minutes=np.maximum(0, rng.normal(26 - 8 * label, 10, n)).round(1),
            resolved=label,
        )
    )


def main() -> None:
    """Demonstrate the public API on recorded wine measurements."""
    from sklearn.datasets import load_wine
    from sklearn.model_selection import train_test_split

    import skflow_dsml as sk

    data = load_wine(as_frame=True).frame
    development, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data.target
    )
    print(sk.analyze(development, "target").summary())
    print(sk.leakage_check(development, "target"))
    print(sk.find(development, "target").candidates)
    model = sk.train(development, "target", policy="adaptive")
    selected = sk.improve_model(model, development, max_attempts=2)
    print(selected.run_info["improvement"])
    prediction = selected.predict(test[selected.fields])
    print("Independent accuracy", float((prediction == test.target).mean()))


if __name__ == "__main__":
    main()
