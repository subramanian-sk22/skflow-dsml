"""Extra tasks from installed public data. No network or new core package."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd

EXTRA = (
    "WordSim",
    "SimLex",
    "Faces",
    "Microsoft",
    "Stocks",
    "Fault",
    "Bathymetry",
    "Karate",
)
ROOT = Path(__file__).parent / "cache" / "additional"


def source(name: str) -> pd.DataFrame:
    """Generate a fixed task. All decisions are frozen before observing outcomes."""
    mpl = Path(
        distribution("matplotlib").locate_file("matplotlib/mpl-data/sample_data")
    )
    if name in ("WordSim", "SimLex"):
        file = "wordsim353.tsv" if name == "WordSim" else "simlex999.txt"
        p = distribution("gensim").locate_file("gensim/test/test_data/" + file)
        d = pd.read_csv(p, sep="\t", header=None, comment="#", keep_default_na=False)
        return pd.DataFrame(dict(note=d[0] + " " + d[1], target=pd.to_numeric(d[2])))
    if name == "Faces":
        p = distribution("scikit-image").locate_file("skimage/data/lfw_subset.npy")
        x = np.load(p, allow_pickle=False).reshape(200, 5, 5, 5, 5).mean(axis=(2, 4))
        return pd.DataFrame(x.reshape(200, 25)).assign(target=np.arange(200) < 100)
    if name == "Microsoft":
        d = pd.read_csv(mpl / "msft.csv")
        return d[["Open", "High", "Low", "Close"]].assign(target=d.Volume)
    if name == "Stocks":
        d = pd.read_csv(mpl / "Stocks.csv", comment="#")[["IBM", "AAPL", "MSFT", "XRX"]]
        return d.pct_change(fill_method=None).dropna().rename(columns={"IBM": "target"})
    if name in ("Fault", "Bathymetry"):
        with np.load(
            mpl / ("jacksboro_fault_dem.npz" if name == "Fault" else "topobathy.npz"),
            allow_pickle=False,
        ) as z:
            v = z["elevation" if name == "Fault" else "topo"]
        i, j = np.where(np.isfinite(v))
        return pd.DataFrame(dict(row=i, col=j, target=v[i, j])).sample(
            n=320, random_state=89
        )
    import networkx as nx

    g = nx.karate_club_graph()
    return pd.DataFrame(
        dict(
            degree=dict(g.degree()),
            between=nx.betweenness_centrality(g),
            close=nx.closeness_centrality(g),
            clustering=nx.clustering(g),
            target=nx.get_node_attributes(g, "club"),
        )
    )


def prepare() -> None:
    """Materialize the held-out suite, without importing optional data at runtime."""
    ROOT.mkdir(parents=True, exist_ok=True)
    sums = {}
    for name in EXTRA:
        raw = source(name).to_csv(index=False).encode()
        sums[name] = hashlib.sha256(raw).hexdigest()
        (ROOT / f"{name}.csv").write_bytes(raw)
    (ROOT / "manifest.json").write_text(json.dumps(sums, indent=2))


def load(name: str) -> tuple[pd.DataFrame, bool]:
    p = ROOT / f"{name}.csv"
    if (
        hashlib.sha256(p.read_bytes()).hexdigest()
        != json.loads((ROOT / "manifest.json").read_text())[name]
    ):
        raise ValueError("Extra data checksum failed")
    return pd.read_csv(p), name in ("Karate", "Faces")


if __name__ == "__main__":
    prepare()
