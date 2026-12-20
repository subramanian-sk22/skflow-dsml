"""Cache data from pinned distribution archives. Never install or execute them."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from importlib.metadata import distribution
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

CACHE = Path(__file__).parent / "cache"
LOCK = Path(__file__).parent / "checksums.json"
VERSIONS = {"scikit-learn": "1.6.0", "plotly": "6.7.0", "gensim": "4.4.0"}
TABLES = {
    "CPU": (561, 52739),
    "Zoo": (62, 52352),
    "Glass": (40675, 4965250),
    "Penguins": (42585, 21854866),
    "Titanic": (40945, 16826755),
    "Australian": (292, 49822),
}
PLOTS = {
    "Tips": "tips",
    "Gapminder": "gapminder",
    "Carshare": "carshare",
    "Election": "election",
}
NAMES = [*TABLES, *PLOTS, "Cancer", "Linnerud", "Reviews"]
CLASS = {"Zoo", "Glass", "Penguins", "Titanic", "Australian", "Cancer", "Reviews"}


class Source:
    """Read only named data files from installed packages or published wheels."""

    def __init__(self, local: bool) -> None:
        self.local = local
        self.archives: dict[str, ZipFile] = {}

    def read(self, package: str, member: str) -> bytes:
        """Verify the wheel hash before extracting a member into memory."""
        if self.local:
            dist = distribution(package)
            if dist.version != VERSIONS[package]:
                raise ValueError(f"Expected {package} {VERSIONS[package]}")
            return Path(dist.locate_file(member)).read_bytes()
        if package not in self.archives:
            url = f"https://pypi.org/pypi/{package}/{VERSIONS[package]}/json"
            with urlopen(url, timeout=30) as response:
                records = json.load(response)["urls"]
            item = next(
                r
                for r in records
                if r["filename"].endswith(".whl")
                and (
                    "none-any" in r["filename"]
                    or "cp312-cp312-manylinux" in r["filename"]
                )
            )
            with urlopen(item["url"], timeout=90) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != item["digests"]["sha256"]:
                raise ValueError("Archive checksum mismatch")
            self.archives[package] = ZipFile(io.BytesIO(raw))
        return self.archives[package].read(member)

    def frame(self, name: str) -> pd.DataFrame:
        """Select predictors before splitting and remove outcome-derived fields."""

        def sk(path: str) -> bytes:
            return self.read("scikit-learn", "sklearn/datasets/" + path)

        if name in TABLES:
            key, num = TABLES[name]
            raw = sk(f"tests/data/openml/id_{key}/data-v1-dl-{num}.arff.gz")
            rows = [
                s
                for s in gzip.decompress(raw).decode().splitlines()
                if s and s[0] not in "%@"
            ]
            if name == "Australian":
                data = []
                for row in rows:
                    v = [0.0] * 15
                    for pair in row.strip("{}").split(","):
                        pos, val = pair.split()
                        v[int(pos)] = float(val)
                    data.append(v)
                f = pd.DataFrame(data)
            else:
                f = pd.read_csv(
                    io.StringIO("\n".join(rows)), header=None, na_values="?"
                )
            if name == "Titanic":
                f = f[[0, 3, 4, 5, 6, 8, 10, 1]].copy()
            if name == "Zoo":
                f = f.drop(columns=[0, 4])
                f[17] = (f[17] == "mammal").astype(int)
                f = f.astype(int)
            target = 0 if name in ("Penguins", "Australian") else f.columns[-1]
            y = f.pop(target)
            f.columns = [f"x{i}" for i in range(f.shape[1])]
            return f.assign(target=y)
        if name in PLOTS:
            raw = self.read(
                "plotly", f"plotly/package_data/datasets/{PLOTS[name]}.csv.gz"
            )
            f = pd.read_csv(io.BytesIO(gzip.decompress(raw)))
            if name == "Gapminder":
                f = f.loc[f.year == 2007, ["continent", "pop", "gdpPercap", "lifeExp"]]
            if name == "Election":
                f = f[["Coderre", "Bergeron", "Joly"]]
            target = {
                "Tips": "tip",
                "Gapminder": "lifeExp",
                "Carshare": "car_hours",
                "Election": "Joly",
            }[name]
            return f.rename(columns={target: "target"})
        if name == "Cancer":
            f = pd.read_csv(
                io.BytesIO(sk("data/breast_cancer.csv")), skiprows=1, header=None
            )
            return f.rename(columns={30: "target"})
        if name == "Linnerud":

            def read(part: str) -> pd.DataFrame:
                return pd.read_csv(
                    io.BytesIO(sk(f"data/linnerud_{part}.csv")), sep=r"\s+"
                )

            return read("exercise").assign(target=read("physiological").iloc[:, 0])
        reviews = self.read("gensim", "gensim/test/test_data/pang_lee_polarity.cor")
        pairs = [s.split(maxsplit=1) for s in reviews.decode("latin1").splitlines()]
        return pd.DataFrame(
            [(text, int(label == "__label__pos")) for label, text in pairs],
            columns=["note", "target"],
        )


def cached(name: str) -> pd.DataFrame:
    """Validate every CSV before use. No fallback to network."""
    raw = (CACHE / f"{name}.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(LOCK.read_text())[name]:
        raise ValueError(f"Corrupted cache for {name}. Run fetch_data.py --refresh.")
    return pd.read_csv(io.BytesIO(raw))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--installed", action="store_true", help="Use pinned installed data only."
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    src = Source(args.installed)
    lock = json.loads(LOCK.read_text())
    for name in NAMES:
        path = CACHE / f"{name}.csv"
        if args.refresh or not path.exists():
            raw = src.frame(name).to_csv(index=False, lineterminator="\n").encode()
            if hashlib.sha256(raw).hexdigest() != lock[name]:
                raise ValueError(f"Source changed for {name}")
            path.write_bytes(raw)
        print(name, len(cached(name)))


if __name__ == "__main__":
    main()
