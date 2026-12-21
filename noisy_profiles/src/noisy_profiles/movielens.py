"""MovieLens-1M (GroupLens): download with checksum, load into the common format.

Licence: GroupLens allows research use but not redistribution, so the data is downloaded to
`data/raw/` (gitignored) and never committed. https://grouplens.org/datasets/movielens/1m/

Mapping to the common format:
* every rating is an interaction (implicit feedback), at its timestamp (in days from the first one);
* signal = (rating - 1) / 4, the analogue of dwell time: a weak, noisy engagement strength;
* item text = title (with year) + genres, for text embeddings; categories = genres, equal split.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .data import Dataset, compact_ids

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
MD5_URL = URL + ".md5"


def download(raw_dir: str | Path) -> Path:
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / "ml-1m.zip"
    if not zpath.exists():
        urllib.request.urlretrieve(URL, zpath)  # noqa: S310 (fixed https URL)
    md5_text = urllib.request.urlopen(MD5_URL, timeout=30).read().decode()  # noqa: S310  "MD5 (ml-1m.zip) = <hex>"
    hexes = re.findall(r"\b[0-9a-f]{32}\b", md5_text)
    if not hexes:
        raise RuntimeError(f"could not read a checksum from {MD5_URL}")
    expected = hexes[0]
    got = hashlib.md5(zpath.read_bytes()).hexdigest()  # noqa: S324 (checksum published by GroupLens)
    if got != expected:
        zpath.unlink()
        raise RuntimeError(f"MD5 mismatch for {zpath}: got {got}, expected {expected}; file removed")
    out = raw / "ml-1m"
    if not out.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw)
    return out


def load(raw_dir: str | Path) -> Dataset:
    d = Path(raw_dir) / "ml-1m"
    if not d.exists():
        raise FileNotFoundError(f"{d} not found: run `make data` (downloads MovieLens-1M, checks MD5)")
    r = pd.read_csv(d / "ratings.dat", sep="::", engine="python", names=["user_raw", "movie", "rating", "t"],
                    encoding="latin-1")
    m = pd.read_csv(d / "movies.dat", sep="::", engine="python", names=["movie", "title", "genres"],
                    encoding="latin-1")
    m["text"] = m.title + " " + m.genres.str.replace("|", " ", regex=False)
    m["cats"] = m.genres.str.split("|").apply(lambda gs: {g: 1.0 / len(gs) for g in gs})
    t0 = r.t.min()
    r["ts"] = (r.t - t0) / 86400.0
    r["signal"] = (r.rating - 1) / 4.0
    first = r.groupby("movie").ts.min()
    m["released"] = m.movie.map(first).fillna(float("inf"))  # first rating = when it entered the catalogue
    m = m[m.movie.isin(first.index)]
    ev, items = compact_ids(r, m, "movie")
    return Dataset("movielens1m", ev[["user", "item", "ts", "signal"]], items[["text", "cats", "released", "title"]],
                   int(ev.user.max()) + 1, len(items))
