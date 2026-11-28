"""
Fetch raw open datasets from Zenodo, from 4TU.ResearchData (the Dutch CML
archive) and, for data not yet on Zenodo, from the direct links its authors
publish.

Downloads are resumable (HTTP Range), verified against the checksum Zenodo
publishes, and idempotent - an already-complete, verified file is skipped. Raw
archives land in the shared data store, ``~/data/cml/<dataset>/...`` (each
source's ``raw_dir``; see ``core/data_paths.py`` and ``docs/data.md``), never in git.

    python -m core.opensense.fetch --dataset openmrg
    python -m core.opensense.fetch --dataset openrainer --files CML.tar AWS.tar RADrain.tar
    python -m core.opensense.fetch --dataset openmrg2_pws    # direct links, checksummed here
    python -m core.opensense.fetch --dataset netherlands     # 4TU, 9.5 GB
    python -m core.opensense.fetch --list
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import requests

from core import data_paths as dp

REPO_ROOT = Path(__file__).resolve().parents[2]
#: FieldSense's own outputs (processed/, _cml_rnn/, ...). Inputs are NOT read
#: from here - they come from ``core.data_paths`` (~/data/cml).
DATA_ROOT = dp.OUTPUTS

CHUNK = 1 << 20  # 1 MiB


@dataclass(frozen=True)
class Source:
    """A Zenodo record backing one of our dataset folders."""

    name: str
    record_id: str          # the concept/latest record id
    folder: str             # outputs folder under data/outputs/
    raw_dir: str            # where downloads land, relative to ~/data/cml
    license: str
    doi: str
    default_files: tuple    # files to fetch when --files is not given
    # (key, url, md5, bytes) for data not (yet) on Zenodo; checksums are ours,
    # taken at first download, so a changed upstream file fails loudly
    direct: tuple = ()
    # 4TU.ResearchData article uuid. When set, ``record_id`` is unused and the
    # file listing (name, size, md5) comes from the 4TU API instead of Zenodo.
    fourtu: str = ""


SOURCES = {
    "openmrg": Source(
        name="OpenMRG",
        record_id="7107689",
        folder="OpenMRG_Sweden",
        raw_dir=dp.OPENMRG_DOWNLOAD,
        license="CC-BY-SA-4.0",
        doi="10.5281/zenodo.7107689",
        default_files=("OpenMRG.zip",),
    ),
    "openrainer": Source(
        name="OpenRainER",
        record_id="22829808",
        folder="OpenRainER_Italy",
        raw_dir=dp.OPENRAINER_DOWNLOAD,
        license="CC-BY-4.0",
        doi="10.5281/zenodo.22829808",
        # The three radar archives are ~1.6 GB each; RADrain (15-min accumulated
        # rain maps) is the one the merge stage needs. The other two are
        # reflectivity and an adjusted product, fetched only on request.
        default_files=("README.txt", "AWS.tar", "CML.tar", "RADrain.tar"),
    ),
    "openmesh": Source(
        name="OpenMesh",
        record_id="15287692",
        folder="OpenMesh_NYC",
        raw_dir=dp.OPENMESH_ZIPS,
        license="CC-BY-4.0",
        doi="10.5281/zenodo.15287692",
        default_files=("OpenMesh.zip",),     # NYC Mesh CML, 13.7 MB
    ),
    # OpenMesh 2.1.0 (default v2): 376 links / 773 sublinks, 2023-10-29 .. 2026-11-01,
    # with ASOS, METAR, GHCN-Daily and 10 MRMS days; no PWS (those stay in openmesh_pws)
    "openmesh_v2": Source(
        name="OpenMesh 2.1.0",
        record_id="24364841",
        folder="OpenMesh_NYC",
        raw_dir=dp.OPENMESH_V2_DOWNLOAD,
        license="CC-BY-4.0",
        doi="10.5281/zenodo.24364841",
        default_files=("openmesh-2.1.0.zip",),   # 605 MB
    ),
    # OpenMesh 2.0.0: 372 links, 2023-10-29 .. 2026-05-31 (OPENMESH_V2_RELEASE=2.0.0)
    "openmesh_v2.0": Source(
        name="OpenMesh 2.0.0",
        record_id="23283445",
        folder="OpenMesh_NYC",
        raw_dir=dp.OPENMESH_V2_DOWNLOAD,
        license="CC-BY-4.0",
        doi="10.5281/zenodo.23283445",
        default_files=("openmesh-2.0.0.zip",),   # 606 MB
    ),
    "openmesh_pws": Source(
        name="OpenMesh PWS",
        record_id="17508286",
        folder="OpenMesh_NYC",
        raw_dir=dp.OPENMESH_ZIPS,
        license="CC-BY-NC-4.0",              # non-commercial, unlike the CML
        doi="10.5281/zenodo.17508286",
        default_files=("PWS_NYC_WU.zip",),
    ),
    # OpenMRG2 (github.com/OpenSenseAction/OpenMRG2): Gothenburg PWS for the
    # OpenMRG period, which its authors distribute from Google Drive until the
    # Zenodo record exists. CC-BY-4.0 is declared in the PWS file itself.
    "openmrg2_pws": Source(
        name="OpenMRG2 PWS preview (Netatmo, SMHI)",
        record_id="",
        folder="OpenMRG2_preview",
        raw_dir=dp.OPENMRG2,
        license="CC-BY-4.0",
        doi="unpublished - see github.com/OpenSenseAction/OpenMRG2",
        default_files=("OpenMRGplus_rain.nc", "city_gauges.nc", "smhi_gauges.nc"),
        direct=(
            ("OpenMRGplus_rain.nc", "1hjJq5sdHBDjNvw5oeLMXVjkdH-P36cpC",
             "c1985231ed52defc0d67668d7584471e", 336773),
            ("city_gauges.nc", "1190fQu3ie_93e7iJpZEC-p92h9y8XtOW",
             "91a42c4679f2a33fb108b4b9a1067907", 11669605),
            ("smhi_gauges.nc", "1j7MdStiY1xdWeJrrsEXgHCqMoT9Qy67z",
             "8a98f068c03c111e8883de49eb91b785", 152389),
        ),
    ),
    # Overeem et al. (2024): Dutch CML (T-Mobile NL), 15-min Pmin/Pmax,
    # 2011-2015, in RAINLINK's text format. Only IDRawCMLdata.zip (9.5 GB) is
    # used; RawCMLdata.zip (12.6 GB) holds the same data as daily CSVs.
    "netherlands": Source(
        name="Netherlands CML (Overeem et al. 2024, 4TU)",
        record_id="",
        folder="_netherlands",
        raw_dir=dp.NETHERLANDS_DOWNLOAD,
        license="CC-BY-4.0",
        doi="10.4121/be252844-b672-471e-8d69-27269a862ec1.v1",
        default_files=("IDRawCMLdata.zip",),
        fourtu="be252844-b672-471e-8d69-27269a862ec1",
    ),
}

FOURTU = "https://data.4tu.nl/v2/articles/{}/files"
DRIVE ="https://drive.usercontent.google.com/download?id={}&confirm=yes"


def list_record(source: Source) -> list[dict]:
    """Return Zenodo's (or 4TU's) file listing for a record, or the direct files."""
    if source.fourtu:
        r = requests.get(FOURTU.format(source.fourtu), timeout=60)
        r.raise_for_status()
        return [{"key": f["name"], "size": f["size"],
                 "checksum": (f"md5:{f['computed_md5']}"
                              if f.get("computed_md5") else ""),
                 "url": f["download_url"]}
                for f in r.json()]
    if source.direct:
        return [{"key": k, "size": n, "checksum": f"md5:{md5}", "url": DRIVE.format(i)}
                for k, i, md5, n in source.direct]
    r = requests.get(
        f"https://zenodo.org/api/records/{source.record_id}", timeout=60
    )
    r.raise_for_status()
    payload = r.json()
    return [
        {
            "key": f["key"],
            "size": f["size"],
            "checksum": f.get("checksum", ""),
            "url": f["links"]["self"],
        }
        for f in payload.get("files", [])
    ]


def download_url(url: str, dest: Path, force: bool = False,
                 expected_size: int | None = None, verbose: bool = True) -> Path:
    """Download one URL to ``dest``, resumably, skipping verified files.

    The generic counterpart to :func:`download`, which needs Zenodo's file
    listing for its size and checksum. Here the expected size comes from a
    HEAD request when the caller does not supply one, so a truncated file is
    still detected - a bare ``urlretrieve`` cannot tell a half-written file
    from a complete one.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if expected_size is None:
        try:
            head = requests.head(url, timeout=60, allow_redirects=True)
            head.raise_for_status()
            expected_size = int(head.headers.get("content-length", 0)) or None
        except requests.RequestException:
            expected_size = None

    if not force and dest.exists():
        if expected_size is None or dest.stat().st_size == expected_size:
            if verbose:
                print(f"  [skip]  {dest.name}  "
                      f"({dest.stat().st_size/1e6:.2f} MB, already present)")
            return dest
        print(f"  [stale] {dest.name} is {dest.stat().st_size/1e6:.2f} MB, "
              f"expected {expected_size/1e6:.2f} MB - refetching")

    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() and not force else 0
    if force and part.exists():
        part.unlink()
        have = 0

    headers = {"Range": f"bytes={have}-"} if have else {}
    size_note = f"{expected_size/1e6:.2f} MB" if expected_size else "unknown size"
    print(f"  [get]   {dest.name}  ({size_note})")

    with requests.get(url, stream=True, timeout=120, headers=headers) as r:
        r.raise_for_status()
        with part.open("ab" if have else "wb") as fh:
            for block in r.iter_content(CHUNK):
                fh.write(block)

    if expected_size is not None and part.stat().st_size != expected_size:
        raise RuntimeError(
            f"{dest.name}: got {part.stat().st_size} bytes, "
            f"expected {expected_size}")
    part.replace(dest)
    return dest


def _md5(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - Zenodo publishes md5, not our choice
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, checksum: str, size: int) -> bool:
    """True when ``path`` matches the published size and checksum."""
    if not path.exists() or path.stat().st_size != size:
        return False
    if not checksum:
        return True
    algo, _, digest = checksum.partition(":")
    if algo != "md5":
        return True  # nothing else is published today; size check stands
    return _md5(path) == digest


def download(entry: dict, dest_dir: Path, force: bool = False) -> Path:
    """Download one file with resume support. Returns the local path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / entry["key"]
    size = entry["size"]

    if not force and verify(dest, entry["checksum"], size):
        print(f"  [skip]  {entry['key']}  ({size/1e6:.1f} MB, already verified)")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() and not force else 0
    if force and part.exists():
        part.unlink()
        have = 0

    headers = {"Range": f"bytes={have}-"} if have else {}
    mode = "ab" if have else "wb"
    if have:
        print(f"  [resume] {entry['key']} from {have/1e6:.1f} MB")
    else:
        print(f"  [get]   {entry['key']}  ({size/1e6:.1f} MB)")

    with requests.get(entry["url"], stream=True, timeout=120,
                      headers=headers) as r:
        r.raise_for_status()
        done = have
        last_pct = -5
        with part.open(mode) as fh:
            for block in r.iter_content(CHUNK):
                fh.write(block)
                done += len(block)
                pct = int(done * 100 / size) if size else 0
                if pct >= last_pct + 5:
                    print(f"          {pct:3d}%  {done/1e6:8.1f} / "
                          f"{size/1e6:.1f} MB", flush=True)
                    last_pct = pct

    part.replace(dest)
    if not verify(dest, entry["checksum"], size):
        raise RuntimeError(f"checksum mismatch for {entry['key']}")
    print(f"  [ok]    {entry['key']} verified")
    return dest


def fetch(dataset: str, files: list[str] | None = None,
          force: bool = False) -> list[Path]:
    source = SOURCES[dataset]
    entries = list_record(source)
    available = {e["key"]: e for e in entries}

    wanted = files or list(source.default_files)
    missing = [w for w in wanted if w not in available]
    if missing:
        raise SystemExit(
            f"not in record {source.record_id}: {missing}\n"
            f"available: {sorted(available)}"
        )

    dest_dir = dp.data_path(source.raw_dir)
    print(f"{source.name}  (DOI {source.doi}, {source.license})")
    print(f"  -> {dest_dir}")
    return [download(available[w], dest_dir, force) for w in wanted]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(SOURCES), help="which dataset")
    ap.add_argument("--files", nargs="*", help="specific files (default: the "
                                               "dataset's default set)")
    ap.add_argument("--force", action="store_true", help="re-download even if "
                                                         "already verified")
    ap.add_argument("--list", action="store_true", help="list record contents "
                                                        "and exit")
    args = ap.parse_args()

    if args.list:
        for key, source in SOURCES.items():
            print(f"\n{source.name}  ({key})  DOI {source.doi}  {source.license}")
            for e in list_record(source):
                mark = "*" if e["key"] in source.default_files else " "
                print(f"  {mark} {e['size']/1e6:9.2f} MB  {e['key']}")
        print("\n* = fetched by default")
        return

    if not args.dataset:
        ap.error("--dataset is required unless --list is given")
    fetch(args.dataset, args.files, args.force)


if __name__ == "__main__":
    sys.exit(main())
