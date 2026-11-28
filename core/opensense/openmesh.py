"""OpenMesh NYC wireless-link dataset (and its companion PWS gauge dataset).

Two versions of the links are readable; **v2 is the default**:

* **v2** - OpenMesh 2.x; the release is ``$OPENMESH_V2_RELEASE`` (default **2.1.0**,
  Zenodo 10.5281/zenodo.24364841, CC BY 4.0): 376 links x up to 4 sublinks, 773
  configured, 2023-10-29 .. 2026-11-01 UTC (67 links in the 60 GHz band, 58-69 GHz;
  6 at 24 GHz; 303 at 5 GHz; 22 dual-frequency). 2.0.0 (Zenodo 23283445, to
  2026-05-31) stays readable with ``OPENMESH_V2_RELEASE=2.0.0``. Both are downloaded
  from Zenodo (md5-checked) on first use. ``rsl`` is 1 min up to 2025-04-21; after
  that the network kept only the window mean ``rsl_avg`` (hourly / 6-min polls),
  which :func:`load_links` uses where ``rsl`` is missing.
* **v1** - the ESSD record (Zenodo 10.5281/zenodo.15287692, CC BY 4.0): 75 links x up to
  3 sublinks, **103 sublinks** with data, 1 min, 2023-10-29 .. 2024-07-01 UTC.

Pick one with ``OPENMESH_DATASET=v1|v2`` or :func:`use`. cml_ids are **not shared**
between versions (v1 ``"8"`` and v2 ``"8"`` are different paths), and most v1 60 GHz
paths are not in v2. Both files follow the OpenSense CML convention:
``rsl(cml_id, sublink_id, time)`` with per-sublink ``frequency`` (MHz), ``polarization``
and per-link ``length`` (m) and site coordinates. There is no transmitted-power (TSL)
variable; TSL is constant and taken as 0 dBm, so total loss = -RSL and only *changes*
in RSL matter.

The companion PWS dataset (Zenodo 10.5281/zenodo.17508286, CC BY-NC 4.0) has 37 Weather
Underground stations, one NetCDF group each, ~5-min ``rainfall_amount`` (mm),
2023-10-29 .. 2024-07-01. v2 has no PWS, so :func:`load_pws` reads this record for both.

The central in-memory object is a **link set**: an ``xarray.Dataset`` with ``rsl(link,
time)`` where ``link`` is a flat ``"<cml_id>/<sublink_id>"`` label, and link metadata
as coordinates (``cml_id, sublink_id, frequency [GHz], length [km], polarization,
site_0_lat/lon, site_1_lat/lon, mid_lat/lon``). Every estimator in
the ``nyc_rain_maps`` project consumes this object.
"""

from __future__ import annotations

import logging
import os
import shutil
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from core import data_paths as dp
from core.opensense import fetch

log = logging.getLogger(__name__)

# inputs, from ~/data/cml (or data/local): see core/data_paths.py
RAW = dp.data_path(dp.OPENMESH_ZIPS)            # v1: OpenMesh.zip, PWS_NYC_WU.zip
EXTRACTED = dp.data_path(dp.OPENMESH_RELEASE)   # their contents
V2_RAW = dp.data_path(dp.OPENMESH_V2_DOWNLOAD)  # v2: openmesh-<release>.zip

# OpenMesh 2.x releases on Zenodo: release -> (record id, fetch source, end of data)
V2_RELEASES = {
    "2.1.0": ("24364841", "openmesh_v2", "2026-11-01"),
    "2.0.0": ("23283445", "openmesh_v2.0", "2026-06-01"),
}
V2_DEFAULT_RELEASE = "2.1.0"

OPENMESH_FILE = "ds_openmesh.nc"
LINKS_META_FILE = "links_metadata.csv"
PWS_FILE = "pws_wu_os.nc"
PWS_META_FILE = "pws_metadata.csv"
V2_LINKS = Path("data") / "links" / "openmesh_links.nc"

VERSIONS = ("v2", "v1")
DEFAULT = "v2"


def v2_release() -> str:
    """The OpenMesh 2.x release v2 reads: ``$OPENMESH_V2_RELEASE``, else 2.1.0."""
    rel = os.environ.get("OPENMESH_V2_RELEASE", V2_DEFAULT_RELEASE).strip().lstrip("v")
    if rel not in V2_RELEASES:
        raise ValueError(f"OPENMESH_V2_RELEASE must be one of {sorted(V2_RELEASES)}, got {rel!r}")
    return rel


V2_RELEASE = v2_release()
V2_ZIP = f"openmesh-{V2_RELEASE}.zip"
V2_RECORD = V2_RAW / f"openmesh-{V2_RELEASE}"   # the unpacked record
DOI = {"v1": "10.5281/zenodo.15287692", "v2": f"10.5281/zenodo.{V2_RELEASES[V2_RELEASE][0]}"}
PERIOD = {"v1": ("2023-10-29", "2024-07-01"), "v2": ("2023-10-29", V2_RELEASES[V2_RELEASE][2])}

_active: str | None = None


# ------------------------------------------------------------------ which version


def use(version: str) -> str:
    """Make ``version`` ('v1' or 'v2') the one every loader reads in this process."""
    global _active
    _active = _check(version)
    return _active


def active() -> str:
    """The version loaders read: :func:`use`, else ``$OPENMESH_DATASET``, else v2."""
    return _active or _check(os.environ.get("OPENMESH_DATASET", DEFAULT))


def _check(version: str) -> str:
    v = str(version).lower().strip()
    if v not in VERSIONS:
        raise ValueError(f"OpenMesh version must be one of {VERSIONS}, got {version!r}")
    return v


# ------------------------------------------------------------------ locate / fetch


def openmesh_path(download: bool = True, version: str | None = None) -> Path:
    """Path to the links file of ``version`` (default: :func:`active`).

    v2: ``$OPENMESH_V2`` (the unpacked ``openmesh-<release>/`` folder, the zip, or the
    ``.nc`` itself) -> ``~/data/cml/openmesh/release/openmesh-<release>/`` -> the zip
    next to it, unpacked -> download the zip from Zenodo (md5-checked), if ``download``.
    ``<release>`` is :func:`v2_release` (default 2.1.0).

    v1: ``$OPENMESH_NC`` -> ``~/data/cml/openmesh/release_v1/`` -> download
    ``OpenMesh.zip`` from Zenodo (checksum verified) and extract it, if ``download``.
    """
    if (version or active()) == "v2":
        return _locate_v2(download)
    return _locate("OPENMESH_NC", OPENMESH_FILE, "openmesh", "OpenMesh.zip",
                   (OPENMESH_FILE, LINKS_META_FILE, PWS_META_FILE), download)


def pws_path(download: bool = True) -> Path:
    """Path to ``pws_wu_os.nc`` (``$OPENMESH_PWS_NC`` -> ``~/data/cml/openmesh/release_v1/`` -> Zenodo)."""
    return _locate("OPENMESH_PWS_NC", PWS_FILE, "openmesh_pws", "PWS_NYC_WU.zip",
                   (PWS_FILE, PWS_META_FILE), download)


def _locate(env: str, name: str, source: str, archive: str, members, download: bool) -> Path:
    local = os.environ.get(env)
    if local and Path(local).expanduser().exists():
        return Path(local).expanduser()
    path = EXTRACTED / name
    if path.exists():
        return path
    if not download:
        raise FileNotFoundError(f"{path} not found; run python -m core.opensense.fetch "
                                f"--dataset {source}, or set {env}")
    zip_path = RAW / archive
    if not zip_path.exists():
        fetch.fetch(source)
    _extract(zip_path, {m: m for m in members}, EXTRACTED)
    return path


def _v2_links_in(root: Path) -> Path | None:
    """The v2 links file under a folder, a zip, or the file itself; None if absent."""
    if root.is_file() and root.suffix == ".nc":
        return root
    if root.is_file() and root.suffix == ".zip":
        return _unpack_v2(root, root.parent)
    for cand in [root / V2_LINKS, root / f"openmesh-{V2_RELEASE}" / V2_LINKS]:
        if cand.exists():
            return cand
    return None


def _unpack_v2(zip_path: Path, dest: Path) -> Path:
    """Unpack the v2 zip into ``dest`` (it holds one ``openmesh-<version>/`` folder)."""
    with zipfile.ZipFile(zip_path) as z:
        top = sorted({n.split("/")[0] for n in z.namelist()})
        record = dest / top[0] if len(top) == 1 else dest
        if not (record / V2_LINKS).exists():
            log.info("unpacking %s into %s", zip_path, dest)
            z.extractall(dest)
    if not (record / V2_LINKS).exists():
        raise FileNotFoundError(f"unpacked {zip_path.name} but found no {V2_LINKS} under {record}")
    return record / V2_LINKS


def _locate_v2(download: bool) -> Path:
    local = os.environ.get("OPENMESH_V2")
    if local:
        found = _v2_links_in(Path(local).expanduser())
        if found is None:
            raise FileNotFoundError(f"$OPENMESH_V2={local} holds no OpenMesh v2 record ({V2_LINKS})")
        return found
    found = _v2_links_in(V2_RECORD)
    if found is not None:
        return found
    zip_path = V2_RAW / V2_ZIP
    hint = (f"download {V2_ZIP} from https://doi.org/{DOI['v2']} and set "
            f"OPENMESH_V2=<zip or unpacked folder>, put it in {V2_RAW}, "
            "or read v1 with OPENMESH_DATASET=v1")
    if not zip_path.exists():
        if not download:
            raise FileNotFoundError(f"{V2_RECORD / V2_LINKS} not found; {hint}")
        try:
            fetch.fetch(V2_RELEASES[V2_RELEASE][1])
        except (SystemExit, OSError, RuntimeError) as e:   # e.g. the record's files are not public yet
            raise FileNotFoundError(f"could not download OpenMesh v2 ({e}); {hint}") from None
    return _unpack_v2(zip_path, V2_RAW)


def _extract(zip_path: Path, wanted: Mapping[str, str], dest: Path) -> None:
    """Extract members whose basename is a key of ``wanted`` to ``dest/<value>``."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            name = Path(member).name
            if name in wanted:
                with z.open(member) as src, open(dest / wanted[name], "wb") as out:
                    shutil.copyfileobj(src, out)


# ------------------------------------------------------------------------ links


_OPEN: dict[Path, xr.Dataset] = {}


def open_openmesh(path: str | Path | None = None) -> xr.Dataset:
    """Open the links file of the active version lazily (nothing is read until selected).

    v1's ``polarisation`` is renamed ``polarization`` and ids are str, so both versions
    have one shape. The handle is opened once per process and reused: opening the same
    HDF5 file through several live netCDF4 handles can crash the HDF5 library.
    """
    p = Path(path or openmesh_path()).resolve()
    if p not in _OPEN:
        ds = xr.open_dataset(p)
        if "polarisation" in ds.variables and "polarization" not in ds.variables:
            ds = ds.rename({"polarisation": "polarization"})
        _OPEN[p] = ds.assign_coords(cml_id=ds.cml_id.astype(str), sublink_id=ds.sublink_id.astype(str))
    return _OPEN[p]


def signal_level(ds: xr.Dataset) -> xr.DataArray:
    """RSL (dBm) of a selection: ``rsl``, filled with v2's ``rsl_avg`` where ``rsl`` is
    missing (v2 stores only the window mean after 2025-04-21). Select first: this reads
    the values it is given."""
    level = ds["rsl"]
    return level.fillna(ds["rsl_avg"]) if "rsl_avg" in ds.data_vars else level


def link_label(cml_id, sublink_id) -> str:
    return f"{int(cml_id)}/{sublink_id}"


def _availability(ds: xr.Dataset) -> xr.DataArray:
    """Fraction of stamps with a signal, per (cml_id, sublink_id), over the full record.
    v2's file is 2.5 years x 1436 sublinks: computed once and cached under OUTPUTS."""
    if "rsl_avg" not in ds.data_vars:
        return ds["rsl"].notnull().mean("time").load()
    cache = dp.OUTPUTS / "openmesh" / f"availability_{ds.attrs.get('version', 'v2')}.nc"
    if cache.exists():
        return xr.open_dataarray(cache).load()
    parts = []
    for i in range(0, ds.sizes["cml_id"], 20):     # 20 links at a time: ~0.6 GB per read
        c = ds.isel(cml_id=slice(i, i + 20))
        parts.append((c["rsl"].notnull() | c["rsl_avg"].notnull()).mean("time").load())
    avail = xr.concat(parts, "cml_id").rename("availability")
    cache.parent.mkdir(parents=True, exist_ok=True)
    avail.to_netcdf(cache)
    return avail


def sublinks_table(ds: xr.Dataset | None = None, only_with_data: bool = True) -> pd.DataFrame:
    """One row per sublink with metadata and data availability.

    Columns: ``cml_id, sublink_id, frequency (GHz), length (km), polarization ("v"/"h"),
    site_0_lat, site_0_lon, site_1_lat, site_1_lon, mid_lat, mid_lon, availability``
    (fraction of stamps with a signal over the full record). Indexed by link label.
    Only configured sublinks (finite frequency) are listed; with ``only_with_data``
    (default) those that never carry data are dropped too (v1: 103 sublinks remain).
    """
    ds = ds if ds is not None else open_openmesh()
    avail = _availability(ds).values
    freq = ds["frequency"].values
    length = ds["length"].values
    pol = np.char.lower(ds["polarization"].values.astype(str))
    pol = np.where(np.char.startswith(pol, "v"), "v", np.where(np.char.startswith(pol, "h"), "h", pol))
    cml_ids, sub_ids = ds.cml_id.values, ds.sublink_id.values
    ci, si = np.where(np.isfinite(freq))
    df = pd.DataFrame({
        "cml_id": cml_ids[ci].astype(int), "sublink_id": sub_ids[si].astype(str),
        "frequency": freq[ci, si] / 1000.0, "length": length[ci] / 1000.0,
        "polarization": pol[ci, si],
        "site_0_lat": ds.site_0_lat.values[ci], "site_0_lon": ds.site_0_lon.values[ci],
        "site_1_lat": ds.site_1_lat.values[ci], "site_1_lon": ds.site_1_lon.values[ci],
        "availability": avail[ci, si].astype(float),
    })
    if only_with_data:
        df = df[df.availability > 0].reset_index(drop=True)
    df["mid_lat"] = (df.site_0_lat + df.site_1_lat) / 2
    df["mid_lon"] = (df.site_0_lon + df.site_1_lon) / 2
    df.index = [link_label(r.cml_id, r.sublink_id) for r in df.itertuples()]
    df.index.name = "link"
    return df


def load_links(start, end, links: Iterable[str] | Mapping[int, str] | None = None,
               ds: xr.Dataset | None = None) -> xr.Dataset:
    """Load a link set: ``rsl(link, time)`` in dBm for ``[start, end]`` (inclusive).

    ``links`` may be ``None`` (all sublinks with data), an iterable of labels
    (``"8/sublink_1"``), or a ``{cml_id: sublink_id}`` mapping as used by
    implementation_2's ``sublink_choice``. Order is preserved. Gaps stay NaN; filling
    is a method decision, made explicitly by the retrieval. For v2 the level after
    2025-04-21 is ``rsl_avg`` (see :func:`signal_level`), on that period's coarser stamps.
    """
    ds = ds if ds is not None else open_openmesh()
    table = sublinks_table(ds, only_with_data=False)
    if links is None:
        labels = list(sublinks_table(ds).index)
    elif isinstance(links, Mapping):
        labels = [link_label(k, v) for k, v in links.items()]
    else:
        labels = list(links)
    unknown = [lab for lab in labels if lab not in table.index]
    if unknown:
        raise KeyError(f"unknown links in OpenMesh {ds.attrs.get('version', active())}: {unknown}")
    meta = table.loc[labels]

    sub = ds.sel(time=slice(pd.Timestamp(start), pd.Timestamp(end)))
    arrays = [signal_level(sub.sel(cml_id=str(r.cml_id), sublink_id=r.sublink_id)).values
              for r in meta.itertuples()]
    rsl = np.stack(arrays).astype("float32")
    coords = {"link": labels, "time": sub.time.values}
    for col in ["cml_id", "sublink_id", "frequency", "length", "polarization", "site_0_lat",
                "site_0_lon", "site_1_lat", "site_1_lon", "mid_lat", "mid_lon"]:
        # to_numpy: under pandas 3 a string column's .values is an extension array,
        # which xarray < 2024.9 cannot copy
        coords[col] = ("link", meta[col].to_numpy())
    out = xr.Dataset({"rsl": (("link", "time"), rsl)}, coords=coords)
    out["rsl"].attrs = {"units": "dBm", "long_name": "received signal level"}
    out["frequency"].attrs["units"] = "GHz"
    out["length"].attrs["units"] = "km"
    version = "v2" if "rsl_avg" in ds.data_vars else "v1"
    release = ds.attrs.get("version", V2_RELEASE) if version == "v2" else "1.0.0"
    doi = f"10.5281/zenodo.{V2_RELEASES[release][0]}" if release in V2_RELEASES else DOI[version]
    out.attrs = {"source": f"OpenMesh {release} (Zenodo {doi})", "openmesh_version": version,
                 "openmesh_release": release,
                 "start": str(pd.Timestamp(start)), "end": str(pd.Timestamp(end))}
    return out


def links_frame(links: xr.Dataset) -> pd.DataFrame:
    """Metadata of a link set as a DataFrame indexed by link label."""
    cols = [c for c in links.coords if links[c].dims == ("link",) and c != "link"]
    return pd.DataFrame({c: links[c].values for c in cols}, index=pd.Index(links.link.values, name="link"))


# ------------------------------------------------------------------------- PWS


def load_pws(start=None, end=None, path: str | Path | None = None,
             max_mm_per_5min: float = 15.0) -> xr.Dataset:
    """PWS gauges as ``rain(station, time)`` in mm per 5-min interval.

    Each station's irregular record is summed into regular 5-min bins
    (interval-ENDING labels). Basic QC: negative amounts and single-interval
    amounts above ``max_mm_per_5min`` (180 mm/h, beyond NYC records) are NaN.
    Station coordinates are the ``lat``/``lon`` coordinates.
    """
    import netCDF4

    path = path or pws_path()
    start = pd.Timestamp(start) if start is not None else None
    end = pd.Timestamp(end) if end is not None else None
    with netCDF4.Dataset(path) as root:
        stations = list(root.groups)
    series, lat, lon = {}, [], []
    for st in stations:
        g = xr.open_dataset(path, group=st)
        s = g["rainfall_amount"].isel(id=0).to_series()
        lat.append(float(g["lat"].values[0]))
        lon.append(float(g["lon"].values[0]))
        g.close()
        if start is not None or end is not None:
            s = s.loc[start - pd.Timedelta("5min") if start is not None else None:end]
        s = s.where((s >= 0) & (s <= max_mm_per_5min))
        series[st] = s.resample("5min", label="right", closed="right").sum(min_count=1)
    df = pd.DataFrame(series)
    if start is not None or end is not None:
        df = df.loc[start:end]
    out = xr.Dataset({"rain": (("time", "station"), df.values.astype("float32"))},
                     coords={"time": df.index.values, "station": stations,
                             "lat": ("station", lat), "lon": ("station", lon)})
    out = out.transpose("station", "time")
    out["rain"].attrs = {"units": "mm", "interval": "5min", "time_label": "interval end (UTC)"}
    out.attrs = {"source": "Weather Underground PWS via OpenMesh PWS (Zenodo 10.5281/zenodo.17508286)"}
    return out
