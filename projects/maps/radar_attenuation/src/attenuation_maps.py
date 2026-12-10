"""
Specific-attenuation maps (dB/km) at a link frequency, from radar reflectivity.

Each pixel goes straight from dBZ to k = c * Z**d (``core.itu_p838.attenuation_from_dbz``),
with c, d composed from the radar's Z-R relation and ITU-R P.838-3. No links, no gauges.

    python projects/maps/radar_attenuation/src/attenuation_maps.py
    python projects/maps/radar_attenuation/src/attenuation_maps.py --fetch 202109 202208

``--fetch YYYYMM ...`` downloads one month of OpenRainER reflectivity (about 75 MB, 3.9 GB
unpacked) out of the 1.6 GB ``RADref.tar`` on Zenodo, by HTTP range requests.
"""
from __future__ import annotations

import argparse
import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")
import matplotlib.colors as mc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
from core import data_paths as dp  # noqa: E402
from core.itu_p838 import attenuation_from_dbz  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
RADREF_URL = "https://zenodo.org/api/records/22829808/files/RADref.tar/content"

# Z-R pairs. OpenMRG's comes from radar.nc's zr_a/zr_b attributes. ARPAE publishes none;
# 200/1.6 is assumed (a fit of RADref against RADrain on 17-18 Aug 2022 gave ~190/1.67).
OPENMRG_ZR = (200.0, 1.5)
OPENRAINER_ZR = (200.0, 1.6)
# No-echo values: OpenMRG -30 dBZ; OpenRainER stores -19.686 (attribute says -19.69).
OPENMRG_NO_ECHO = -30.0
OPENRAINER_NO_ECHO = -19.6


def radref_path(month: str) -> Path:
    return dp.data_path(dp.OPENRAINER_MONTHLY["RADref"]) / f"RADref_{month}.nc"


def fetch_radref_month(month: str) -> Path:
    """Download one RADref_YYYYMM.nc from the tar on Zenodo without the rest."""
    out = radref_path(month)
    if out.exists():
        return out
    want = f"RADref_{month}.nc.gz"
    off = 0
    while True:                                  # walk the tar headers, 512 bytes each
        req = urllib.request.Request(RADREF_URL, headers={"Range": f"bytes={off}-{off + 511}"})
        head = urllib.request.urlopen(req).read()
        name = head[:100].rstrip(b"\0").decode()
        if not name:
            raise FileNotFoundError(f"{want} not in RADref.tar")
        size = int(head[124:136].rstrip(b"\0 ").decode() or "0", 8)
        if name == want:
            break
        off += 512 + (size + 511) // 512 * 512
    out.parent.mkdir(parents=True, exist_ok=True)
    gz = out.with_suffix(".nc.gz")
    req = urllib.request.Request(RADREF_URL, headers={"Range": f"bytes={off + 512}-{off + 512 + size - 1}"})
    with urllib.request.urlopen(req) as r, open(gz, "wb") as f:
        shutil.copyfileobj(r, f)
    with gzip.open(gz, "rb") as fi, open(out, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    gz.unlink()
    return out


# Each event is a window; the map is drawn at its step with the most pixels above 35 dBZ.
SWEDEN = {   # the three events of projects/maps/archive_pipeline (ingest_openmrg.EVENTS)
    "torslanda": ("Torslanda convective cell", "2015-07-28T14:00", "2015-07-28T20:00"),
    "aug25": ("25 Aug 2015 mixed event", "2015-08-25T04:00", "2015-08-25T11:00"),
    "jun17": ("17 Jun 2015 widespread rain", "2015-06-17T11:00", "2015-06-17T18:00"),
}
ITALY = {    # ingest_openrainer.EVENTS plus the third-wettest day of Aug 2022 in RADrain
    "sep26": ("26 Sep 2021, wettest 3 h of the record", "2021-09-26T09:00", "2021-09-26T18:00"),
    "aug18": ("18 Aug 2022 convective", "2022-08-18T06:00", "2022-08-18T15:00"),
    "aug27": ("27 Aug 2022", "2022-08-27T00:00", "2022-08-27T23:55"),
}


def _peak(z: xr.DataArray) -> xr.DataArray:
    return z.isel(time=int((z > 35).sum([d for d in z.dims if d != "time"]).argmax())).load()


def openmrg_frame(start: str, end: str):
    ds = xr.open_dataset(dp.data_path(dp.OPENMRG_RADAR))
    return _peak(ds.data.sel(time=slice(start, end))), ds.lon, ds.lat


def openrainer_frame(start: str, end: str):
    month = start[:7].replace("-", "")
    z = _peak(xr.open_dataset(radref_path(month)).reflectivity.sel(time=slice(start, end)))
    return z, z.lon, z.lat


def _stamp(z) -> str:
    return str(z.time.values)[:16].replace("T", " ") + " UTC"


def plot(cases, freqs=(25, 38), pol="vertical", out=RESULTS / "radar_attenuation_maps.png"):
    fig, ax = plt.subplots(len(cases), 1 + len(freqs), figsize=(17, 5.5 * len(cases)), squeeze=False)
    fig.subplots_adjust(wspace=0.35, hspace=0.35)
    knorm = mc.LogNorm(0.01, 20)
    for row, (title, z, lon, lat, (a, b), no_echo) in zip(ax, cases):
        m = row[0].pcolormesh(lon, lat, z.where(z > no_echo), cmap="turbo", vmin=0, vmax=60, shading="auto")
        fig.colorbar(m, ax=row[0], label="dBZ", shrink=0.8)
        row[0].set_title(f"{title}\nReflectivity", fontsize=10)
        for axi, f in zip(row[1:], freqs):
            k = attenuation_from_dbz(z, f, pol, a, b, no_echo)
            k = k.where(k > 0)
            m = axi.pcolormesh(lon, lat, k, cmap="magma_r", norm=knorm, shading="auto")
            fig.colorbar(m, ax=axi, label="dB/km", shrink=0.8)
            axi.set_title(f"k at {f} GHz {pol[0].upper()}, Z-R {a:g}/{b:g}\n"
                          f"max {float(k.max()):.1f} dB/km", fontsize=10)
        for axi in row:
            axi.set_aspect(1 / np.cos(np.deg2rad(float(lat.mean()))))
            axi.set_xlabel("lon")
            axi.set_ylabel("lat")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--fetch", metavar="YYYYMM", nargs="*", default=[],
                   help="download OpenRainER RADref months first")
    args = p.parse_args()
    for m in args.fetch:
        print(fetch_radref_month(m))

    cases = []
    for label, start, end in SWEDEN.values():
        z, lon, lat = openmrg_frame(start, end)
        cases.append((f"OpenMRG: {label}\n{_stamp(z)}", z, lon, lat, OPENMRG_ZR, OPENMRG_NO_ECHO))
    print(plot(cases, out=RESULTS / "sweden_openmrg.png"))

    cases = []
    for label, start, end in ITALY.values():
        month = start[:7].replace("-", "")
        if not radref_path(month).exists():
            print(f"skip {label}: run with --fetch {month}")
            continue
        z, lon, lat = openrainer_frame(start, end)
        cases.append((f"OpenRainER: {label}\n{_stamp(z)}", z, lon, lat, OPENRAINER_ZR, OPENRAINER_NO_ECHO))
    if cases:
        print(plot(cases, out=RESULTS / "italy_openrainer.png"))


if __name__ == "__main__":
    main()
