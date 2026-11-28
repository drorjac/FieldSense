# Data this project reads

FieldSense keeps **no data in git**. Everything local lives in one git-ignored folder,
[`data/`](../data/README.md): `data/local/` (an input override) and `data/outputs/` (what
the code produces).
Every input file is looked up in two places, in this order
([`core/data_paths.py`](../core/data_paths.py), the only file that writes a path down):

1. **`data/local/`** — a local override, git-ignored and empty by default. Put a
   file here under the same relative path (e.g. `data/local/openmrg/cml/openmrg_cml_full.nc`)
   to use it instead of the shared copy.
2. **`~/data/cml/`** — a shared data store: one copy of each dataset, which other
   projects on the same machine can read too. Set `CML_DATA_ROOT` to point somewhere else.

Downloads (Zenodo, 4TU, KNMI, MRMS, NEXRAD, IEM) are inputs too, so they are written into
`~/data/cml`. What FieldSense *produces* — `processed/`, `_cml_rnn/`,
`_multisensor_maps/`, `_radar_adjustment/`, `_os_nowcasting/`, `_netherlands/`, nowcast caches, the PyNNcml symlink view — stays under
`data/outputs/` (git-ignored).

On a new machine: clone, then either copy the files below into `~/data/cml/`
(same layout) or into `data/local/`, or let the fetchers download them
(`python -m core.opensense.fetch --dataset <name>`).

## Files, by dataset

Paths are relative to `~/data/cml/` (or `data/local/`).

### OpenMRG — Gothenburg, Sweden, Jun–Aug 2015
Commercial microwave links (CML), weather radar and rain gauges, published by SMHI.
Andersson et al. (2022), [doi:10.5281/zenodo.7107689](https://doi.org/10.5281/zenodo.7107689), CC BY-SA 4.0.

| file | what it is | read by |
|---|---|---|
| `openmrg/_download/OpenMRG.zip` | the Zenodo archive as published (318 MB) | `fetch --dataset openmrg` writes it; PyNNcml view |
| `openmrg/cml/openmrg_cml_full.nc` | archive `cml/cml.nc`: 364 links / 728 sublinks, 10-s TSL + RSL (dBm), 92 days | `networks.OpenMRG.links`, `ingest_openmrg.py`, PyNNcml |
| `openmrg/cml/openmrg_cml_metadata.csv` | archive `cml/cml_metadata.csv`: per-sublink sites, length (km), frequency (GHz), polarization | `networks.OpenMRG.links_table`, `ingest_openmrg.py`, PyNNcml |
| `openmrg/weather/openmrg_radar_full.nc` | archive `radar/radar.nc`: SMHI 5-min reflectivity composite (pseudo-dBZ, Z = 200 R^1.5) | `networks.OpenMRG` radar, `ingest_openmrg.py`, `spatial_interpolation` |
| `openmrg/weather/gauges/city/CityGauges-2015JJA.csv`, `CityGauges-metadata.csv` | 11 municipal gauges, 1-min rain (mm) + coordinates | `ingest_openmrg.py`, PyNNcml |
| `openmrg/weather/gauges/smhi/GbgA-71420-*.csv` | the SMHI Gothenburg-A gauge, 15-min | PyNNcml |
| `openmrg2/weather/OpenMRGplus_rain.nc` | OpenMRG2 preview: Netatmo PWS rain over Gothenburg, 5-min | `networks.OpenMRG.points`, `core.opensense.openmrg2` |
| `openmrg2/weather/city_gauges.nc`, `smhi_gauges.nc` | the same city (1-min) and SMHI (15-min) gauges as NetCDF | same |

OpenMRG2 is not on Zenodo yet; `fetch --dataset openmrg2_pws` downloads it from the
authors' Google Drive links, checksummed in `fetch.py`.

### OpenRainER — Emilia-Romagna, Italy, 2021–2022
CML (1-min TSL + RSL), automatic weather stations and radar. Covi & Roversi,
[doi:10.5281/zenodo.22829808](https://doi.org/10.5281/zenodo.22829808), CC BY 4.0.

| file | what it is | read by |
|---|---|---|
| `openrainer/_download/CML.tar`, `AWS.tar`, `RADrain.tar` | the Zenodo archives (monthly `.nc.gz` inside) | `fetch --dataset openrainer` writes them; a missing month is unpacked from here |
| `openrainer/cml/CML_<YYYYMM>…nc` | one month of CML: 151 links × 2 sublinks, 1-min RSL + TSL | `networks.OpenRainER`, `ingest_openrainer.py` |
| `openrainer/weather/aws/AWS_<YYYYMM>.nc` | one month of rain gauges (~300 stations), 15-min accumulation, stamped at interval **end** | same |
| `openrainer/weather/rad_rain/RADrain_<YYYYMM>.nc` | one month of radar 15-min accumulated rain (mm), stamped at interval **end** | same (radar reference) |

Months are unpacked on demand into the folders above, so after a run the shared
store may hold more months than before.

### OpenMesh — New York City, Oct 2023 – May 2026
NYC Mesh community-network links (RSL only, no TSL). Jacoby et al. (2026), ESSD,
[doi:10.5194/essd-18-5817-2026](https://doi.org/10.5194/essd-18-5817-2026).
Two versions of the links; **v2 is the default**, `OPENMESH_DATASET=v1` reads v1
(`core.opensense.openmesh.use("v1")` in a session). cml_ids are not shared between the
two, and most v1 60 GHz paths are not in v2, so a v1 link list (`nyc_rain_maps`'
`shared8`, `results/link_selection/`) is valid for v1 only.

- **v2**: OpenMesh 2.1.0 (default), [doi:10.5281/zenodo.24364841](https://doi.org/10.5281/zenodo.24364841) (CC BY 4.0).
  376 links / 773 sublinks (67 links in the 60 GHz band, 6 at 24 GHz, 303 at 5 GHz; 22
  dual-frequency), 2023-10-29 → 2026-11-01; 1-min `rsl` to 2025-04-21, then only the
  poll-window mean `rsl_avg` (hourly / 6 min), which the loader uses where `rsl` is missing.
  Has ASOS, METAR, GHCN-Daily and 10 MRMS days; **no PWS**.
  Get it: downloaded from Zenodo (md5-checked) on first use, or
  `python -m core.opensense.fetch --dataset openmesh_v2`; or set `OPENMESH_V2` to the zip,
  the unpacked `openmesh-2.1.0/` folder or its parent. The previous release, 2.0.0
  ([doi:10.5281/zenodo.23283445](https://doi.org/10.5281/zenodo.23283445), 372 links, to
  2026-05-31), stays readable with `OPENMESH_V2_RELEASE=2.0.0` (fetch source `openmesh_v2.0`).
- **v1**: the ESSD record, links [doi:10.5281/zenodo.15287692](https://doi.org/10.5281/zenodo.15287692) (CC BY 4.0).
  75 links / 103 sublinks, 1 min, 2023-10-29 → 2024-07-01.
- **WU PWS** (both versions), [doi:10.5281/zenodo.17508286](https://doi.org/10.5281/zenodo.17508286)
  (CC BY-NC 4.0): 37 stations, 2023-10-29 → 2024-07-01.

| file | what it is | read by |
|---|---|---|
| `openmesh/release/openmesh-2.1.0.zip` | the v2 Zenodo package (605 MB; 2.0.0 likewise) | `fetch --dataset openmesh_v2` writes it; unpacked on first use |
| `openmesh/release/openmesh-2.1.0/data/links/openmesh_links.nc`, `links_metadata.csv` | v2 links: `rsl`, `rsl_avg`, `rsl_max` (dBm) | `core.opensense.openmesh`, `networks.OpenMesh`, `nyc_rain_maps` |
| `openmesh/release_v1/zips/OpenMesh.zip`, `PWS_NYC_WU.zip` | the v1 and PWS Zenodo packages | `fetch --dataset openmesh[_pws]` writes them |
| `openmesh/release_v1/ds_openmesh.nc` | v1 links: 75 links × 3 sublinks, 1-min RSL (dBm), 2023-10-29 → 2024-07-01 | `core.opensense.openmesh` with `OPENMESH_DATASET=v1`, `networks.OpenMesh`, `nyc_rain_maps` |
| `openmesh/release_v1/links_metadata.csv` | per-sublink sites, frequency, length, polarization | same |
| `openmesh/release_v1/pws_wu_os.nc`, `pws_metadata.csv` | 37 WU PWS, ~5-min rain (mm), one group per station | same |
| `openmesh/weather/raw_fetch/iem_cache/asos1min_*.csv`, `metar_*.csv`, `asos_*.csv` | ASOS 1-min and METAR reports (NYC, LGA, JFK, EWR) pulled from IEM, per request window | `core.asos`, `core.radar.nexrad` (download on miss) |
| `openmesh/weather/radar/mrms_cache/<product>/<domain>/<YYYYMMDD>.nc` | NOAA MRMS QPE / precip-type crops over the domain, one file per day | `core.radar.mrms` (download on miss) |
| `openmesh/weather/radar/nexrad_okx/nexrad_OKX_N0B_<date>_<kind>.nc` | KOKX NEXRAD base reflectivity frames for 8 rain/snow events | `core.radar.nexrad` (download on miss) |

### Netherlands CML — the whole country, Jan 2011 – Mar 2015
T-Mobile NL commercial microwave links, 15-min minimum and maximum received power (no
TSL), Nokia (1 dB) and NEC (0.1 dB), ~3070 sub-links on ~1818 paths on average.
Overeem, Walraven, Leijnse and Uijlenhoet (2024),
[doi:10.4121/be252844-b672-471e-8d69-27269a862ec1.v1](https://doi.org/10.4121/be252844-b672-471e-8d69-27269a862ec1.v1)
(4TU.ResearchData), CC BY 4.0. KNMI hourly gauges from KNMI's open climatology service.

| file | what it is | read by |
|---|---|---|
| `netherlands/_download/IDRawCMLdata.zip` | the 4TU archive (9.5 GB): one RAINLINK-format text file, ~434 million rows, sorted by time | `fetch --dataset netherlands` writes it; `core.opensense.netherlands` streams it |
| `netherlands/monthly/cml_<YYYY-MM>.nc` | one month in the OpenSense format: `rsl_min`/`rsl_max(cml_id, sublink_id, time)` (dBm), time = end of the 15-min interval | `core.opensense.netherlands.open_months` (made from the zip on demand) |
| `netherlands/knmi_hourly/RH_<YYYY-MM>.txt` | KNMI hourly precipitation `RH` of all automatic stations, the service's text response with the station list | `core.opensense.netherlands.knmi_hourly` (download on miss) |

Only the months a study asks for are converted (`maps/netherlands`: May–Aug 2012).
The archive's other file, `RawCMLdata.zip` (12.6 GB, the operator's daily CSVs), is not
needed.

### OpenSense example subsets (small demos)
From [OpenSenseAction/opensense_example_data](https://github.com/OpenSenseAction/opensense_example_data).
A few days each — fine for tutorials and tests, **never a basis for a result**.

| folder | files | read by |
|---|---|---|
| `openmrg/_sample_8d/` | `openmrg_{cml,rad,municp_gauge,smhi_gauge}_{8d,5min_2h}.nc` | `example_data.load("openmrg", …)`, `examples/`, `opensense_pipeline` |
| `openrainer/_sample_8d/` | `openrainer_{cml,radar,gauges}_8d.nc` | `example_data.load("openrainer", "8d")` |
| `openmesh/_sample_20d/` | `openmesh_{cml,wu_pws}_{1d,1w,20d}.nc`, `openmesh_asos_ws_20d.nc` | `example_data.load("openmesh", …)` |
| `ams_pws/_sample/` | `ams_pws_full_period.nc`, `ams_gauges_full_period.nc` — 134 Amsterdam Netatmo PWS + reference gauges (de Vos et al. 2019) | `example_data.load("ams_pws", "full_period")` |
