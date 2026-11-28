# OpenMesh NYC

Everything about the **OpenMesh** dataset in one place: the manuscript, the
data-collection pipelines that built it, and the notebooks that read and
explore it.

OpenMesh is a public dataset of wireless signal measurements from the
[NYC Mesh](https://www.nycmesh.net/), a community-run network in New York
City. Links provisioned for affordable internet access are repurposed
opportunistically for high-resolution urban weather monitoring.

- **Coverage:** 103 links in Lower Manhattan and Brooklyn, November 2023 – June 2024
- **Bands:** 5–6 GHz (C), 24 GHz (K), 58–70 GHz (V, mmWave)
- **Ground truth:** 37 Weather Underground PWS (5/15-min) + 3 NOAA ASOS stations
- **Study period:** ~900 mm total rainfall, from intense rain to the winter
  2023–24 snowstorms; attenuation up to 30 dB with frequent V-band outages
- **Data DOI:** [10.5281/zenodo.15268340](https://doi.org/10.5281/zenodo.15268340) (all versions; FieldSense reads
  [10.5281/zenodo.15287692](https://doi.org/10.5281/zenodo.15287692)); PWS
  [10.5281/zenodo.17508286](https://doi.org/10.5281/zenodo.17508286)
- **Code:** https://github.com/drorjac/OpenMesh

> **Versions.** OpenMesh 2.1.0 ([doi:10.5281/zenodo.24364841](https://doi.org/10.5281/zenodo.24364841),
> 376 links / 773 sublinks, Oct 2023 - Oct 2026; 2.0.0 with `OPENMESH_V2_RELEASE=2.0.0`) is what FieldSense reads by default; the ESSD
> record below is v1 (`OPENMESH_DATASET=v1`). See `docs/data.md`.

## Structure

```
openmesh_nyc/
├── paper/
│   └── openmesh_essd.tex       # LaTeX source of the published ESSD article
├── notebooks/
│   ├── openmesh_data.ipynb               # START HERE: pull, format check, links, PWS, ASOS (concise)
│   ├── asos_pipeline.ipynb               # NOAA ASOS collection pipeline
│   ├── wu_pipeline.ipynb                 # Weather Underground collection pipeline
│   └── nexrad_rain_vs_snow.ipynb         # radar over the network, rain vs snow
├── src/
│   ├── stations.py             # PWS / ASOS totals, accumulation, dead-station check
│   └── fetch/                  # the collection pipelines the notebooks drive
│       ├── asos_functions.py
│       └── wu_functions.py     wu_plotting.py
├── tests/test_stations.py
├── requirements.txt
└── README.md
```

`openmesh_data.ipynb` covers what the three archived notebooks did, in ~25 lines
of calls into `core.opensense` and `src/stations.py`, and runs offline on the
curated 20-day subset. The full records: `python -m core.opensense.fetch
--dataset openmesh` (CML, CC-BY-4.0) and `--dataset openmesh_pws` (PWS,
CC-BY-NC-4.0, non-commercial). The collection pipelines need network access,
and `wu_pipeline.ipynb` a Weather Underground API key read from
`src/config.py`, which is not in the repository.

Two facts from the 20-day subset worth knowing before using it: most links
report one sublink (51 of 75; 20 report two, 4 three), and 8 of the 37 PWS
record under 1 mm in 20 days against ~70 mm at the rest. Seven of those are
89-100% missing; one (KNYNEWYO1622) reports throughout but stays at zero,
and pypwsqc's faulty-zero filter flags 88% of its record.

The published data itself is in the shared store `~/data/cml/openmesh/`,
alongside the other open datasets — see *Data* below and `docs/data.md`.

## Data

Network maps and the dataset description live in
`data/outputs/OpenMesh_NYC/`. The measurement files are not in git: they are
read from `~/data/cml/openmesh/release_v1/` (see `docs/data.md`), and
`python -m core.opensense.fetch --dataset openmesh` fetches them there from Zenodo.

The notebooks locate `src/` by walking up from their own directory, so they
run from anywhere inside this project without path fiddling.

## Radar

OpenMesh ships CMLs, PWS and ASOS but **no radar**, so there is no gridded
reference to score a CML-derived field against — the one thing OpenMRG and
OpenRainER both have. `core/radar/nexrad.py` (shared, since `opensense_pipeline`
uses it too) supplies one from **KOKX**
(Upton, NY), the NEXRAD covering New York City, through the Iowa
Environmental Mesonet archive.

```bash
python -m core.radar.nexrad --classify        # which days
python -m core.radar.nexrad --date 2024-01-16 # fetch one
python -m core.radar.nexrad --best 3 --kind snow
```

Days are classified from METAR present-weather codes at the four NYC ASOS
stations — `SN`/`SG`/`IC`/`PL` for frozen, `RA`/`DZ`/`TS` for liquid — which
is more reliable than a temperature threshold near the melting layer.

| | strongest days | daily precip |
|---|---|---|
| snow | 2024-01-16, 02-13, 02-17 | 8.8, 16.8, 6.8 mm |
| rain | 2024-03-23, 2023-12-18, 11-22 | 84.1, 60.2, 50.9 mm |

**2024-01-16 and 01-19 fall inside the OpenMesh 20-day example subset**, so
radar and CML cover the same hours and can be compared directly.

### Rain and snow need different conversions

Reflectivity becomes a rate through a power law whose coefficients are not
the same for the two — snow of a given liquid-water-equivalent rate scatters
much more than rain:

| | relation | |
|---|---|---|
| rain | `Z = 200 R^1.6` | Marshall-Palmer |
| snow | `Z = 180 S^2.0` | Sekhon-Srivastava, the WSR-88D operational pair |

At 40 dBZ the rain relation gives 11.5 mm/h against snow's 7.5 — applying it
to a snow day overstates the rate by half. The module picks the relation from
the day's classification.

Two caveats that matter for any comparison against the links: the beam is
several hundred metres above the city, and that gap between beam and ground
is larger in snow than in rain; and published snow relations disagree with
each other by a factor of two or more, so `Z = 180 S^2.0` is a defensible
choice rather than a settled one.

`notebooks/nexrad_rain_vs_snow.ipynb` works through all of it.

## Related

- [`nyc_rain_maps`](../../maps/nyc/): rain maps from these links against MRMS, PWS and ASOS
  over 52 storms.
- [`multisensor_maps`](../../maps/multisensor/), [`radar_adjustment`](../../maps/radar_adjustment/): New
  York alongside Gothenburg and Emilia-Romagna; MRMS adjusted with the PWS and links.
- [`examples/03_openmesh.ipynb`](../../../examples/03_openmesh.ipynb) and
  [`tutorials/01_open_data.ipynb`](../../../tutorials/): the dataset next to the other open
  networks.

## The manuscript

The article is published: Jacoby et al. (2026), *Earth System Science Data*
18, 5817-5836, [doi:10.5194/essd-18-5817-2026](https://doi.org/10.5194/essd-18-5817-2026).
`paper/openmesh_essd.tex` is its LaTeX source. Building it needs the
`copernicus` class and the figures, which are not in this repository.

## Citation

```bibtex
@article{jacoby2026openmesh,
  title={OpenMesh: Wireless Signal Dataset for Opportunistic Urban Weather Sensing in New York City},
  author={Jacoby, Dror and Yu, Shuyue and Hu, Qianfei and Hine, Zachary and Johnson, Rob and Ostrometzky, Jonatan and Kadota, Igor and Zussman, Gil and Messer, Hagit},
  journal={Earth System Science Data},
  volume={18},
  pages={5817--5836},
  year={2026},
  doi={10.5194/essd-18-5817-2026}
}
```
