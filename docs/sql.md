# SQL over the results

Each project writes its scores as CSV under `projects/<stage>/<project>/results/`, in its
own layout. [`core/results_db.py`](../core/results_db.py) opens all of them in one
[DuckDB](https://duckdb.org) database, so a question that spans projects, networks or
storms is one query. Nothing is computed again: the views read the committed files, so a
query returns the published numbers.

```bash
pip install -e .[sql]
```

```python
from core.results_db import connect

con = connect()                    # about 4 s; sensors=True adds links and stations
con.sql("SELECT * FROM catalog").df()
```

Worked queries, executed: [`examples/sql_queries.ipynb`](../examples/sql_queries.ipynb).

## Tables

| table | rows | what |
|---|---|---|
| `catalog` | one per CSV | `view, project, file, rows, columns` |
| `<view>` | as the CSV | every results CSV under its path, without `results/`: `maps/multisensor/results/events_25/link_scores.csv` is `maps_multisensor_events_25_link_scores` |
| `scores` | ~310,000 | the score tables of nine projects, one number per row (below) |
| `events` | ~230 | the storm lists of `maps/multisensor`, `maps/link_weights` and `maps/nyc` |
| `links` | 1,803 | with `sensors=True`: every sublink of OpenMRG, OpenRainER and OpenMesh: `network, link, cml_id, sublink_id, frequency_ghz, length_km, polarization, site_0/1_lat/lon, mid_lat, mid_lon` |
| `stations` | 397 | with `sensors=True`: every point gauge: `network, kind (pws, city, smhi, gauges), station, lat, lon, step`. OpenMesh's ASOS stations need the IEM web service and are left out |

`links` and `stations` come from the network loaders (`core.opensense.networks`), so they
need the datasets in the data store ([data.md](data.md)). The first call reads them
(about 40 s) and caches both tables as Parquet under `data/outputs/results_db/`;
`add_sensors(con, refresh=True)` rebuilds the cache.

Macros:

- `haversine_km(lat1, lon1, lat2, lon2)`: great-circle distance.
- `event_start(name)`: the start hour in a storm's name. The projects write the same
  storm as `20150602T04`, `openmrg 2015-06-02 04` or `openmrg_20150602T04`. `scores` and
  `events` both carry it as `event_start`, so join them on `network` and `event_start`.
  The New York study names storms by day (`rain#5 2023-11-21`), so join its scores on
  `event` instead.

## `scores`

| column | |
|---|---|
| `project` | `maps/multisensor`, `nowcasting/pysteps`, ... |
| `file` | the CSV under `results/`, e.g. `events_25/pooled_map_scores.csv`. Variants of a study (`events_25/`, `all_events/`) are told apart here |
| `network` | `openmrg`, `openrainer`, `openmesh`, `netherlands`, `synthetic` |
| `reference` | what the estimate is scored against: `radar`, `gauges`, `pws`, `city`, `mrms`, `asos`, `target`, `knmi gauges`, `heldout gauges`, ... |
| `method` | the estimate: a map (`rnn idw`), a retrieval + map (`dynamic + idw`), a radar product (`ked_b`), a forecast (`R|extrapolation`), a nowcast input + method (`merged / steps`) |
| `scope` | the subset, as the project writes it (`cells <= 2 km of a link`, `all gauges`, `domain`, `pinned, default`, ...). NULL when the table scores one sample only |
| `event`, `event_start` | the storm, for per-storm tables; NULL when pooled |
| `lead_min` | forecast lead, nowcasting only |
| `metric` | lower case, as the project names it: `nrmse`, `rmse`, `mae`, `corr`, `bias`, `rel_bias`, `pod`, `far`, `csi`, `csi_1`, `fss_10km`, `crps`, `n`, `coverage`, ... |
| `value` | the number; NaN and empty cells are dropped |

Conventions to keep in mind:

- The scope text is the project's, so it differs a little between tables
  (`cells <= 2 km of a link` in `pooled_map_scores.csv`, `cells <= 2.0 km of a link` in
  `event_scores.csv`). Look it up with `SELECT DISTINCT scope ...` before filtering on it.
- `maps/radar_adjustment` uses poligrain's names. Pearson `pcc` appears here as `corr`, and
  `n_pairs` as `n`. Its `pbias` is in percent, while `rel_bias` elsewhere is a fraction.
- In `nowcasting/pysteps`, `bias_0.5`, `bias_1` and `bias_5` are frequency biases at the
  threshold, not mean errors (that one is `me`).
- The nowcast counts (`n_issues`, `n_forecasts`) appear as `n`.

Which projects and files are mapped, and how, is in
[`core/sql/scores.sql`](../core/sql/scores.sql): one `SELECT` block per kind of table.
A new results table joins `scores` by adding a block there. Its `-- @block <globs>` line
names the views it reads, and `tests/test_results_db.py` checks that no row is duplicated.
Projects that write no CSV scores (`physics_ml`, `simulation/regimes`) are not in
`scores`. Neither is `simulation/testbed`, whose tables are git-ignored; they appear as
views when they are on disk.

## Example

The three best link maps per network, against the radar, near the links:

```sql
SELECT network, method, round(value, 3) AS nrmse,
       rank() OVER (PARTITION BY network ORDER BY value) AS rank
FROM scores
WHERE project = 'maps/multisensor' AND file = 'pooled_map_scores.csv'
  AND reference = 'radar' AND scope = 'cells <= 2 km of a link' AND metric = 'nrmse'
  AND method NOT IN ('pws', 'city', 'gauges')
QUALIFY rank <= 3
ORDER BY network, rank
```

To keep a database file for another tool (DBeaver, the `duckdb` CLI), pass a path:
`connect("data/outputs/results.duckdb")`. The views read the CSVs when queried, so they
stay current. `catalog`, `links` and `stations` are copies made by `connect`.
