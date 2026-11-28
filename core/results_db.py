"""
SQL over FieldSense's result tables, with DuckDB.

Every project writes its scores as CSV under ``projects/<stage>/<project>/results/``.
:func:`connect` opens an in-memory DuckDB database where:

``catalog``            one row per result table: view name, project, file, rows, columns
``<view>``             one read-only view per CSV, named after its path without
                       ``results/`` (``maps/multisensor/results/events_25/link_scores.csv``
                       -> ``maps_multisensor_events_25_link_scores``)
``scores``             the score tables of nine projects in one long table:
                       ``project, file, network, reference, method, scope, event,
                       lead_min, metric, value`` (``core/sql/scores.sql``)
``events``             the storm lists of the map projects (``core/sql/events.sql``)
``links``, ``stations``  the sensors of the three city networks, with
                       ``sensors=True``: one row per sublink (sites, mid-point, length,
                       frequency, polarization) and per point gauge (see :func:`add_sensors`)

and the macros ``haversine_km(lat1, lon1, lat2, lon2)`` and ``event_start(name)`` (the
start hour in a storm's name: the projects write ``20150602T04``, ``openmrg 2015-06-02
04`` or ``openmesh_20231121T18``; ``scores`` and ``events`` carry it as ``event_start``,
the column to join them on, with ``network``).

Nothing is computed again: the views read the committed CSVs as they are, so a
query returns the published numbers.

    from core.results_db import connect
    con = connect()
    con.sql("SELECT * FROM catalog").df()
    con.sql('''
        SELECT network, method, value AS nrmse FROM scores
        WHERE project = 'maps/multisensor' AND file = 'pooled_map_scores'
          AND reference = 'radar' AND metric = 'nrmse'
        ORDER BY network, nrmse''').df()

Needs the ``sql`` extra (``pip install -e .[sql]``). Examples: ``docs/sql.md`` and
``examples/sql_queries.ipynb``.
"""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import pandas as pd

from core.data_paths import OUTPUTS, REPO_ROOT

PROJECTS = REPO_ROOT / "projects"
SQL_DIR = Path(__file__).resolve().parent / "sql"

_MACROS = r"""
-- the start hour in a storm's name, however a project writes it:
-- 20150602T04, openmrg 2015-06-02 04, openmesh_20231121T18, rain 2023-10-29 08
CREATE OR REPLACE MACRO event_start(e) AS
    try_strptime(regexp_replace(
        regexp_extract(e, '(\d{4})-?(\d{2})-?(\d{2})[T ](\d{2})', 0), '[-T ]', '', 'g'),
        '%Y%m%d%H');
CREATE OR REPLACE MACRO haversine_km(lat1, lon1, lat2, lon2) AS
    2 * 6371.0088 * asin(sqrt(
        pow(sin(radians(lat2 - lat1) / 2), 2)
        + cos(radians(lat1)) * cos(radians(lat2)) * pow(sin(radians(lon2 - lon1) / 2), 2)));
"""


def _sql(con, query: str) -> list:
    """Run ``query`` and fetch it all (DuckDB keeps a connection busy until a result is read)."""
    return con.execute(query).fetchall()


def _duckdb():
    try:
        import duckdb
    except ImportError as e:                       # pragma: no cover - message only
        raise ImportError("core.results_db needs duckdb: pip install -e .[sql]") from e
    return duckdb


def result_files(projects: Path = PROJECTS) -> list[Path]:
    """Every ``results/**/*.csv`` under ``projects/<stage>/<project>/``, sorted."""
    return sorted(p for p in projects.glob("*/*/results/**/*.csv") if p.is_file())


def view_name(path: Path, projects: Path = PROJECTS) -> str:
    """``maps/multisensor/results/merging/events.csv`` -> ``maps_multisensor_merging_events``."""
    parts = path.relative_to(projects).with_suffix("").parts
    parts = [p for i, p in enumerate(parts) if not (i == 2 and p == "results")]
    return re.sub(r"[^0-9a-zA-Z]+", "_", "_".join(parts)).strip("_").lower()


def _read_csv_sql(path: Path) -> str:
    p = str(path).replace("'", "''")
    # every row is used for type detection: the files are small, and a column that is
    # empty in its first rows would otherwise be read as text
    return (f"read_csv('{p}', header = true, sample_size = -1, "
            f"nullstr = ['', 'nan', 'NaN', 'None'])")


def connect(database: str = ":memory:", projects: Path = PROJECTS,
            sensors: bool = False, read_only: bool = False):
    """A DuckDB connection with the result views, ``catalog``, ``scores`` and ``events``.

    ``sensors=True`` also loads the ``links`` and ``stations`` tables of the three
    networks (from a Parquet cache once built, see :func:`add_sensors`)."""
    duckdb = _duckdb()
    con = duckdb.connect(database, read_only=read_only)
    _sql(con, _MACROS)
    rows = []
    for path in result_files(projects):
        name = view_name(path, projects)
        _sql(con, f'CREATE OR REPLACE VIEW "{name}" AS SELECT * FROM {_read_csv_sql(path)}')
        cols = [c[0] for c in _sql(con, f'DESCRIBE "{name}"')]
        n = _sql(con, f'SELECT count(*) FROM "{name}"')[0][0]
        rel = path.relative_to(projects)
        rows.append({"view": name, "project": "/".join(rel.parts[:2]),
                     "file": "/".join(rel.parts[3:]), "rows": n,
                     "columns": ", ".join(cols)})
    catalog = pd.DataFrame(rows, columns=["view", "project", "file", "rows", "columns"])
    con.register("_catalog", catalog)
    _sql(con, "CREATE OR REPLACE TABLE catalog AS SELECT * FROM _catalog")
    con.unregister("_catalog")
    for script in ("scores.sql", "events.sql"):
        _run_script(con, SQL_DIR / script, catalog)
    if sensors:
        add_sensors(con)
    return con


_STD = "'^(n|coverage|mean_ref|mean_est|bias|rel_bias|mae|rmse|nrmse|corr|pod|far|csi)$'"


def _run_script(con, path: Path, catalog: pd.DataFrame) -> None:
    """Run a ``core/sql`` script (format in ``core/sql/scores.sql``).

    Each ``-- @block <globs>`` is repeated for every result view matching a glob; a glob
    matching nothing (results not on disk) adds no block. ``-- @block always`` is added
    once, as written."""
    text = path.read_text()
    head, _, body = text.partition("-- @blocks")
    selects = []
    for chunk in body.split("-- @block ")[1:]:
        globs, _, sql = chunk.partition("\n")
        sql = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
        if globs.split() == ["always"]:            # the typed key columns, no rows
            selects.append(sql.strip())
            continue
        for row in catalog.itertuples():
            if any(fnmatch.fnmatchcase(row.view, g) for g in globs.split()):
                fill = {"{view}": f'"{row.view}"', "{project}": row.project,
                        "{file}": row.file, "{std}": _STD}
                selects.append(re.sub(r"\{\w+\}", lambda m: fill.get(m[0], m[0]), sql.strip()))
    if len(selects) > 1:
        blocks = "\nUNION ALL BY NAME\n".join(f"({s})" for s in selects)
        _sql(con, head.strip().replace("{blocks}", blocks))


# ---------------------------------------------------------------------------
# sensors of the three networks

_LINK_COLUMNS = ["network", "link", "cml_id", "sublink_id", "frequency_ghz", "length_km",
                 "polarization", "site_0_lat", "site_0_lon", "site_1_lat", "site_1_lon",
                 "mid_lat", "mid_lon"]


def links_frame(networks=("openmrg", "openrainer", "openmesh")) -> pd.DataFrame:
    """The links table of each network on one set of columns (frequency in GHz, km)."""
    from core.opensense.networks import NETWORKS
    parts = []
    for key in networks:
        t = NETWORKS[key].links_table().reset_index()
        if "link" not in t.columns:
            t = t.rename(columns={t.columns[0]: "link"})
        t = t.rename(columns={"frequency": "frequency_ghz", "length": "length_km"})
        t["network"] = key
        t["cml_id"] = t["cml_id"].astype(str)
        t["sublink_id"] = t["sublink_id"].astype(str)
        t["mid_lat"] = (t.site_0_lat + t.site_1_lat) / 2
        t["mid_lon"] = (t.site_0_lon + t.site_1_lon) / 2
        parts.append(t[_LINK_COLUMNS])
    return pd.concat(parts, ignore_index=True)


def stations_frame(networks=("openmrg", "openrainer", "openmesh")) -> pd.DataFrame:
    """Every point gauge (PWS, municipal, national) of each network: one row per station.

    Read from one day at the start of each record; ASOS (OpenMesh) needs the IEM web
    service and is skipped."""
    from core.opensense.networks import NETWORKS
    rows = []
    for key in networks:
        net = NETWORKS[key]
        t0 = pd.Timestamp(net.period[0]).normalize()
        sets = ["pws"] if key == "openmesh" else None
        for kind, ds in net.points(t0, t0 + pd.Timedelta("1D"), sets).items():
            rows.append(pd.DataFrame({
                "network": key, "kind": kind, "station": ds.station.values.astype(str),
                "lat": ds.lat.values.astype(float), "lon": ds.lon.values.astype(float),
                "step": ds.attrs.get("step")}))
    return pd.concat(rows, ignore_index=True)


def add_sensors(con, networks=("openmrg", "openrainer", "openmesh"), refresh: bool = False) -> None:
    """Load ``links`` and ``stations`` into ``con``.

    The first call reads the datasets (about 40 s) and caches both tables as Parquet under
    ``data/outputs/results_db/``; later calls read the cache unless ``refresh``."""
    cache = OUTPUTS / "results_db"
    tag = "_".join(networks)
    for name, build in (("links", links_frame), ("stations", stations_frame)):
        path = cache / f"{name}_{tag}.parquet"
        p = str(path).replace("'", "''")
        if refresh or not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            con.register("_frame", build(networks))
            _sql(con, f"COPY _frame TO '{p}' (FORMAT parquet)")
            con.unregister("_frame")
        _sql(con, f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_parquet('{p}')")
