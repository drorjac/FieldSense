"""core.results_db: the SQL views read the committed result tables as they are."""

import math

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from core import results_db as rdb  # noqa: E402

KEYS = ["project", "file", "network", "reference", "method", "scope", "event", "lead_min", "metric"]


@pytest.fixture(scope="module")
def con():
    return rdb.connect()


def test_view_names():
    p = rdb.PROJECTS / "maps/multisensor/results/events_25/link_scores.csv"
    assert rdb.view_name(p) == "maps_multisensor_events_25_link_scores"
    p = rdb.PROJECTS / "retrieval/rnn_three_networks/results/gru_physics_nbr/scores.csv"
    assert rdb.view_name(p) == "retrieval_rnn_three_networks_gru_physics_nbr_scores"


def test_every_csv_is_a_view_with_its_rows(con):
    files = rdb.result_files()
    catalog = con.sql("SELECT * FROM catalog").df()
    assert len(catalog) == len(files) > 0
    assert catalog["view"].is_unique
    for path, row in zip(files, catalog.itertuples()):
        assert row.view == rdb.view_name(path)
        assert row.rows == len(pd.read_csv(path)), path


def test_scores_has_every_project_and_no_duplicate_keys(con):
    projects = {r[0] for r in con.sql("SELECT DISTINCT project FROM scores").fetchall()}
    assert {"maps/multisensor", "maps/nyc", "maps/radar_adjustment", "maps/wet_area",
            "maps/link_weights", "maps/netherlands", "retrieval/rnn_three_networks",
            "nowcasting/multisensor", "nowcasting/pysteps"} <= projects
    dup = con.sql(f"SELECT {', '.join(KEYS)}, count(*) c FROM scores "
                  f"GROUP BY ALL HAVING c > 1").fetchall()
    assert dup == []
    assert con.sql("SELECT count(*) FROM scores WHERE value IS NULL OR isnan(value)").fetchall()[0][0] == 0


@pytest.mark.parametrize("rel, where, query, column, metric", [
    ("maps/multisensor/results/pooled_map_scores.csv",
     "network = 'openmrg' AND reference = 'radar' AND method = 'pws' AND scope = 'cells <= 2 km of a link'",
     "network == 'openmrg' and reference == 'radar' and estimate == 'pws' and cells == '<= 2 km of a link'",
     "nrmse", "nrmse"),
    ("maps/radar_adjustment/results/scores.csv",
     "network = 'openmrg' AND method = 'radar' AND scope = 'pinned, default'",
     "network == 'openmrg' and product == 'radar' and version == 'pinned' and checks == 'default'",
     "pcc", "corr"),
    ("nowcasting/multisensor/results/scores_openmrg.csv",
     "method = 'R|persistence' AND lead_min = 5 AND scope = 'domain'",
     "forecast == 'R|persistence' and lead_min == 5 and region == 'domain'",
     "CSI_0.5", "csi_0.5"),
])
def test_a_score_is_the_published_number(con, rel, where, query, column, metric):
    project, file = "/".join(rel.split("/")[:2]), rel.split("/results/")[1]
    got = con.sql(f"SELECT value FROM scores WHERE project = '{project}' AND file = '{file}' "
                  f"AND metric = '{metric}' AND {where}").fetchall()
    want = pd.read_csv(rdb.PROJECTS / rel).query(query)[column]
    assert len(got) == len(want) == 1
    assert math.isclose(got[0][0], float(want.iloc[0]))


def test_events_join_the_event_scores(con):
    n = con.sql("""
        SELECT count(*) FROM scores s JOIN events e
          ON s.project = e.project AND s.network = e.network AND s.event_start = e.event_start
        WHERE s.project = 'maps/multisensor' AND s.file = 'event_scores.csv'
          AND e.file = 'events.csv'""").fetchall()[0][0]
    total = con.sql("""SELECT count(*) FROM scores WHERE project = 'maps/multisensor'
                       AND file = 'event_scores.csv'""").fetchall()[0][0]
    assert n == total > 0


def test_event_start_reads_every_naming(con):
    names = ["20150602T04", "openmrg 2015-06-02 04", "openmrg_20150602T04"]
    got = {con.sql(f"SELECT event_start('{n}')").fetchall()[0][0] for n in names}
    assert got == {pd.Timestamp("2015-06-02 04:00").to_pydatetime()}
    assert con.sql("SELECT event_start('case 3')").fetchall()[0][0] is None


def test_haversine_km(con):
    # one degree of latitude, and Gothenburg to Bologna (about 1,470 km)
    d1 = con.sql("SELECT haversine_km(57.0, 12.0, 58.0, 12.0)").fetchall()[0][0]
    assert abs(d1 - 111.2) < 0.2
    d2 = con.sql("SELECT haversine_km(57.71, 11.97, 44.49, 11.34)").fetchall()[0][0]
    assert 1450 < d2 < 1480


def test_a_missing_project_drops_its_blocks(tmp_path, con):
    """A checkout without some results still builds ``scores`` from the rest."""
    src = rdb.PROJECTS / "maps/link_weights/results/test_scores.csv"
    dst = tmp_path / "maps/link_weights/results/test_scores.csv"
    dst.parent.mkdir(parents=True)
    dst.write_text(src.read_text())
    small = rdb.connect(projects=tmp_path)
    assert small.sql("SELECT DISTINCT project FROM scores").fetchall() == [("maps/link_weights",)]
    assert not _has(small, "events")                 # no storm list among the files


def _has(con, name):
    return bool(con.sql(f"SELECT 1 FROM duckdb_views() WHERE view_name = '{name}'").fetchall())
