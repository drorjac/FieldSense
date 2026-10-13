"""core.opensense.openmesh reads OpenMesh v1 and v2 files in one shape - synthetic files only."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from core.opensense import openmesh as om


def _cml_file(path, v2: bool):
    """A 2-link x 2-sublink OpenSense CML file, laid out like v1 or like v2."""
    t = pd.date_range("2025-04-21", periods=6, freq="1min")
    rsl = np.full((2, 2, 6), -50.0, dtype="float32")
    rsl[1, 1] = np.nan                                     # sublink that never reports
    ds = xr.Dataset(coords={"cml_id": ["1", "2"], "sublink_id": ["sublink_1", "sublink_2"], "time": t})
    ds["frequency"] = (("cml_id", "sublink_id"), [[68040.0, 68040.0], [5765.0, np.nan]])
    ds = ds.set_coords("frequency")
    for k, v in {"site_0_lat": [40.70, 40.71], "site_0_lon": [-73.99, -73.98],
                 "site_1_lat": [40.72, 40.73], "site_1_lon": [-73.97, -73.96],
                 "length": [2000.0, 1500.0]}.items():
        ds = ds.assign_coords({k: ("cml_id", v)})
    pol = [["vertical", "vertical"], ["horizontal", ""]] if v2 else [["V", "V"], ["H", ""]]
    ds = ds.assign_coords({("polarization" if v2 else "polarisation"): (("cml_id", "sublink_id"), pol)})
    if v2:
        rsl[0, 0, 3:] = np.nan                             # rsl stops, rsl_avg goes on
        avg = np.full_like(rsl, np.nan)
        avg[0, 0, 3:] = -55.0
        ds["rsl_avg"] = (("cml_id", "sublink_id", "time"), avg)
    ds["rsl"] = (("cml_id", "sublink_id", "time"), rsl)
    ds.to_netcdf(path)
    return path


@pytest.mark.parametrize("v2", [False, True])
def test_both_versions_give_one_link_set_shape(tmp_path, monkeypatch, v2):
    monkeypatch.setattr(om.dp, "OUTPUTS", tmp_path)        # v2 availability cache
    ds = om.open_openmesh(_cml_file(tmp_path / "cml.nc", v2))
    table = om.sublinks_table(ds)
    assert list(table.index) == ["1/sublink_1", "1/sublink_2", "2/sublink_1"]
    assert list(table.polarization) == ["v", "v", "h"]
    assert table.loc["1/sublink_1", "frequency"] == pytest.approx(68.04)
    links = om.load_links("2025-04-21", "2025-04-21 00:05", ["1/sublink_1"], ds=ds)
    expected = [-50, -50, -50, -55, -55, -55] if v2 else [-50] * 6
    np.testing.assert_allclose(links.rsl.values[0], expected)
    assert links.attrs["openmesh_version"] == ("v2" if v2 else "v1")


def test_version_switch(monkeypatch):
    monkeypatch.setattr(om, "_active", None)
    monkeypatch.delenv("OPENMESH_DATASET", raising=False)
    assert om.active() == "v2"
    monkeypatch.setenv("OPENMESH_DATASET", "v1")
    assert om.active() == "v1"
    assert om.use("v2") == "v2" and om.active() == "v2"
    with pytest.raises(ValueError):
        om.use("v3")
