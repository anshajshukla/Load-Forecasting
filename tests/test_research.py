"""Paper evaluation protocol: 2026 never enters, and the significance test behaves."""
import numpy as np
import pandas as pd
import pytest

from research.common import DEV_END, load_dev, save
from research.evaluate import dm_test


def test_dev_data_stops_before_2026():
    assert load_dev().index.max() < pd.Timestamp(DEV_END)


def test_save_refuses_2026(tmp_path, monkeypatch):
    import research.common as c
    monkeypatch.setattr(c, "OUT", tmp_path)
    with pytest.raises(AssertionError):
        save("x", pd.Series([1.0], index=pd.to_datetime(["2026-01-01"])))


def test_dm_sign_and_power():
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal(0, 1, 2000))
    stat, p = dm_test(a, a + 0.2)          # a has lower loss
    assert stat < 0 and p < 1e-6
    _, p_same = dm_test(a, rng.permutation(a))
    assert p_same > 0.01


def test_regional_demand_uses_only_yesterday(tmp_path, monkeypatch):
    import research.variables as v
    idx = pd.date_range("2024-01-01", periods=10)
    r = pd.DataFrame(np.arange(80, dtype=float).reshape(10, 8) + 100, index=idx.rename("date"),
                     columns=["nr_energy_mu", "nr_peak_mw", "india_energy_mu", "india_peak_mw", "haryana_energy_mu",
                              "up_energy_mu", "punjab_energy_mu", "rajasthan_energy_mu"])
    path = tmp_path / "r.csv"
    r.to_csv(path)
    monkeypatch.setattr(v, "REGIONAL_CSV", path)
    before = pd.concat(v.regional(idx).values(), axis=1)
    r.loc["2024-01-06":] *= 3  # change day d=6 Jan and everything after it
    r.to_csv(path)
    after = pd.concat(v.regional(idx).values(), axis=1)
    pd.testing.assert_frame_equal(before.loc[:"2024-01-06"], after.loc[:"2024-01-06"])
