"""SLDC as a second daily source: energy from 5-minute loads, rescaling, and Grid-India always winning."""
import numpy as np
import pandas as pd

from pipeline.forecast import update_log
from pipeline.sldc_daily import daily_from_hourly, fill_from_sldc


def test_daily_energy_from_hourly_load():
    idx = pd.date_range("2026-12-01", periods=48, freq="h")
    h = pd.DataFrame({"delhi": 3000.0}, index=idx).drop(idx[30])  # one hour missing on day 2
    d = daily_from_hourly(h)
    assert d["sldc_energy_mu"].round(6).tolist() == [72.0, 72.0]   # 24 h x 3000 MW = 72 MU, gap scaled up
    assert d["hours"].tolist() == [24, 23]
    short = daily_from_hourly(h.drop(idx[31:34]))
    assert np.isnan(short["sldc_energy_mu"].iloc[1])                 # 20 hours: not a usable day


def test_fill_rescales_and_never_overwrites_grid_india():
    days = pd.date_range("2026-11-01", periods=40)
    sldc = pd.Series(100.0, index=days)
    grid = pd.Series(98.0, index=days[:32])                          # Grid-India 2% lower, 8 days behind
    out, filled = fill_from_sldc(grid, sldc)
    assert (out[days[:32]] == 98.0).all()
    assert out[days[32:]].round(2).tolist() == [98.0] * 8 and len(filled) == 8
    _, none = fill_from_sldc(grid[:5], sldc)                          # too little overlap to rescale
    assert none.empty


def test_sldc_score_is_replaced_once_grid_india_reports(tmp_path):
    path = tmp_path / "live.csv"
    f = {"target_date": "2026-12-05", "made_at_utc": "2026-12-04T15:00:00+00:00", "pred": 100.0,
         "lo80": 1, "hi80": 2, "lo95": 1, "hi95": 2}
    df = pd.DataFrame({"energy_mu": [98.0]}, index=pd.to_datetime(["2026-12-05"]))
    log = update_log(f, df, path, sldc_days=frozenset({"2026-12-05"}))
    assert log["actual_source"].tolist() == ["sldc"] and log["abs_pct_error"].tolist() == [2.04]
    df.loc["2026-12-05", "energy_mu"] = 100.0                         # Grid-India's value arrives
    log = update_log(None, df, path)
    assert log["actual_source"].tolist() == ["grid-india"] and log["abs_pct_error"].tolist() == [0.0]
