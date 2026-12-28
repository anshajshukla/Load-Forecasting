"""Daily Delhi energy from delhisldc.org, as a second source when Grid-India's dataset is behind.

    python -m pipeline.sldc_daily   # scrape recent days -> data/sldc/daily.csv

SLDC publishes Delhi's load every 5 minutes. A day's energy (MU) is the sum of its hourly mean loads
(MW) / 1000, kept only when at least 23 of 24 hours have readings. SLDC's number is not defined
exactly like Grid-India's "energy met", so `fill_from_sldc` rescales it by the median Grid-India/SLDC
ratio over the last 60 days both report, and fills only days Grid-India has not reported yet.
Filled days are listed in data/sldc/filled_days.csv so every result can be split by source.

delhisldc.org answers Indian IP addresses only, so this runs on a self-hosted GitHub runner in India
(see .github/workflows/daily-forecast.yml).
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .sldc import OUT, fetch, parse_day, to_hourly

DAILY_SLDC = OUT / "daily.csv"
FILLED = OUT / "filled_days.csv"
MIN_HOURS, RATIO_WINDOW, MIN_OVERLAP = 23, 60, 14


def daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    g = hourly["delhi"].resample("D")
    d = pd.DataFrame({"sldc_energy_mu": g.sum() / 1000, "sldc_peak_mw": g.max(), "hours": g.count()})
    d.loc[d["hours"] < MIN_HOURS, ["sldc_energy_mu", "sldc_peak_mw"]] = float("nan")
    d.loc[d["hours"] < 24, "sldc_energy_mu"] *= 24 / d["hours"]  # one missing hour: scale up the day
    d.index.name = "date"
    return d


def scrape_days(start: date, end: date, out: Path = OUT) -> pd.DataFrame:
    import requests

    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    s, frames = requests.Session(), []
    d = start
    while d <= end:
        try:
            frames.append(to_hourly(parse_day(fetch(d, s, raw), d)))
        except Exception as e:  # noqa: BLE001 - a missing day stays missing
            print(f"FAILED {d}: {type(e).__name__}: {e}")
        d += timedelta(days=1)
    if not frames:
        raise SystemExit("no SLDC day could be read")
    new = daily_from_hourly(pd.concat(frames))
    if DAILY_SLDC.exists():
        old = pd.read_csv(DAILY_SLDC, parse_dates=["date"]).set_index("date")
        new = new.combine_first(old)
    out.mkdir(parents=True, exist_ok=True)
    new.sort_index().to_csv(DAILY_SLDC)
    print(f"{new['sldc_energy_mu'].notna().sum()} SLDC days -> {DAILY_SLDC}")
    return new


def fill_from_sldc(grid: pd.Series, sldc: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """Grid-India series with days after its last report filled from rescaled SLDC values."""
    both = pd.concat([grid.rename("grid"), sldc.rename("sldc")], axis=1).dropna()
    both = both[both.index <= grid.last_valid_index()].tail(RATIO_WINDOW)
    if len(both) < MIN_OVERLAP:
        return grid, pd.DataFrame(columns=["date", "energy_mu", "sldc_energy_mu", "ratio"])
    ratio = float((both["grid"] / both["sldc"]).median())
    new_days = sldc.index[(sldc.index > grid.last_valid_index()) & sldc.notna()]
    filled = pd.DataFrame({"date": new_days, "energy_mu": (sldc[new_days] * ratio).round(2).to_numpy(),
                           "sldc_energy_mu": sldc[new_days].round(2).to_numpy(), "ratio": round(ratio, 4)})
    out = pd.concat([grid, pd.Series(filled["energy_mu"].to_numpy(), index=new_days)]).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out, filled


def agreement(grid: pd.Series, sldc: pd.Series) -> dict:
    both = pd.concat([grid.rename("grid"), sldc.rename("sldc")], axis=1).dropna()
    r = both["grid"] / both["sldc"]
    return {"days": len(both), "ratio_median": float(r.median()), "ratio_iqr": float(r.quantile(.75) - r.quantile(.25)),
            "mape_after_rescale": float(((both["sldc"] * r.median() - both["grid"]).abs() / both["grid"]).mean() * 100)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="pipeline.sldc_daily")
    p.add_argument("--days", type=int, help="days back from yesterday to scrape (default: 90 on the first run, "
                   "to overlap Grid-India for rescaling; 10 after that)")
    a = p.parse_args(argv)
    days = a.days or (10 if DAILY_SLDC.exists() else 90)
    end = date.today() - timedelta(days=1)
    new = scrape_days(end - timedelta(days=days - 1), end)
    from .daily import DAILY_CSV
    g = pd.read_csv(DAILY_CSV, parse_dates=["date"]).set_index("date")["energy_mu"]
    print("agreement with Grid-India:", agreement(g, new["sldc_energy_mu"]))


if __name__ == "__main__":
    main()
