"""Which new input variables help the day-ahead Delhi forecast? (development years 2017-2025 only)

    python -m research.variables      # writes reports/paper/variables.md and variables.json

Each candidate group is added to the current model on its own and run through the paper protocol
(each test year trained on the 5 years before it, day-ahead, same bias correction). A Diebold-Mariano
test on daily absolute % error compares it with the current model. Groups that lower the error with
p < 0.05 are then added together, in order of their gain, and kept only while each still helps
(forward selection). 2026 is not used.

Every candidate is known when the forecast is made, at the end of day d-1:
* weather of day d (hourly shape, heat stress, rain timing): a weather forecast;
* regional demand: Grid-India reports day d-1 for every state in the same report as Delhi, so only
  values up to d-1 are used;
* calendar events and day length: fixed in advance.
"""
from __future__ import annotations

import json

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline.daily import PARAMS, WEATHER_CSV, _xy, mape, postprocess

from .common import OUT, REPO, TEST_YEARS, load_dev, year_split
from .evaluate import dm_test

REGIONAL_CSV = REPO / "data/posoco/regional_daily.csv"
LAT = 28.6139


def wet_bulb(t, rh):
    """Stull (2011) wet-bulb temperature, deg C, from air temperature (deg C) and relative humidity (%)."""
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def hourly_weather(index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    w = pd.read_csv(WEATHER_CSV, parse_dates=["datetime"]).set_index("datetime")
    t, rh, rain = w["temperature_2m"], w["relative_humidity_2m"], w["precipitation"]
    hr = w.index.hour
    day = lambda s: s.resample("D")
    wb = wet_bulb(t, rh)
    thi = t - 0.55 * (1 - rh / 100) * (t - 14.5)  # temperature-humidity (discomfort) index
    g = {}
    g["Heat shape (cooling degree hours, hours above 35 °C, afternoon and night temperature)"] = pd.DataFrame({
        "cdh24": day((t - 24).clip(lower=0)).sum(), "cdh30": day((t - 30).clip(lower=0)).sum(),
        "hours_above_35": day(t >= 35).sum(), "t_afternoon": day(t.where((hr >= 12) & (hr <= 17))).mean(),
        "t_night": day(t.where(hr <= 5)).mean(), "t_evening": day(t.where((hr >= 18) & (hr <= 23))).mean()})
    g["Humid heat (wet-bulb temperature, discomfort index)"] = pd.DataFrame({
        "wetbulb_max": day(wb).max(), "wetbulb_mean": day(wb).mean(), "thi_max": day(thi).max(),
        "thi_mean": day(thi).mean(), "humid_hot_hours": day((t >= 30) & (rh >= 50)).sum()})
    g["Rain timing (rain hours, afternoon rain, rain the day before)"] = pd.DataFrame({
        "rain_hours": day(rain > 0.1).sum(), "rain_afternoon": day(rain.where((hr >= 12) & (hr <= 20))).sum(),
        "rain_yday": day(rain).sum().shift(1)})
    return {k: v.reindex(index) for k, v in g.items()}


def regional(index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    r = pd.read_csv(REGIONAL_CSV, parse_dates=["date"]).set_index("date").reindex(index)
    lag = r.shift(1)  # day d-1 only
    nb = lag[["haryana_energy_mu", "up_energy_mu", "punjab_energy_mu", "rajasthan_energy_mu"]]
    g = {}
    g["Northern Region and all-India demand, yesterday"] = pd.DataFrame({
        "nr_energy_lag1": lag["nr_energy_mu"], "nr_change_lag1": lag["nr_energy_mu"] / r["nr_energy_mu"].shift(2) - 1,
        "india_energy_lag1": lag["india_energy_mu"], "nr_peak_lag1": lag["nr_peak_mw"]})
    g["Neighbouring states' demand, yesterday (Haryana, UP, Punjab, Rajasthan)"] = nb.add_suffix("_lag1").assign(
        neighbours_change_lag1=nb.sum(axis=1, min_count=4) / r[nb.columns.str.replace("_lag1", "")].shift(2).sum(
            axis=1, min_count=4) - 1)
    return g


def calendar(index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    years = range(index.year.min() - 1, index.year.max() + 2)
    hol = holidays.India(years=years, subdiv="DL")
    by_name = lambda key: pd.to_datetime([d for d, n in hol.items() if key in n])
    near = lambda days, lo, hi: pd.Series(
        [any(lo <= (d - x).days <= hi for x in days) for d in index], index=index).astype(int)
    diwali, holi, dussehra = by_name("Diwali"), by_name("Holi"), by_name("Dussehra")
    g = {}
    g["Festival periods (Diwali week, Holi, Dussehra) and school vacations"] = pd.DataFrame({
        "diwali_week": near(diwali, -3, 3), "holi_window": near(holi, -1, 1), "dussehra_window": near(dussehra, -1, 1),
        "summer_vacation": ((index.month == 5) & (index.day >= 11) | (index.month == 6)).astype(int),
        "winter_vacation": (((index.month == 12) & (index.day >= 25)) | ((index.month == 1) & (index.day <= 10))).astype(int)},
        index=index)
    # Day length (hours of daylight): lighting load and the timing of the evening peak.
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + index.dayofyear) / 365)
    g["Day length"] = pd.DataFrame({"day_length_h": 24 / np.pi * np.arccos(-np.tan(np.deg2rad(LAT)) * np.tan(decl))},
                                   index=index)
    g["COVID lockdowns (Delhi, 2020 and 2021)"] = pd.DataFrame({"lockdown": (
        ((index >= "2020-03-23") & (index <= "2020-05-31")) | ((index >= "2021-04-19") & (index <= "2021-06-06"))
    ).astype(int)}, index=index)
    return g


def candidates(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {**hourly_weather(df.index), **regional(df.index), **calendar(df.index)}


def run(df, X, y, extra: pd.DataFrame | None) -> pd.Series:
    Xe = X if extra is None else X.join(extra.reindex(X.index))
    out = []
    for year in [TEST_YEARS[0] - 2, TEST_YEARS[0] - 1] + TEST_YEARS:
        tr, te = year_split(Xe.index, year)
        m = lgb.LGBMRegressor(**PARAMS).fit(Xe[tr], (y - Xe["lag_1d"])[tr])
        out.append(pd.Series(m.predict(Xe[te]) + Xe.loc[te, "lag_1d"].to_numpy(), index=Xe.index[te]))
    raw = pd.concat(out)
    return postprocess(df["energy_mu"], raw)["pred"]


def main():
    df = load_dev()
    X, y = _xy(df, f"{TEST_YEARS[0] - 7}-01-01")
    a = df["energy_mu"]
    days = X.index[(X.index >= f"{TEST_YEARS[0]}-01-01")]
    score = lambda p: np.abs(p[days] - a[days]) / a[days] * 100
    base = score(run(df, X, y, None))
    cands = candidates(df)
    rows = []
    for name, extra in cands.items():
        ape = score(run(df, X, y, extra))
        stat, p = dm_test(base.to_numpy(), ape.to_numpy())
        by_year = (ape.groupby(ape.index.year).mean() - base.groupby(base.index.year).mean())
        rows.append({"group": name, "columns": list(extra.columns), "mape": float(ape.mean()),
                     "delta_pp": float(ape.mean() - base.mean()), "dm": stat, "p": p,
                     "years_better": int((by_year < 0).sum()), "summer_delta_pp": float(
                         ape[ape.index.month.isin([4, 5, 6, 7, 8, 9])].mean() - base[base.index.month.isin([4, 5, 6, 7, 8, 9])].mean())})
        print(f"{name}: {rows[-1]['mape']:.3f}% ({rows[-1]['delta_pp']:+.3f} pp, p={p:.3g})")
    # Related groups together (fixed in advance, not chosen from the results above).
    names = list(cands)
    combos = {"All regional demand (Northern Region, all-India, neighbours)": names[3:5],
              "All new weather variables (heat shape, humid heat, rain timing)": names[0:3],
              "Every candidate together": names}
    combo_rows = []
    for name, groups in combos.items():
        ape = score(run(df, X, y, pd.concat([cands[g] for g in groups], axis=1)))
        stat, p = dm_test(base.to_numpy(), ape.to_numpy())
        combo_rows.append({"group": name, "mape": float(ape.mean()), "delta_pp": float(ape.mean() - base.mean()),
                           "dm": stat, "p": p})
        print(combo_rows[-1])
    # Forward selection over the groups that helped on their own.
    helpful = sorted([r for r in rows if r["delta_pp"] < 0 and r["p"] < 0.05], key=lambda r: r["delta_pp"])
    chosen, cur, steps = [], base, []
    for r in helpful:
        extra = pd.concat([cands[g] for g in chosen + [r["group"]]], axis=1)
        ape = score(run(df, X, y, extra))
        stat, p = dm_test(cur.to_numpy(), ape.to_numpy())
        keep = ape.mean() < cur.mean() and p < 0.05
        steps.append({"group": r["group"], "mape": float(ape.mean()), "delta_pp": float(ape.mean() - cur.mean()),
                      "dm": stat, "p": p, "kept": bool(keep)})
        if keep:
            chosen.append(r["group"])
            cur = ape
    res = {"days": len(days), "base_mape": float(base.mean()), "candidates": rows, "combined": combo_rows, "forward": steps, "chosen": chosen,
           "final_mape": float(cur.mean()),
           "final_by_year": {int(k): float(v) for k, v in cur.groupby(cur.index.year).mean().items()},
           "base_by_year": {int(k): float(v) for k, v in base.groupby(base.index.year).mean().items()}}
    if chosen:
        stat, p = dm_test(base.to_numpy(), cur.to_numpy())
        res["final_vs_base"] = {"dm": stat, "p": p}

    L = ["# New input variables, tested on 2017–2025 (development years only)", "",
         f"{len(days)} days. Each group is added to the current model on its own; same protocol as every other paper "
         f"table (train on the 5 years before each test year, day-ahead, bias correction). Current model: "
         f"**{base.mean():.2f}%** MAPE. Written by `python -m research.variables`; 2026 is not used.", "",
         "## Each group on its own", "",
         "| Variable group | MAPE | Change | Summer (Apr–Sep) change | Years better (of 9) | DM vs current (p) |",
         "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["delta_pp"]):
        L.append(f"| {r['group']} | {r['mape']:.2f}% | {r['delta_pp']:+.3f} pp | {r['summer_delta_pp']:+.3f} pp | "
                 f"{r['years_better']} | {r['dm']:+.2f} ({r['p']:.3g}) |")
    L += ["", "Positive DM: the variable group lowers the error. Change in percentage points of MAPE.", "",
          "## Related groups together", "", "| Groups | MAPE | Change | DM vs current (p) |", "|---|---|---|---|"]
    for r in combo_rows:
        L.append(f"| {r['group']} | {r['mape']:.2f}% | {r['delta_pp']:+.3f} pp | {r['dm']:+.2f} ({r['p']:.3g}) |")
    L += ["",
          "## Forward selection (groups that helped on their own, best first)", "",
          "| Step: add | MAPE | Change vs previous step | DM (p) | Kept |", "|---|---|---|---|---|"]
    for s in steps:
        L.append(f"| {s['group']} | {s['mape']:.2f}% | {s['delta_pp']:+.3f} pp | {s['dm']:+.2f} ({s['p']:.3g}) | "
                 f"{'yes' if s['kept'] else 'no'} |")
    if not steps:
        L.append("| (no group helped on its own) | | | | |")
    L += ["", f"**Result:** {res['final_mape']:.2f}% with {', '.join(chosen) if chosen else 'no new group'}"
          + (f" (DM vs current {res['final_vs_base']['dm']:+.2f}, p={res['final_vs_base']['p']:.3g})." if chosen else "."),
          "", "| Year | " + " | ".join(map(str, TEST_YEARS)) + " |", "|---|" + "---|" * len(TEST_YEARS),
          "| Current | " + " | ".join(f"{res['base_by_year'][y]:.2f}" for y in TEST_YEARS) + " |",
          "| With chosen groups | " + " | ".join(f"{res['final_by_year'][y]:.2f}" for y in TEST_YEARS) + " |", "",
          "These groups were chosen on the same 2017–2025 days they are scored on, so the gain is slightly optimistic. "
          "The clean check is the live ex-ante log once the model uses them."]
    (OUT / "variables.md").write_text("\n".join(L) + "\n")
    (OUT / "variables.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
