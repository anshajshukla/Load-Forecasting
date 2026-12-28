# New input variables, tested on 2017–2025 (development years only)

3283 days. Each group is added to the current model on its own; same protocol as every other paper table (train on the 5 years before each test year, day-ahead, bias correction). Current model: **2.60%** MAPE. Written by `python -m research.variables`; 2026 is not used.

## Each group on its own

| Variable group | MAPE | Change | Summer (Apr–Sep) change | Years better (of 9) | DM vs current (p) |
|---|---|---|---|---|---|
| Neighbouring states' demand, yesterday (Haryana, UP, Punjab, Rajasthan) | 2.58% | -0.020 pp | -0.048 pp | 7 | +1.88 (0.0599) |
| Northern Region and all-India demand, yesterday | 2.58% | -0.018 pp | -0.048 pp | 6 | +1.79 (0.0731) |
| Heat shape (cooling degree hours, hours above 35 °C, afternoon and night temperature) | 2.59% | -0.010 pp | -0.011 pp | 6 | +1.40 (0.16) |
| Humid heat (wet-bulb temperature, discomfort index) | 2.59% | -0.010 pp | -0.012 pp | 6 | +1.25 (0.212) |
| Day length | 2.60% | -0.002 pp | -0.000 pp | 4 | +0.34 (0.731) |
| COVID lockdowns (Delhi, 2020 and 2021) | 2.60% | +0.001 pp | +0.006 pp | 2 | -0.34 (0.73) |
| Rain timing (rain hours, afternoon rain, rain the day before) | 2.61% | +0.007 pp | -0.006 pp | 3 | -1.03 (0.304) |
| Festival periods (Diwali week, Holi, Dussehra) and school vacations | 2.61% | +0.011 pp | +0.019 pp | 1 | -1.78 (0.0755) |

Positive DM: the variable group lowers the error. Change in percentage points of MAPE.

## Related groups together

| Groups | MAPE | Change | DM vs current (p) |
|---|---|---|---|
| All regional demand (Northern Region, all-India, neighbours) | 2.58% | -0.024 pp | +2.07 (0.0389) |
| All new weather variables (heat shape, humid heat, rain timing) | 2.58% | -0.017 pp | +1.57 (0.116) |
| Every candidate together | 2.56% | -0.044 pp | +3.25 (0.00118) |

## Forward selection (groups that helped on their own, best first)

| Step: add | MAPE | Change vs previous step | DM (p) | Kept |
|---|---|---|---|---|
| (no group helped on its own) | | | | |

**Result:** 2.60% with no new group.

| Year | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| Current | 2.61 | 2.49 | 2.43 | 3.14 | 2.94 | 2.48 | 2.48 | 2.37 | 2.45 |
| With chosen groups | 2.61 | 2.49 | 2.43 | 3.14 | 2.94 | 2.48 | 2.48 | 2.37 | 2.45 |

These groups were chosen on the same 2017–2025 days they are scored on, so the gain is slightly optimistic. The clean check is the live ex-ante log once the model uses them.
