"""Modelled German baseload forwards of every delivery month up to 24 months ahead, on every business day.

Same rule as curves.daily_forward_series: parameters of the month's cached fit, spot up to the day before, fuel closes of the day.
Output: data/cache/month_forwards.parquet (days x delivery months)."""
from __future__ import annotations

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ehr import curves, data

CACHE = data.ROOT / "data" / "cache"


def part(days: list[pd.Timestamp]) -> pd.DataFrame:
    cache = pickle.loads((CACHE / "curves.pkl").read_bytes())
    logp = np.log(data.daily_base(data.smard_series("price")).clip(lower=curves.FLOOR))
    fc = curves.fuel_cost(*curves._fuels(), pd.bdate_range("2020-02-01", "2025-12-31"))
    keys, rows = sorted(cache), {}
    for d in days:
        m = cache[max(x for x in keys if x <= d)]
        hist = logp[(logp.index < d) & (logp.index >= d - pd.Timedelta(365 * 3, unit="D"))]
        _, st, _ = curves.kalman(hist.to_numpy() - curves.seasonal_value(m.beta, hist.index), m.params)
        gap = (d - hist.index[-1]).days
        anchor = None if m.anchor is None else curves.FuelAnchor(m.anchor.alpha, m.anchor.b, m.anchor.kappa_m, float(fc[d]))
        cm = curves.CurveModel(asof=d, params=m.params, beta=m.beta, state=np.array([st[-1, 0] * np.exp(-m.params.kappa * gap), st[-1, 1]]),
                               shape=m.shape, anchor=anchor)
        first = d + pd.offsets.MonthBegin(1)
        f = pd.Series(np.asarray(cm.daily_forward(pd.date_range(first, first + pd.offsets.MonthEnd(24)))), index=pd.date_range(first, first + pd.offsets.MonthEnd(24)))
        rows[d] = f.groupby(f.index.to_period("M")).mean()
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    first = min(pickle.loads((CACHE / "curves.pkl").read_bytes()))
    days = [d for d in pd.bdate_range("2020-02-01", "2025-12-31") if d >= first]
    if len(sys.argv) > 1:
        days = days[-int(sys.argv[1]):]
    with ProcessPoolExecutor(3) as ex:
        out = pd.concat(ex.map(part, [days[i:i + 100] for i in range(0, len(days), 100)])).sort_index()
    out = out[sorted(out.columns)]
    out.columns = [str(c) for c in out.columns]
    if len(sys.argv) == 1:
        out.to_parquet(CACHE / "month_forwards.parquet")
    fw = pd.read_parquet(CACHE / "daily_forwards.parquet")
    m1 = pd.Series({d: out.loc[d, str((d + pd.offsets.MonthBegin(1)).to_period("M"))] for d in out.index})
    print(out.shape, "largest difference to the published front-month series:", float((m1 - fw.power_m1).abs().max()))
