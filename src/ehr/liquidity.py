"""Liquidity risk of an energy trading book: margin cash flows, Liquidity-at-Risk, stress and survival days.

The book (all sizes assumed) buys the output of wind and solar plants at fixed prices (bilateral, no margin) and tolls a gas plant. It sells the
expected power forward and buys the gas and allowances of the plant. Part of the hedge is held on an exchange (daily variation margin and initial margin),
part bilaterally under a credit support annex (CSA) that calls collateral only above a threshold.

Sign: positive cash is received, negative cash is paid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .risk import LAMBDA

K = 12  # hedges are built over the twelve months before delivery
FACTORS = [f"power_m{k}" for k in range(1, K + 1)] + ["gas", "eua"]


@dataclass(frozen=True)
class Book:
    wind_mw: float = 200.0
    solar_mw: float = 150.0
    plant_mw: float = 200.0
    plant_load: float = 0.5
    heat_rate: float = 1.82
    emission: float = 0.365
    hedge_ratio: float = 0.8
    exchange_share: float = 0.7
    csa_threshold: float = 15e6
    reserve: float = 150e6
    im_floor: float = 0.05
    # assumed monthly capacity factors (January to December) and values of a unit relative to the baseload price
    wind_cf: tuple = field(default=(.33, .33, .28, .22, .18, .16, .16, .15, .19, .26, .28, .33))
    solar_cf: tuple = field(default=(.03, .06, .10, .15, .17, .18, .18, .16, .12, .07, .03, .02))
    wind_value: float = 0.88
    solar_value: float = 0.70


def hours(m: pd.Period) -> int:
    return m.days_in_month * 24


def volumes(b: Book, months: pd.PeriodIndex) -> pd.DataFrame:
    """Expected energy per delivery month in MWh and the full hedge of each commodity (sold negative)."""
    h = np.array([hours(m) for m in months], float)
    i = np.array([m.month - 1 for m in months])
    wind, solar = b.wind_mw * h * np.array(b.wind_cf)[i], b.solar_mw * h * np.array(b.solar_cf)[i]
    plant = b.plant_mw * h * b.plant_load
    return pd.DataFrame({"wind": wind, "solar": solar, "plant": plant, "hedge_power": -(b.hedge_ratio * (wind + solar) + plant),
                         "hedge_gas": plant * b.heat_rate, "hedge_eua": plant * b.emission}, index=months)


def marks(fwd: pd.DataFrame, spot: pd.Series, ttf: pd.Series, eua: pd.Series) -> dict[str, pd.DataFrame]:
    """Settlement price of every monthly contract on every business day.

    Power: forward before delivery, in the delivery month the realised spot so far and the last forward for the rest, afterwards the realised mean.
    Gas: TTF front price for all months (flat curve), frozen when delivery starts. Allowances: spot, frozen at the end of the delivery month."""
    days, months = fwd.index, pd.PeriodIndex(fwd.columns, freq="M")
    p, dm = fwd.to_numpy(float).copy(), days.to_period("M")
    g = np.repeat(ttf.reindex(days).to_numpy(float)[:, None], len(months), 1)
    e = np.repeat(eua.reindex(days).to_numpy(float)[:, None], len(months), 1)
    for j, m in enumerate(months):
        inside, after, before = np.where(dm == m)[0], np.where(dm > m)[0], np.where(dm < m)[0]
        if len(before) == 0:
            p[:, j] = g[:, j] = e[:, j] = np.nan
            continue
        last = p[before[-1], j]
        s = spot[(spot.index >= m.start_time) & (spot.index <= m.end_time)]
        for t in inside:
            done = s[s.index <= days[t]]
            p[t, j] = (done.sum() + last * (m.days_in_month - len(done))) / m.days_in_month
        if len(after):
            p[after, j] = s.mean()
        g[np.r_[inside, after], j] = g[before[-1], j]
        if len(after) and len(inside):
            e[after, j] = e[inside[-1], j]
    return {k: pd.DataFrame(v, index=days, columns=months) for k, v in (("power", p), ("gas", g), ("eua", e))}


def positions(b: Book, days: pd.DatetimeIndex, months: pd.PeriodIndex) -> dict[str, pd.DataFrame]:
    """Hedge at the close of each day: one twelfth on the first business day of each of the twelve months before delivery."""
    v = volumes(b, months)
    ahead = (months.year.to_numpy()[None, :] * 12 + months.month.to_numpy()[None, :]) - (days.year.to_numpy()[:, None] * 12 + days.month.to_numpy()[:, None])
    share = np.clip((K + 1 - ahead) / K, 0, 1)
    started = ahead[0] <= K     # contracts already running on the first day are entered then
    share = np.where(started[None, :] & (ahead <= 0), 1.0, share)
    return {c: pd.DataFrame(share * v[f"hedge_{c}"].to_numpy()[None, :], index=days, columns=months) for c in ("power", "gas", "eua")}


def variation(pos: dict, mk: dict) -> pd.DataFrame:
    """Daily value change of the hedge per commodity: the position of yesterday times the change of the settlement price."""
    return pd.DataFrame({c: (pos[c].shift(1) * mk[c].diff()).sum(axis=1, min_count=0) for c in pos})


def final_pnl(pos: dict, mk: dict) -> pd.Series:
    """P&L from trades: volume times (last settlement price minus trade price). Independent of the daily path."""
    out = {}
    for c in pos:
        trade = pos[c].diff()
        trade.iloc[0] = pos[c].iloc[0]
        out[c] = float((trade * (mk[c].iloc[-1] - mk[c])).sum().sum())
    return pd.Series(out)


def factor_moves(mk: dict) -> pd.DataFrame:
    """Daily moves by distance to delivery: the same contract today and yesterday, so rolling causes no jump. Gas is the front-month series."""
    p, days = mk["power"], mk["power"].index
    d = p.diff().to_numpy()
    col = {m: j for j, m in enumerate(p.columns)}
    out = np.full((len(days), K + 2), np.nan)
    for t, m in enumerate(days.to_period("M")):
        for k in range(1, K + 1):
            out[t, k - 1] = d[t, col[m + k]] if m + k in col else np.nan
        out[t, K] = mk["gas"].iloc[t, col[m + 1]] - mk["gas"].iloc[t - 1, col[m + 1]] if t else np.nan
        out[t, K + 1] = mk["eua"].iloc[t, col[m + 1]] - mk["eua"].iloc[t - 1, col[m + 1]] if t else np.nan
    return pd.DataFrame(out, index=days, columns=FACTORS)


def exposure(pos: dict) -> pd.DataFrame:
    """Open hedge in the risk factors at the close of each day (months still ahead of delivery; allowances also for the month in delivery)."""
    days = pos["power"].index
    col = {m: j for j, m in enumerate(pos["power"].columns)}
    w = {c: pos[c].to_numpy() for c in pos}
    out = np.zeros((len(days), K + 2))
    for t, m in enumerate(days.to_period("M")):
        j = [col[m + k] for k in range(1, K + 1) if m + k in col]
        out[t, :len(j)] = w["power"][t, j]
        out[t, K] = w["gas"][t, j].sum()
        out[t, K + 1] = w["eua"][t, j].sum() + (w["eua"][t, col[m]] if m in col else 0)
    return pd.DataFrame(out, index=days, columns=FACTORS)


def ewma_vol(x: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """Volatility forecast for each element from the elements before it, and one more for the next day."""
    v = np.empty(len(x) + 1)
    v[0] = x[:20].var()
    for i, y in enumerate(x):
        v[i + 1] = lam * v[i] + (1 - lam) * y * y
    return np.sqrt(np.maximum(v, 1e-12))


def simulated(hist: np.ndarray, horizon: int, method: str, n: int = 4000, seed: int = 0) -> np.ndarray:
    """Value changes of the present book over the horizon from the daily history of the same book.

    hs: overlapping sums of past days. fhs: past days divided by their volatility forecast, drawn at random and scaled with the present forecast,
    which is updated along each path."""
    if method == "hs":
        c = np.r_[0, np.cumsum(hist)]
        return c[horizon:] - c[:-horizon]
    vol = ewma_vol(hist)
    z = hist / vol[:-1]
    if horizon == 1:
        return z * vol[-1]
    draw = np.random.default_rng(seed).choice(z, size=(n, horizon))
    v, total = np.full(n, vol[-1] ** 2), np.zeros(n)
    for h in range(horizon):
        x = draw[:, h] * np.sqrt(v)
        total += x
        v = LAMBDA * v + (1 - LAMBDA) * x * x
    return total


def posted(value: np.ndarray | float, threshold: float) -> np.ndarray:
    """Collateral posted (positive) or held (negative) under the CSA for a hedge value."""
    v = np.asarray(value, float)
    return np.maximum(-v - threshold, 0) - np.maximum(v - threshold, 0)


def margin_cash(change: np.ndarray, value: float, b: Book, threshold: float | None = None) -> np.ndarray:
    """Cash from variation margin and collateral when the whole hedge changes its value; value is the open value of the whole hedge before."""
    th = b.csa_threshold if threshold is None else threshold
    o = 1 - b.exchange_share
    return b.exchange_share * change - (posted(o * (value + change), th) - posted(o * value, th))


def initial_margin(hist: np.ndarray, notional: float, b: Book, cap: float = 2.0) -> float:
    """Assumed rule: 99% two-day loss of the exchange part by filtered historical simulation, not less than a share of the notional.

    Past days are rescaled by the ratio of present to past volatility, at most by the factor cap. Without the cap a sudden shock would be
    divided by the calm volatility before it and multiplied by the volatility it caused itself. No exchange parameter is used."""
    vol = ewma_vol(hist)
    x = hist * np.minimum(vol[-1] / vol[:-1], cap)
    return b.exchange_share * max(-float(np.quantile(x[1:] + x[:-1], 0.01)), b.im_floor * notional)


def survival(cash: np.ndarray, reserve: float) -> int | None:
    """First day on which the cumulated outflow exceeds the reserve; None when it never does."""
    i = np.where(reserve + np.cumsum(cash) < 0)[0]
    return int(i[0]) + 1 if len(i) else None
