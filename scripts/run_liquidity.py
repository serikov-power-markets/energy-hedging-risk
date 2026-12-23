"""Liquidity risk report of an assumed trading book, 2021 to 2025. Usage: run_liquidity.py report|backtest|stress|cfar

report: daily margin and delivery cash, initial margin, Liquidity-at-Risk; backtest: Kupiec and Christoffersen tests of the LaR;
stress: scenarios with survival days and limits; cfar: twelve-month Cash-Flow-at-Risk."""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehr import data, risk
from ehr import liquidity as L

RES, WINDOW = data.ROOT / "results", 250
B = L.Book()
DATES = {"August 2022": "2022-07-29", "end of 2025": "2025-12-30"}
YELLOW, RED = 0.5, 0.8        # assumed limits: share of the reserve used by the twenty-day stress


def world():
    fwd = pd.read_parquet(data.ROOT / "data/cache/month_forwards.parquet")
    days = fwd.index
    spot = data.daily_base(data.smard_series("price"))
    spot.index = pd.DatetimeIndex(spot.index).tz_localize(None).normalize()
    mk = L.marks(fwd, spot, data.ttf_daily().reindex(days, method="ffill"), data.eua_daily().reindex(days, method="ffill"))
    months = mk["power"].columns
    pos = L.positions(B, days, months)
    x, w = L.factor_moves(mk), L.exposure(pos)
    assert abs(L.variation(pos, mk).sum() - L.final_pnl(pos, mk)).max() < 1e-6 * 100
    # value of the hedge that is not yet settled: contracts up to the month in delivery
    pnl = sum((pos[c].shift(1) * mk[c].diff()).fillna(0).cumsum() for c in pos)
    opened = np.array([[m >= d for m in months] for d in days.to_period("M")])
    value = (pnl.where(opened, 0)).sum(axis=1)
    return days, months, spot, mk, pos, x, w, value


def notional(w: np.ndarray, level: np.ndarray) -> float:
    """Largest of the three commodities: power against gas and allowances is a spread position."""
    return float(max(abs(w[:12] @ level[:12]), abs(w[12] * level[12]), abs(w[13] * level[13])))


def levels(mk, t, months) -> np.ndarray:
    m, col = mk["power"].index[t].to_period("M"), {q: j for j, q in enumerate(months)}
    return np.r_[[mk["power"].iloc[t, col[m + k]] for k in range(1, 13)], mk["gas"].iloc[t, col[m + 1]], mk["eua"].iloc[t, col[m + 1]]]


def delivery_cash(days, months, spot, mk) -> pd.DataFrame:
    """Physical side: spot sales on the next business day; plants, gas and allowances paid on the 20th of the next month."""
    v = L.volumes(B, months)
    price = {}
    for y in sorted(set(months.year)):
        d = days[days >= f"{y - 1}-01-01"][0] if (days >= f"{y - 1}-01-01").any() else None
        cols = [m for m in months if m.year == y]
        if d is None or mk["power"].loc[d, cols].isna().any():
            continue
        price[y] = {s: float((mk["power"].loc[d, cols] * v.loc[cols, s]).sum() / v.loc[cols, s].sum()) * getattr(B, f"{s}_value") for s in ("wind", "solar")}
    out = pd.DataFrame(0.0, index=days, columns=["spot_sales", "ppa_payments", "fuel"])
    for m in months:
        if m < days[0].to_period("M") + 1 or m > days[-1].to_period("M"):
            continue
        s = spot[(spot.index >= m.start_time) & (spot.index <= m.end_time)]
        q = v.loc[m]
        sold = s / m.days_in_month * (q.wind * B.wind_value + q.solar * B.solar_value + q.plant)
        i = days.searchsorted(sold.index, side="right")
        np.add.at(out["spot_sales"].to_numpy(), i[i < len(days)], sold.to_numpy()[i < len(days)])
        pay = days.searchsorted((m + 1).start_time + pd.Timedelta(19, unit="D"))
        if pay < len(days):
            out.iloc[pay, 1] -= q.wind * price[m.year]["wind"] + q.solar * price[m.year]["solar"]
            out.iloc[pay, 2] -= q.hedge_gas * mk["gas"][m].iloc[pay] + q.hedge_eua * mk["eua"][m].iloc[pay]
    return out, price


def report(w0):
    days, months, spot, mk, pos, x, w, value = w0
    X, W, V = x.to_numpy(), w.to_numpy(), value.to_numpy()
    vm = L.variation(pos, mk)
    phys, price = delivery_cash(days, months, spot, mk)
    otc = 1 - B.exchange_share
    post = L.posted(otc * V, B.csa_threshold)
    rows = []
    for t in range(WINDOW, len(days)):
        h = X[t - WINDOW + 1:t + 1] @ W[t]
        r = {"date": days[t], "initial_margin": L.initial_margin(h, notional(W[t], levels(mk, t, months)), B)}
        for n, a in ((1, .99), (5, .99), (20, .99)):
            r[f"lar_{n}d"] = -float(np.quantile(L.margin_cash(L.simulated(h, n, "fhs"), V[t], B), 1 - a))
        rows.append(r)
    r = pd.DataFrame(rows).set_index("date")
    # settlement on the next business day
    r["variation_margin"] = (B.exchange_share * vm.sum(axis=1)).shift(1)
    r["csa_collateral"] = -pd.Series(post, index=days).diff().shift(1)
    r["initial_margin_cash"] = -r.initial_margin.diff().shift(1).fillna(0)
    # the bilateral part of a contract is paid on the 20th after its delivery month
    otc_cash, per = pd.Series(0.0, index=days), sum((pos[c].shift(1) * mk[c].diff()).fillna(0).sum() for c in pos)
    for m in months:
        i = days.searchsorted((m + 1).start_time + pd.Timedelta(19, unit="D"))
        if days[0].to_period("M") < m and i < len(days):
            otc_cash.iloc[i] += otc * per[m]
    r["bilateral_settlement"] = otc_cash
    r = r.join(phys)
    r["net_cash"] = r[["variation_margin", "csa_collateral", "initial_margin_cash", "bilateral_settlement", "spot_sales", "ppa_payments", "fuel"]].sum(axis=1)
    r["hedge_value"] = value
    r.to_csv(RES / "liquidity_daily.csv", float_format="%.0f")
    t = len(days) - 2
    v = L.volumes(B, months)
    tab = pd.DataFrame({"expected_wind_mwh": v.wind, "expected_solar_mwh": v.solar, "plant_mwh": v.plant,
                        **{f"hedge_{c}": pos[c].iloc[t] for c in pos}, "mark_power": mk["power"].iloc[t]}).loc[months > days[t].to_period("M")]
    tab.round(1).to_csv(RES / "liquidity_positions.csv", index_label="delivery")
    m = r[["variation_margin", "csa_collateral", "initial_margin_cash"]].sum(axis=1)
    out = {"from": str(r.index[0].date()), "to": str(r.index[-1].date()), "ppa_price": {str(k): {a: round(b, 1) for a, b in p.items()} for k, p in price.items()}}
    for n in (1, 5, 20):
        s = m.rolling(n).sum()
        out[f"largest_outflow_{n}d_eur_m"] = round(-s.min() / 1e6, 1); out[f"largest_outflow_{n}d_ends"] = str(s.idxmin().date())
    out["initial_margin_max_eur_m"] = round(r.initial_margin.max() / 1e6, 1); out["initial_margin_max_on"] = str(r.initial_margin.idxmax().date())
    out["initial_margin_median_2021H1_eur_m"] = round(r.initial_margin["2021-01":"2021-06"].median() / 1e6, 1)
    out["initial_margin_last_eur_m"] = round(r.initial_margin.iloc[-1] / 1e6, 1)
    c = m.cumsum(); dd = c - c.cummax()
    out["largest_drawdown_margin_eur_m"] = round(-dd.min() / 1e6, 1); out["largest_drawdown_margin_on"] = str(dd.idxmin().date())
    c = r.net_cash.cumsum(); dd = c - c.cummax()
    out["largest_drawdown_all_cash_eur_m"] = round(-dd.min() / 1e6, 1); out["largest_drawdown_all_cash_on"] = str(dd.idxmin().date())
    for y, g in r.groupby(r.index.year):
        out[f"year_{y}"] = {k: round(g[k].sum() / 1e6, 1) for k in ("variation_margin", "csa_collateral", "initial_margin_cash", "bilateral_settlement", "spot_sales", "ppa_payments", "fuel", "net_cash")}
    (RES / "liquidity_summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True, constrained_layout=True)
    ax[0].plot(m.cumsum() / 1e6, color="#c8553d", lw=1.4, label="margins and collateral")
    ax[0].plot(r.net_cash.cumsum() / 1e6, color="#2e6f95", lw=1.4, label="all cash, delivery included")
    ax[0].axhline(0, color="#888", lw=.6); ax[0].set_ylabel("cumulated cash, EUR m"); ax[0].legend(frameon=False)
    ax[1].plot(r.lar_20d / 1e6, color="#c8553d", lw=1.2, label="Liquidity-at-Risk, 20 days, 99%")
    ax[1].plot(r.lar_1d / 1e6, color="#e0a458", lw=1.0, label="Liquidity-at-Risk, 1 day, 99%")
    ax[1].plot(r.initial_margin / 1e6, color="#2e6f95", lw=1.2, label="initial margin (assumed rule)")
    ax[1].axhline(B.reserve / 1e6, color="#888", lw=.8, ls="--"); ax[1].text(r.index[-1], B.reserve / 1e6, "reserve ", ha="right", va="bottom", fontsize=8)
    ax[1].set_ylabel("EUR m"); ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(data.ROOT / "figures/liquidity.png", dpi=160)


def backtest(w0):
    days, months, spot, mk, pos, x, w, value = w0
    X, W, V = x.to_numpy(), w.to_numpy(), value.to_numpy()
    P = {c: pos[c].to_numpy() for c in pos}; M = {c: mk[c].to_numpy() for c in mk}
    dm = days.to_period("M")
    ahead = np.array([[m > d for m in months] for d in dm]); eua_open = np.array([[m >= d for m in months] for d in dm])
    rows, hits_all = [], []
    for n, levels_ in ((1, (.99, .95)), (5, (.99, .95)), (20, (.95,))):
        for method in ("hs", "fhs"):
            rec = []
            for t in range(WINDOW, len(days) - n, n):
                h = X[t - WINDOW + 1:t + 1] @ W[t]
                sim = L.margin_cash(L.simulated(h, n, method), V[t], B)
                ch = sum(np.nansum(np.where(ahead[t] if c != "eua" else eua_open[t], P[c][t] * (M[c][t + n] - M[c][t]), 0)) for c in P)
                rec.append((days[t], float(L.margin_cash(np.array([ch]), V[t], B)[0]), *[-float(np.quantile(sim, 1 - a)) for a in levels_]))
            d = pd.DataFrame(rec, columns=["date", "cash", *[f"lar_{a}" for a in levels_]])
            for a in levels_:
                hit = (d.cash < -d[f"lar_{a}"]).to_numpy()
                k = risk.kupiec(hit, a); c = risk.christoffersen(hit, a)
                rows.append({"horizon_days": n, "method": method, "level": a, "forecasts": k["n"], "violations": k["exceptions"], "expected": k["expected"],
                             "p_kupiec": k["p_pof"], "p_independence": c["p_ind"], "p_conditional": c["p_cc"], "mean_lar_eur_m": d[f"lar_{a}"].mean() / 1e6})
                hits_all.append(d[hit].assign(horizon_days=n, method=method, level=a, lar=lambda q, a=a: q[f"lar_{a}"])[["horizon_days", "method", "level", "date", "cash", "lar"]])
    r = pd.DataFrame(rows).round(4); r.to_csv(RES / "liquidity_backtest.csv", index=False)
    pd.concat(hits_all).round(0).to_csv(RES / "liquidity_violations.csv", index=False)
    print(r.to_string())


def stress(w0):
    days, months, spot, mk, pos, x, w, value = w0
    X, W, V = x.to_numpy(), w.to_numpy(), value.to_numpy()
    s0, s1 = days.get_loc(pd.Timestamp("2022-08-01")), days.get_loc(pd.Timestamp("2022-08-26"))
    replay = X[s0:s1 + 1]
    rel = np.array([X[t] / levels(mk, t - 1, months) for t in range(s0, s1 + 1)])
    rows = []
    for label, d in DATES.items():
        t = days.get_loc(pd.Timestamp(d)); lev = levels(mk, t, months)
        up = np.zeros((20, 14)); up[:5] = lev / 5; up[:, 13] = 0
        only = up.copy(); only[:, 12] = 0
        relative = lev * (np.cumprod(1 + rel, 0) - np.vstack([np.ones(14), np.cumprod(1 + rel, 0)[:-1]]))
        sc = {"August 2022 repeated, moves in EUR": (replay, 1, B.csa_threshold), "August 2022 repeated, moves in percent": (relative, 1, B.csa_threshold),
              "power and gas double in 5 days": (up, 1, B.csa_threshold), "power doubles, gas unchanged": (only, 1, B.csa_threshold),
              "power doubles, initial margin tripled": (only, 3, B.csa_threshold), "power doubles, CSA threshold lost": (only, 1, 0.0),
              "power doubles, margin tripled, threshold lost": (only, 3, 0.0)}
        hist0 = X[t - WINDOW + 1:t + 1]
        im0 = L.initial_margin(hist0 @ W[t], notional(W[t], lev), B)
        otc = 1 - B.exchange_share
        for name, (mv, mult, th) in sc.items():
            ch = np.cumsum(mv @ W[t]); lv = lev + np.cumsum(mv, 0)
            var = B.exchange_share * ch
            csa = -(L.posted(otc * (V[t] + ch), th) - L.posted(otc * V[t], B.csa_threshold))
            im = np.array([mult * L.initial_margin(np.vstack([hist0, mv[:i + 1]])[-WINDOW:] @ W[t], notional(W[t], lv[i]), B) for i in range(len(mv))])
            total = var + csa - (im - im0)
            use = -total.min() / B.reserve
            rows.append({"book_of": label, "scenario": name, "days": len(mv), "variation_margin": var[-1], "collateral": csa[-1], "initial_margin_before": im0, "initial_margin_after": im[-1],
                         "largest_need": -total.min(), "survival_days": L.survival(np.diff(np.r_[0, total]), B.reserve), "share_of_reserve": use,
                         "limit": "red" if use > RED else "yellow" if use > YELLOW else "green"})
    r = pd.DataFrame(rows); m = [c for c in r if c.startswith(("variation", "collateral", "initial", "largest"))]
    r[m] = (r[m] / 1e6).round(1); r.share_of_reserve = r.share_of_reserve.round(2); r.survival_days = r.survival_days.astype("Int64")
    r.to_csv(RES / "liquidity_stress.csv", index=False); print(r.drop(columns=["book_of", "days"]).to_string())


def cfar(w0, n=2000, block=5, seed=0):
    days, months, spot, mk, pos, x, w, value = w0
    t0 = days.get_loc(pd.Timestamp("2025-12-30"))
    lvl = np.array([levels(mk, t, months) for t in range(t0 - 500, t0)])
    logm = np.log1p(np.clip(x.to_numpy()[t0 - 499:t0 + 1] / lvl, -.9, None))
    logm -= logm.mean(0)
    fut = pd.bdate_range("2025-12-31", "2026-12-30")
    q = L.positions(B, pd.DatetimeIndex([days[t0]]).append(fut), months)
    v = L.volumes(B, months); col = {m: j for j, m in enumerate(months)}
    _, price = delivery_cash(days, months, spot, mk)
    g = np.random.default_rng(seed)
    start = g.integers(0, len(logm) - block + 1, size=(n, len(fut) // block + 1))
    idx = (start[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(fut)]
    P = np.repeat(np.nan_to_num(mk["power"].iloc[t0].to_numpy())[None, :], n, 0)
    G, E = np.full(n, mk["gas"].iloc[t0, col[pd.Period("2026-01")]]), np.full(n, mk["eua"].iloc[t0, col[pd.Period("2026-01")]])
    frozen, cash, path = {}, np.zeros(n), []
    otc = 1 - B.exchange_share
    contract = np.zeros((n, len(months)))
    V0 = float(value.iloc[t0]); held = L.posted(np.full(n, otc * V0), B.csa_threshold)
    contract[:, col[pd.Period("2026-01")]] = V0        # present open value is released by the end of the first month
    qp, qg, qe = (q[c].to_numpy() for c in ("power", "gas", "eua"))
    prev = days[t0].to_period("M")
    for i, d in enumerate(fut):
        m = d.to_period("M")
        if m != prev:
            frozen[m] = (P[:, col[m]].copy(), G.copy())
            pay = m - 1
            cash += otc * contract[:, :col[m]].sum(1)      # bilateral part of the delivered contracts
            if pay in frozen:      # month before: paid now; its power was sold during the month
                gp = frozen[pay][1]
                cash -= v.loc[pay, "wind"] * price[pay.year]["wind"] + v.loc[pay, "solar"] * price[pay.year]["solar"] + v.loc[pay, "hedge_gas"] * gp + v.loc[pay, "hedge_eua"] * E
            contract[:, :col[m]] = 0
            prev = m
        lm = logm[idx[:, i]]
        dV = np.zeros(n)
        for k in range(1, 13):
            j = col[m + k]
            dp = P[:, j] * np.expm1(lm[:, k - 1]); P[:, j] += dp
            c = qp[i, j] * dp; contract[:, j] += c; dV += c
        dg, de = G * np.expm1(lm[:, 12]), E * np.expm1(lm[:, 13]); G += dg; E += de
        jj = [col[m + k] for k in range(1, 13)]
        c = qg[i, jj].sum() * dg + (qe[i, jj].sum() + qe[i, col[m]]) * de
        contract[:, jj[0]] += c; dV += c
        cash += B.exchange_share * dV
        now = L.posted(otc * contract.sum(1), B.csa_threshold); cash -= now - held; held = now
        if m in frozen:
            nb = np.sum(fut.to_period("M") == m)
            cash += frozen[m][0] * (v.loc[m, "wind"] * B.wind_value + v.loc[m, "solar"] * B.solar_value + v.loc[m, "plant"]) / nb
        path.append(cash.copy())
    last = fut[-1].to_period("M")      # deliveries of the last month are paid in the next year: deducted here
    cash += otc * contract[:, col[last]] - (v.loc[last, "wind"] * price[last.year]["wind"] + v.loc[last, "solar"] * price[last.year]["solar"]
                                            + v.loc[last, "hedge_gas"] * frozen[last][1] + v.loc[last, "hedge_eua"] * E)
    path.append(cash.copy())
    A = np.array(path).T
    end, low = A[:, -1], A.min(1)
    out = {"paths": n, "expected_cash_12m_eur_m": end.mean() / 1e6, "p05_cash_12m_eur_m": np.quantile(end, .05) / 1e6, "cash_flow_at_risk_95_eur_m": (end.mean() - np.quantile(end, .05)) / 1e6,
           "lowest_point_median_eur_m": np.median(low) / 1e6, "lowest_point_p05_eur_m": np.quantile(low, .05) / 1e6, "lowest_point_p01_eur_m": np.quantile(low, .01) / 1e6,
           "share_of_paths_beyond_reserve": float((low < -B.reserve).mean())}
    out = {k: round(float(z), 3) for k, z in out.items()}
    (RES / "liquidity_cfar.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"report": report, "backtest": backtest, "stress": stress, "cfar": cfar}[sys.argv[1]](world())
