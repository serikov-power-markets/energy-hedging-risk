"""Margin reconciliation, daily liquidity report and exchange against bilateral hedging. Usage: run_liquidity_control.py [day]"""
import json
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

import run_liquidity as R
from ehr import data, margin_recon as M
from ehr import liquidity as L

RES, FUNDING = data.ROOT / "results", 0.05        # assumed cost of money kept ready, per year


def compare(w0):
    """Same hedge with 0 to 100% on the exchange: cash needs and the bilateral mark-up at which both cost the same."""
    days, months, spot, mk, pos, x, w, value = w0
    X, W, V, vm = x.to_numpy(), w.to_numpy(), value.to_numpy(), L.variation(pos, mk).sum(axis=1)
    sold = {c: pos[c].diff().abs().sum(axis=1) for c in pos}; rows = []
    for share in (0.0, .35, .7, 1.0):
        b = L.Book(exchange_share=share); im, lar = [], []
        for t in range(R.WINDOW, len(days), 5):
            h = X[t - R.WINDOW + 1:t + 1] @ W[t]
            im.append(L.initial_margin(h, R.notional(W[t], R.levels(mk, t, months)), b))
            lar.append(max(-float(np.quantile(L.margin_cash(L.simulated(h, 20, "fhs"), V[t], b), .01)), 0))
        held = L.posted((1 - share) * V, b.csa_threshold)
        cash = (share * vm - pd.Series(held, index=days).diff().fillna(0)).iloc[R.WINDOW:].cumsum()
        im, lar = np.array(im), np.array(lar); years = (days[-1] - days[R.WINDOW]).days / 365.25
        rows.append({"exchange_share": share, "largest_drawdown_eur_m": -(cash - cash.cummax()).min() / 1e6, "mean_initial_margin_eur_m": im.mean() / 1e6, "mean_lar_20d_eur_m": lar.mean() / 1e6, "max_lar_20d_eur_m": lar.max() / 1e6,
                     "cost_of_liquidity_eur_m_per_year": FUNDING * (im + lar).mean() / 1e6, "power_sold_twh_per_year": sold["power"].iloc[R.WINDOW:].sum() / years / 1e6,
                     "largest_uncollateralised_claim_eur_m": (np.maximum((1 - share) * V, 0) + np.minimum(held, 0))[R.WINDOW:].max() / 1e6})
    t = pd.DataFrame(rows); base = t.cost_of_liquidity_eur_m_per_year[0]
    t["break_even_markup_eur_mwh"] = (t.cost_of_liquidity_eur_m_per_year - base) / (t.exchange_share * t.power_sold_twh_per_year).replace(0, np.nan)
    t.round(3).to_csv(RES / "liquidity_exchange_or_bilateral.csv", index=False); print(t.round(2).T.to_string())


def recon(w0):
    days, months, spot, mk, pos, *_ = w0
    own = M.book(pos, mk, days[(days >= "2025-11-03") & (days <= "2025-12-30")], R.B.exchange_share)
    clean = own.copy(); clean["price"] = clean.price.round(2)
    print("rows", len(own), "breaks without errors", len(M.reconcile(own, clean)))
    own, st, err = M.damage(own); br = M.reconcile(own, st); m = M.marked(err, br)
    m.to_csv(RES / "liquidity_reconciliation.csv", index=False, float_format="%.0f"); br.to_csv(RES / "liquidity_breaks.csv", index=False, float_format="%.4f")
    known = set(zip(err.day, err.commodity, err.delivery))
    print(m.groupby("error", sort=False).found.agg(["sum", "count"]).to_string()); print("breaks", len(br), "of these not at a planted place", sum((a, b, c) not in known for a, b, c in zip(br.day, br.commodity, br.delivery)))
    return br


def daily(w0, br, day):
    """One page for a day: cash today, cash due tomorrow, Liquidity-at-Risk, limits, stress and open breaks."""
    d = pd.read_csv(RES / "liquidity_daily.csv", index_col="date", parse_dates=True); d = d.loc[:day]
    r, before = d.iloc[-1], d.iloc[-2]; s = pd.read_csv(RES / "liquidity_stress.csv"); s = s[s.book_of == ("August 2022" if day < "2024" else "end of 2025")]
    due = R.B.exchange_share * L.variation(w0[4], w0[3]).sum(axis=1).loc[r.name] - (r.initial_margin - before.initial_margin)
    use = r.lar_20d / R.B.reserve; light = "red" if use > R.RED else "yellow" if use > R.YELLOW else "green"
    cash = [(k.replace("_", " "), r[k] / 1e6) for k in ("variation_margin", "csa_collateral", "initial_margin_cash", "bilateral_settlement", "spot_sales", "ppa_payments", "fuel", "net_cash")]
    key = [("Margin due on the next business day", due / 1e6, "EUR m"), ("Liquidity-at-Risk 1 day, 99%", r.lar_1d / 1e6, "EUR m"), ("Liquidity-at-Risk 5 days, 99%", r.lar_5d / 1e6, "EUR m"), ("Liquidity-at-Risk 20 days, 99%", r.lar_20d / 1e6, "EUR m"),
           ("Initial margin (assumed rule)", r.initial_margin / 1e6, "EUR m"), ("Reserve (assumed)", R.B.reserve / 1e6, "EUR m"), ("20-day need as share of the reserve", 100 * use, f"% ({light})")]
    b = br[br.day == r.name][["commodity", "delivery", "break", "own_mwh", "their_mwh", "own_price", "their_price"]].round(2)
    st = s[["scenario", "largest_need", "survival_days", "limit"]]
    css = "body{font:14px system-ui,sans-serif;max-width:820px;margin:2rem auto;color:#222}table{border-collapse:collapse;margin:.5rem 0 1.5rem}td,th{padding:.25rem .8rem;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}"
    tab = lambda rows, head: "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c:.1f}</td>" if isinstance(c, float) else f"<td>{c}</td>" for c in q) + "</tr>" for q in rows) + "</table>"
    parts = [("Key figures", key, ("", "value", "")), ("Cash of the day, EUR m", cash, ("item", "EUR m")), ("Stress of this book, EUR m", [[a, float(n), "none" if pd.isna(z) else int(z), l] for a, n, z, l in st.to_numpy()], ("scenario", "largest need", "day the reserve is used up", "limit")),
             ("Open breaks against the statement", [["" if c is None or c != c else c for c in q] for q in b.to_numpy().tolist()] or [["none"]], tuple(b.columns) if len(b) else ("",))]
    (RES / "daily_liquidity_report.html").write_text(f"<!doctype html><html lang=en><meta charset=utf-8><title>Liquidity report {r.name:%d %b %Y}</title><style>{css}</style><h1>Liquidity report, {r.name:%d %B %Y}</h1><p>Assumed book, modelled forward prices, assumed margin rule. Statement of the clearing member simulated.</p>" + "".join(f"<h2>{t}</h2>{tab(rows, h)}" for t, rows, h in parts), encoding="utf8")
    wb = Workbook(); wb.remove(wb.active); fill = {"red": "F4B6A6", "yellow": "FBE3A1", "green": "CFE8C6"}
    for t, rows, h in parts:
        ws = wb.create_sheet(t.split(",")[0][:28]); ws.append(list(h))
        for c in ws[1]: c.font = Font(bold=True)
        for q in rows:
            ws.append([None if c == "" else c for c in q]); last = str(q[-1])
            for k, v in fill.items():
                if last == k or f"({k})" in last: ws.cell(ws.max_row, len(q)).fill = PatternFill("solid", fgColor=v)
        for j in range(1, ws.max_column + 1): ws.column_dimensions[get_column_letter(j)].width = 44 if j == 1 else 18
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value, float): c.number_format = "#,##0.0"
    wb.save(RES / "daily_liquidity_report.xlsx"); print(json.dumps({k: round(float(v), 1) for k, v, _ in key}), len(b), "breaks on the day")


if __name__ == "__main__":
    w0 = R.world(); br = recon(w0)
    day = sys.argv[1] if len(sys.argv) > 1 else str(pd.read_csv(RES / "liquidity_reconciliation.csv").query("found").day.max())[:10]
    daily(w0, br, day); compare(w0)
