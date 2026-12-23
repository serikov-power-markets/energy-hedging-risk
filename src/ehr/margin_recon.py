"""Positions and margins of the own book against a second source with known errors.

The statement of a clearing member is not public. It is built here from the own book (prices rounded to cents) and then
damaged in twenty places, so that the reconciliation can be marked: every error is listed as found or missed.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SQL = Path(__file__).resolve().parents[2] / "sql/margin_reconciliation.sql"
KINDS = ("row missing", "row twice", "opposite sign", "lots instead of MWh", "price of the day before", "digits swapped in the price",
         "margin not updated", "next delivery month", "price off by 0.4 cents", "wrong volume in both sources")


def book(pos: dict, mk: dict, days: pd.DatetimeIndex, share: float) -> pd.DataFrame:
    """Exchange part of the hedge: position at the close, settlement price and variation margin of the day."""
    out = []
    for c in pos:
        w, p = pos[c] * share, mk[c]
        vm = w.shift(1) * p.diff()
        for d in days:
            live = [m for m in w.columns if m >= d.to_period("M") and abs(w.at[d, m]) > 1e-9]
            out.append(pd.DataFrame({"day": d, "commodity": c, "delivery": [str(m) for m in live], "mwh": w.loc[d, live].to_numpy(), "price": p.loc[d, live].to_numpy(), "margin": vm.loc[d, live].to_numpy()}))
    return pd.concat(out, ignore_index=True)


def damage(own: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(own book, statement, list of errors). Two errors of each kind on different rows with a margin of at least 1,000 EUR."""
    own = own.copy(); s = own.copy(); s["price"] = s.price.round(2)
    before = own.sort_values("day").groupby(["commodity", "delivery"]).price.shift(1)
    rng = np.random.default_rng(seed); ok = own.index[(own.margin.abs() > 1000) & before.notna() & ((own.price - before).abs() > .02)]
    pick, drop, extra, log = rng.choice(ok, 2 * len(KINDS), replace=False), [], [], []
    for k, i in zip([a for a in KINDS for _ in range(2)], pick):
        r = own.loc[i]
        if k == "row missing": drop.append(i)
        elif k == "row twice": extra.append(s.loc[i])
        elif k == "opposite sign": s.loc[i, "mwh"] *= -1
        elif k == "lots instead of MWh": s.loc[i, "mwh"] /= pd.Period(r.delivery).days_in_month * 24
        elif k == "price of the day before": s.loc[i, "price"] = round(before[i], 2)
        elif k == "digits swapped in the price":
            t = f"{r.price:.2f}"; j = t.index(".")      # the last digit before and the first after the point
            t = t[:j - 1] + t[j + 1] + "." + t[j - 1] + t[j + 2:]
            s.loc[i, "price"] = float(t) if float(t) != s.loc[i, "price"] else s.loc[i, "price"] + 9
        elif k == "margin not updated": s.loc[i, "margin"] = 0.0
        elif k == "next delivery month": s.loc[i, "delivery"] = str(pd.Period(r.delivery) + 1)
        elif k == "price off by 0.4 cents": s.loc[i, "price"] = r.price + .004
        else: own.loc[i, "mwh"] *= 1.1; s.loc[i, "mwh"] *= 1.1
        log.append({"error": k, "day": r.day, "commodity": r.commodity, "delivery": r.delivery, "margin_eur": r.margin})
    return own, pd.concat([s.drop(index=drop), pd.DataFrame(extra)], ignore_index=True), pd.DataFrame(log)


def reconcile(own: pd.DataFrame, statement: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect(); con.register("book", own); con.register("statement", statement)
    con.execute(SQL.read_text(encoding="utf8"))
    return con.execute("SELECT * FROM margin_breaks").df()


def marked(errors: pd.DataFrame, breaks: pd.DataFrame) -> pd.DataFrame:
    m = errors.merge(breaks[["day", "commodity", "delivery", "break"]], on=["day", "commodity", "delivery"], how="left")
    return m.assign(found=m["break"].notna()).rename(columns={"break": "reported_as"})
