import pandas as pd
import pytest

from ehr import margin_recon as M


@pytest.fixture
def own():
    days = pd.bdate_range("2025-11-03", periods=12); months = pd.period_range("2025-11", "2026-04", freq="M")
    pos = {c: pd.DataFrame(20000.0 * k, index=days, columns=months) for c, k in (("power", -1), ("gas", 1.8), ("eua", .4))}
    mk = {c: pd.DataFrame([[base + 1.23 * i + j for j in range(6)] for i in range(12)], index=days, columns=months) for c, base in (("power", 80.11), ("gas", 30.27), ("eua", 70.35))}
    return M.book(pos, mk, days, .5)


def test_margin_is_position_of_yesterday_times_price_change(own):
    r = own[(own.commodity == "power") & (own.day == "2025-11-05")].iloc[0]
    assert r.margin == pytest.approx(-10000 * 1.23) and r.mwh == -10000


def test_clean_statement_has_no_breaks(own):
    s = own.copy(); s["price"] = s.price.round(2)
    assert len(M.reconcile(own, s)) == 0


def test_every_kind_is_found_except_the_two_that_cannot_be(own):
    a, s, err = M.damage(own, seed=3); m = M.marked(err, M.reconcile(a, s))
    found = m.groupby("error").found.all()
    assert set(found[~found].index) == {"price off by 0.4 cents", "wrong volume in both sources"} and len(m) == 20
