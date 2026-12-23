import numpy as np
import pandas as pd
import pytest

from ehr import liquidity as L


@pytest.fixture(scope="module")
def world():
    days = pd.bdate_range("2020-02-03", "2021-12-31")
    months = pd.period_range("2020-03", "2023-12", freq="M")
    g = np.random.default_rng(0)
    lev = 50 + np.cumsum(g.normal(0, 1, len(days)))
    fwd = pd.DataFrame(lev[:, None] + g.normal(0, 3, len(months))[None, :], index=days, columns=[str(m) for m in months])
    spot = pd.Series(50 + g.normal(0, 10, 700), index=pd.date_range("2020-02-01", periods=700))
    mk = L.marks(fwd, spot, pd.Series(20 + np.cumsum(g.normal(0, .5, len(days))), index=days), pd.Series(60 + np.cumsum(g.normal(0, .8, len(days))), index=days))
    b = L.Book()
    return b, days, months, spot, mk, L.positions(b, days, months)


def test_variation_margin_adds_up_to_the_pnl_of_the_trades(world):
    *_, mk, pos = world
    np.testing.assert_allclose(L.variation(pos, mk).sum(), L.final_pnl(pos, mk), rtol=0, atol=1e-6)


def test_final_settlement_is_the_mean_spot(world):
    _, _, _, spot, mk, _ = world
    assert mk["power"]["2021-05"].iloc[-1].item() == pytest.approx(spot["2021-05"].mean())


def test_hedge_is_complete_before_delivery_and_starts_twelve_months_ahead(world):
    b, days, months, _, _, pos = world
    full = L.volumes(b, months).hedge_power["2021-08"]
    p = pos["power"]["2021-08"] if "2021-08" in pos["power"] else pos["power"][pd.Period("2021-08")]
    assert p["2021-07-01"] == pytest.approx(full) and p["2020-08-03"] == pytest.approx(full / 12) and p["2020-07-31"] == 0


def test_factor_view_equals_contract_view(world):
    b, days, months, _, mk, pos = world
    x, w = L.factor_moves(mk), L.exposure(pos)
    t = days.get_loc(pd.Timestamp("2021-03-10"))        # inside a month: same contracts on both days
    ahead = [m for m in months if m > pd.Period("2021-03")]
    want = sum(float((pos[c].iloc[t - 1][ahead] * mk[c].iloc[t].sub(mk[c].iloc[t - 1])[ahead]).sum()) for c in ("power", "gas"))
    got = float((w.iloc[t - 1, :13] * x.iloc[t, :13]).sum())
    assert got == pytest.approx(want)


def test_csa_calls_only_above_the_threshold():
    b = L.Book(exchange_share=0.0, csa_threshold=10.0)
    np.testing.assert_allclose(L.margin_cash(np.array([-5.0, -15.0, -40.0]), 0.0, b), [0, -5, -30])
    np.testing.assert_allclose(L.margin_cash(np.array([-5.0]), 0.0, b, threshold=0.0), [-5])
    assert L.margin_cash(np.array([40.0]), -40.0, b)[0] == pytest.approx(30)      # collateral comes back


def test_filtered_simulation_follows_the_present_volatility():
    g = np.random.default_rng(1)
    calm, wild = g.normal(0, 1, 250), np.r_[g.normal(0, 1, 230), g.normal(0, 5, 20)]
    q = [np.quantile(L.simulated(h, 5, "fhs"), 0.01) for h in (calm, wild)]
    assert q[1] < 2.5 * q[0] < 0


def test_simulation_uses_only_its_history_and_survival_counts_days():
    h = np.arange(10.0)
    np.testing.assert_allclose(L.simulated(h, 3, "hs"), [3, 6, 9, 12, 15, 18, 21, 24])
    assert L.survival(np.array([-40.0, -40, -40]), 100) == 3 and L.survival(np.array([-40.0, 50]), 100) is None


def test_initial_margin_after_a_shock_stays_in_proportion_to_the_shock():
    b = L.Book(exchange_share=1.0, im_floor=0.0)
    calm = np.random.default_rng(2).normal(0, 1, 245)
    im = L.initial_margin(np.r_[calm, np.full(5, -30.0)], 0.0, b)
    assert 30 < im <= 2 * 60 and L.initial_margin(calm, 0.0, b) < 6
