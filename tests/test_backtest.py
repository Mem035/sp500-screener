"""Backtest engine tests on synthetic data (no network)."""
import numpy as np
import pandas as pd
import pytest

from screener import backtest as bt

DATES = pd.bdate_range("2022-01-03", periods=600)


def frame(close, low=None):
    close = pd.Series(close, index=DATES, dtype=float)
    low = close * 0.99 if low is None else pd.Series(low, index=DATES, dtype=float)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": low, "Close": close, "Volume": 1e6})


def make_panel(prices):
    bench = pd.Series(np.linspace(100, 150, len(DATES)), index=DATES)
    return bt.Panel(prices, bench), bench


def test_schedule_signal_before_execution():
    pairs = bt.rebalance_schedule(DATES, DATES[300], DATES[-1])
    assert pairs
    for sig, exe in pairs:
        assert sig < exe
        assert exe.month != sig.month or exe.year != sig.year
    q_pairs = bt.rebalance_schedule(DATES, DATES[300], DATES[-1], every_n_months=3)
    assert len(q_pairs) == (len(pairs) + 2) // 3


def test_hold_buffer_reduces_turnover():
    prices = {t: frame(np.full(len(DATES), 50.0)) for t in "ABCD"}
    panel, _ = make_panel(prices)
    # A and B alternate between #1-#2 and #3-#4; with top-4 buffer, held names never churn
    def alternating(sig):
        if sig.month % 2:
            return pd.Series({"A": 90, "B": 80, "C": 70, "D": 60})
        return pd.Series({"C": 90, "D": 80, "A": 70, "B": 60})

    no_buf = bt.run_backtest("no_buf", panel, alternating, {}, DATES[300], DATES[-1],
                             bt.BacktestSettings(top_n=2, max_per_sector=2, max_weight=1.0, cost_bps=10))
    with_buf = bt.run_backtest("buf", panel, alternating, {}, DATES[300], DATES[-1],
                               bt.BacktestSettings(top_n=2, max_per_sector=2, max_weight=1.0, cost_bps=10,
                                                   hold_buffer=4, rebalance_band=0.25))
    assert sum(with_buf.turnover[1:]) < sum(no_buf.turnover[1:])
    assert with_buf.equity.iloc[-1] > no_buf.equity.iloc[-1]


def test_flat_prices_only_lose_costs():
    prices = {t: frame(np.full(len(DATES), 50.0)) for t in "ABC"}
    panel, _ = make_panel(prices)
    flat = lambda sig: pd.Series(1.0, index=list("ABC"))
    res = bt.run_backtest("flat", panel, flat, {}, DATES[300], DATES[-1],
                          bt.BacktestSettings(top_n=3, max_per_sector=3, max_weight=1.0, cost_bps=10))
    eq = res.equity.dropna()
    # Weights do not change, so only the initial purchase costs 10 bps
    assert eq.iloc[-1] == pytest.approx(100_000 * (1 - 0.001), rel=1e-5)
    assert len(res.turnover) > 10
    assert all(t == 0 for t in res.turnover[1:])  # no churn after the first buy


def test_cash_never_negative_on_full_rotation():
    prices = {t: frame(np.full(len(DATES), 50.0)) for t in "AB"}
    panel, _ = make_panel(prices)
    flip = lambda sig: pd.Series({"A": 1.0} if sig.month % 2 else {"B": 1.0})
    res = bt.run_backtest("flip", panel, flip, {}, DATES[300], DATES[-1],
                          bt.BacktestSettings(top_n=1, max_weight=1.0, cost_bps=50))
    eq = res.equity.dropna()
    assert (eq.diff().dropna() <= 1e-9).all()   # only costs, never gains
    assert eq.iloc[-1] > 0


def test_doubling_stock_doubles_portfolio():
    prices = {"A": frame(np.linspace(10, 20, len(DATES))), "B": frame(np.full(len(DATES), 10.0))}
    panel, _ = make_panel(prices)
    pick_a = lambda sig: pd.Series({"A": 1.0})
    start = DATES[300]
    res = bt.run_backtest("a", panel, pick_a, {}, start, DATES[-1],
                          bt.BacktestSettings(top_n=1, max_weight=1.0, cost_bps=0))
    eq = res.equity.dropna()
    first_exec = min(res.holdings)
    expected = 20 / prices["A"].loc[first_exec, "Open"]
    assert eq.iloc[-1] / 100_000 == pytest.approx(expected, rel=1e-3)


def test_no_lookahead_signal_uses_past_close_only():
    seen = []
    prices = {"A": frame(np.linspace(10, 20, len(DATES)))}
    panel, _ = make_panel(prices)

    def spy(sig):
        seen.append(sig)
        return pd.Series({"A": 1.0})

    res = bt.run_backtest("s", panel, spy, {}, DATES[300], DATES[-1], bt.BacktestSettings(top_n=1, max_weight=1))
    for sig, exe in zip(seen, sorted(res.holdings)):
        assert sig < exe


def test_stop_loss_triggers_and_caps_loss():
    close = np.full(len(DATES), 100.0)
    crash_day = 420
    close[crash_day:] = 50.0
    prices = {"A": frame(close)}
    panel, _ = make_panel(prices)
    pick = lambda sig: pd.Series({"A": 1.0})
    s = bt.BacktestSettings(top_n=1, max_weight=1.0, cost_bps=0, use_stops=True, stop_atr_multiple=2.5)
    res = bt.run_backtest("stop", panel, pick, {}, DATES[300], DATES[-1], s)
    assert res.stops_hit >= 1
    no_stop = bt.run_backtest("nostop", panel, pick, {}, DATES[300], DATES[-1],
                              bt.BacktestSettings(top_n=1, max_weight=1.0, cost_bps=0))
    # Gap down: exit at the open (50), same as holding on the crash day, but no further exposure
    assert res.equity.loc[DATES[crash_day]] == pytest.approx(no_stop.equity.loc[DATES[crash_day]])


def test_metrics_on_known_curve():
    eq = pd.Series(np.linspace(100, 121, 505), index=pd.bdate_range("2023-01-02", periods=505))
    m = bt.metrics(bt.BacktestResult("x", eq), bench=eq)
    assert m["Total return %"] == pytest.approx(21.0)
    assert m["Max drawdown %"] == 0
    assert m["Months beating SPY %"] is None
