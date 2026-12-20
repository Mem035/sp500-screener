import math

import numpy as np
import pandas as pd
import pytest

import config
from screener import portfolio, scoring

GOOD = {"peg": 1.0, "roe": 0.25, "revenue_growth": 0.12, "operating_margin": 0.20,
        "debt_to_equity": 50, "current_ratio": 1.8, "interest_coverage": 12, "share_count_change": -0.02}


# ---------- scoring ----------

def test_scale_clamps_and_handles_missing():
    assert scoring.scale(5, 0, 10) == 50
    assert scoring.scale(-5, 0, 10) == 0
    assert scoring.scale(50, 0, 10) == 100
    assert scoring.scale(1, 3, 0.5) == pytest.approx(80)  # lower is better
    assert scoring.scale(None, 0, 1) is None
    assert scoring.scale(float("nan"), 0, 1) is None
    assert scoring.scale("Infinity", 0, 1) is None


@pytest.mark.parametrize("change,reason", [
    ({"peg": None}, "missing_data"), ({"peg": -1}, "peg"), ({"peg": 3.5}, "peg"),
    ({"revenue_growth": 0.01}, "growth"), ({"roe": 0.0}, "roe"), ({"operating_margin": 0.01}, "margin"),
])
def test_hard_filter_rejections(change, reason):
    assert scoring.passes_hard_filter({**GOOD, **change}) == (False, reason)


def test_hard_filter_accepts_good_company():
    assert scoring.passes_hard_filter(GOOD) == (True, "ok")


def test_fundamental_weights_sum_to_one():
    assert sum(w for *_, w in config.FUNDAMENTAL_FACTORS.values()) == pytest.approx(1.0)
    assert sum(config.COMPOSITE_WEIGHTS.values()) == pytest.approx(1.0)


def test_fundamental_score_bounds_and_ordering():
    good = scoring.fundamental_score(GOOD)
    bad = scoring.fundamental_score({**GOOD, "peg": 2.9, "roe": 0.04, "debt_to_equity": 240})
    neutral = scoring.fundamental_score({})
    assert 0 <= bad < good <= 100
    assert neutral == pytest.approx(50)


def test_technical_score_uptrend_beats_downtrend():
    up = {"close": 110, "ma50": 105, "ma200": 100, "rsi": 50, "macd": 1, "macd_signal": 0.5, "rel_strength": 0.2}
    down = {"close": 90, "ma50": 95, "ma200": 100, "rsi": 25, "macd": -1, "macd_signal": 0, "rel_strength": -0.2}
    assert scoring.technical_score(up) == 100
    assert scoring.technical_score(down) == 0
    assert scoring.technical_score({}) == 50


def test_overbought_penalised():
    base = {"close": 110, "ma50": 105, "ma200": 100, "macd": 1, "macd_signal": 0.5}
    assert scoring.technical_score({**base, "rsi": 80}) < scoring.technical_score({**base, "rsi": 60})


def test_analyst_score_needs_coverage():
    assert scoring.analyst_score(0.3, 1) == 50
    assert scoring.analyst_score(0.3, 10) == 100
    assert scoring.analyst_score(None, 10) == 50


def test_penalties_reduce_composite():
    clean = scoring.composite_score(70, 70, 70)
    assert clean == pytest.approx(70)
    assert scoring.composite_score(70, 70, 70, suspicious=True) == pytest.approx(70 * config.SUSPICIOUS_DATA_PENALTY)


# ---------- portfolio ----------

def test_weights_respect_cap_and_sum_to_one():
    w = portfolio.allocate_weights([90, 80, 70, 60, 50, 40, 30, 20, 10, 5], [1] * 10, 0.15)
    assert w.max() <= 0.15 + 1e-9
    assert w.sum() == pytest.approx(1.0)


def test_weights_leave_cash_when_cap_too_tight():
    w = portfolio.allocate_weights([50, 50, 50], [1, 1, 1], 0.2)
    assert np.allclose(w, 0.2)
    assert w.sum() == pytest.approx(0.6)


def test_lower_volatility_gets_more_weight():
    w = portfolio.allocate_weights([50, 50], [1.0, 4.0], 1.0)
    assert w[0] == pytest.approx(0.8)


def test_select_top_sector_cap():
    df = pd.DataFrame({"ticker": list("ABCDE"), "score": [90, 85, 80, 70, 60],
                       "sector": ["Tech", "Tech", "Tech", "Health", "Energy"]})
    picked = portfolio.select_top(df, 10, 2)
    assert picked["ticker"].tolist() == ["A", "B", "D", "E"]


def test_select_with_buffer_keeps_held_names_inside_buffer():
    df = pd.DataFrame({"ticker": list("ABCDE"), "score": [95, 90, 85, 80, 50],
                       "sector": ["Tech", "Health", "Energy", "Finance", "Utilities"]})
    # C and D are held and inside top-4 buffer; E dropped out of top-4 buffer -> replaced by A
    picked = portfolio.select_with_buffer(df, held={"C", "D", "E"}, n=3, max_per_sector=2, hold_buffer=4)
    assert set(picked["ticker"]) == {"C", "D", "A"}


def test_stop_levels():
    stop, take = portfolio.stop_levels(100, 2.0, 1.5)
    assert stop == pytest.approx(100 - config.STOP_ATR_MULTIPLE * 2)
    assert take == pytest.approx(100 + config.REWARD_RISK_RATIO * config.STOP_ATR_MULTIPLE * 2)
    stop_fb, _ = portfolio.stop_levels(100, None, 2.0)
    assert stop_fb == pytest.approx(100 - 100 * 0.02 * 1.5 * math.sqrt(10), abs=0.01)


def test_size_positions_never_exceeds_capital():
    sel = pd.DataFrame({"ticker": ["A", "B", "C"], "sector": ["x", "y", "z"], "price": [101.3, 55.7, 333.0],
                        "score": [80, 70, 60], "fundamental_score": [1, 1, 1], "technical_score": [1, 1, 1],
                        "volatility": [1.5, 2.0, 1.0], "atr": [2, 1, 5], "beta": [1, 1, 1]})
    pos, cash = portfolio.size_positions(sel, 10_000, 50)
    assert pos["allocation"].sum() + cash == pytest.approx(10_000)
    assert cash >= 0
    assert (pos["allocation"] <= 5_000 + 1e-9).all()
    assert cash < 101.3   # greedy pass uses leftover cash on affordable under-weight names


def test_size_positions_fractional():
    sel = pd.DataFrame({"ticker": ["A", "B"], "sector": ["x", "y"], "price": [1200.0, 1500.0],
                        "score": [80, 80], "fundamental_score": [1, 1], "technical_score": [1, 1],
                        "volatility": [2.0, 2.0], "atr": [20, 25], "beta": [1, 1]})
    pos, cash = portfolio.size_positions(sel, 1_000, 60, fractional=True)
    assert (pos["shares"] > 0).all()
    assert cash < 1.0
