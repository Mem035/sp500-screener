import numpy as np
import pandas as pd
import pytest

from screener import indicators


def series(values, start="2024-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def ohlc_from_close(close: pd.Series, spread=1.0):
    return pd.DataFrame({"Open": close, "High": close + spread, "Low": close - spread,
                         "Close": close, "Volume": 1_000_000}, index=close.index)


def test_sma():
    s = series(range(1, 11))
    out = indicators.sma(s, 5)
    assert out.iloc[:4].isna().all()
    assert out.iloc[-1] == pytest.approx(8.0)


def test_rsi_extremes():
    up = series(np.arange(1, 60))
    down = series(np.arange(60, 1, -1))
    assert indicators.rsi(up).iloc[-1] == pytest.approx(100.0)
    assert indicators.rsi(down).iloc[-1] == pytest.approx(0.0)
    assert indicators.rsi(up).iloc[:13].isna().all()


def test_macd_sign_follows_trend():
    line, sig = indicators.macd(series(np.linspace(100, 200, 120)))
    assert line.iloc[-1] > 0
    assert line.iloc[:30].isna().all()


def test_atr_constant_range():
    close = series(np.full(60, 100.0))
    assert indicators.atr(ohlc_from_close(close, spread=2.0)).iloc[-1] == pytest.approx(4.0)


def test_beta_of_series_with_itself_is_one():
    rng = np.random.default_rng(0)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 300)))
    assert indicators.beta(close, close) == pytest.approx(1.0)
    assert indicators.beta(close.head(30), close.head(30)) is None


def test_beta_of_leveraged_series():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 300)
    bench = series(100 * np.cumprod(1 + r))
    lev = series(100 * np.cumprod(1 + 2 * r))
    assert indicators.beta(lev, bench) == pytest.approx(2.0, rel=1e-6)


def test_momentum_skips_last_month():
    s = series(np.arange(1, 301))
    m = indicators.momentum_12_1(s)
    assert m.iloc[-1] == pytest.approx(s.iloc[-22] / s.iloc[-253] - 1)


def test_weekly_pivots_use_completed_week():
    idx = pd.bdate_range("2024-01-01", "2024-01-17")  # ends on a Wednesday
    df = pd.DataFrame({"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 1}, index=idx)
    df.loc["2024-01-15":, ["High", "Low", "Close"]] = [50.0, 40.0, 45.0]  # current (incomplete) week
    p = indicators.weekly_pivots(df)
    assert p["pivot"] == pytest.approx(10.0)


def test_fibonacci_nearest():
    assert indicators.fibonacci_nearest(200, 100, 150) == ("50%", 150.0)
    assert indicators.fibonacci_nearest(100, 200, 150) is None


def test_indicator_frame_is_causal():
    rng = np.random.default_rng(2)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 400)))
    bench = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 400)))
    full = indicators.indicator_frame(ohlc_from_close(close), bench)
    cut = indicators.indicator_frame(ohlc_from_close(close.iloc[:300]), bench.iloc[:300])
    pd.testing.assert_series_equal(full.iloc[299], cut.iloc[-1], check_names=False)
