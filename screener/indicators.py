"""Technical indicators.

All functions are causal: the value on day t only uses data up to day t.
This lets the backtest reuse exactly the same code as the live screener
without look-ahead bias.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI. Returns 100 when there are no losses in the window."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    out = out.where(loss != 0, 100.0)
    return out.where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    # Not meaningful before the slow EMA has warmed up
    warm = close.expanding().count() >= slow + signal
    return line.where(warm), sig.where(warm)


def atr(ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = ohlc["High"], ohlc["Low"], ohlc["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def daily_volatility_pct(close: pd.Series, window: int = 252) -> pd.Series:
    """Trailing standard deviation of daily returns, in percent."""
    return close.pct_change().rolling(window, min_periods=60).std() * 100


def momentum_12_1(close: pd.Series) -> pd.Series:
    """Return from 12 months ago to 1 month ago (skips the noisy last month)."""
    return close.shift(21) / close.shift(252) - 1


def beta(close: pd.Series, bench_close: pd.Series, window: int = 252) -> float | None:
    rets = pd.concat([close.pct_change(), bench_close.pct_change()], axis=1, join="inner").dropna().tail(window)
    if len(rets) < 60:
        return None
    var = rets.iloc[:, 1].var()
    if not var:
        return None
    return float(rets.iloc[:, 0].cov(rets.iloc[:, 1]) / var)


def weekly_pivots(ohlc: pd.DataFrame) -> dict | None:
    """Classic floor pivots from the last *completed* calendar week."""
    if ohlc is None or len(ohlc) < 10:
        return None
    weekly = ohlc.resample("W-FRI").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    last_day = ohlc.index[-1]
    # Drop the current week if it is still in progress
    if len(weekly) and weekly.index[-1] >= last_day.normalize() and last_day.weekday() < 4:
        weekly = weekly.iloc[:-1]
    if weekly.empty:
        return None
    h, l, c = weekly.iloc[-1][["High", "Low", "Close"]]
    pp = (h + l + c) / 3
    return {
        "pivot": round(pp, 2),
        "r1": round(2 * pp - l, 2), "s1": round(2 * pp - h, 2),
        "r2": round(pp + (h - l), 2), "s2": round(pp - (h - l), 2),
    }


def fibonacci_nearest(high: float, low: float, price: float) -> tuple[str, float] | None:
    if not (high and low and price) or high <= low:
        return None
    span = high - low
    levels = {
        "0% (low)": low, "23.6%": low + span * 0.236, "38.2%": low + span * 0.382,
        "50%": low + span * 0.5, "61.8%": low + span * 0.618, "100% (high)": high,
    }
    name, level = min(levels.items(), key=lambda kv: abs(kv[1] - price))
    return name, round(level, 2)


def indicator_frame(ohlc: pd.DataFrame, bench_close: pd.Series) -> pd.DataFrame:
    """Full time series of every indicator the technical score needs."""
    close = ohlc["Close"]
    ma50, ma200 = sma(close, 50), sma(close, 200)
    macd_line, macd_signal = macd(close)
    bench_mom = momentum_12_1(bench_close).reindex(close.index)
    out = pd.DataFrame({
        "close": close,
        "ma50": ma50,
        "ma200": ma200,
        "rsi": rsi(close),
        "macd": macd_line,
        "macd_signal": macd_signal,
        "atr": atr(ohlc, config.ATR_PERIOD),
        "volatility": daily_volatility_pct(close),
        "momentum": momentum_12_1(close),
    }, index=close.index)
    out["rel_strength"] = out["momentum"] - bench_mom
    return out
