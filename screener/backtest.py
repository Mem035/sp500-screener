"""Monthly-rebalanced backtest engine.

Signals are computed on the close of the last trading day of each month
and executed at the next day's open. Indicators are causal, so no future
prices leak into a decision. Fundamentals are the exception: Yahoo only
provides *current* fundamentals, so any strategy that uses them is
flagged as biased (see README).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

import config
from . import indicators, portfolio, scoring


@dataclass
class BacktestSettings:
    top_n: int = config.MAX_POSITIONS
    max_per_sector: int = config.MAX_PER_SECTOR
    max_weight: float = config.DEFAULT_MAX_WEIGHT_PCT / 100
    cost_bps: float = config.TRANSACTION_COST_BPS
    use_stops: bool = False
    stop_atr_multiple: float = config.STOP_ATR_MULTIPLE
    equal_weight: bool = False
    rebalance_band: float = 0.01   # ignore weight changes below 1% of the portfolio
    hold_buffer: int | None = None # keep held names while they stay in top N
    rebalance_months: int = 1      # 1 = monthly, 3 = quarterly


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series
    turnover: list = field(default_factory=list)
    holdings: dict = field(default_factory=dict)   # exec date -> list of tickers
    stops_hit: int = 0


class Panel:
    """Aligned OHLC + indicator matrices (dates x tickers)."""

    def __init__(self, prices: dict[str, pd.DataFrame], bench_close: pd.Series):
        calendar = bench_close.index
        tickers = sorted(prices)
        self.calendar = calendar
        self.tickers = tickers

        def mat(col):
            return pd.DataFrame({t: prices[t][col].reindex(calendar) for t in tickers}, index=calendar)

        self.open = mat("Open")
        self.high = mat("High")
        self.low = mat("Low")
        self.close = mat("Close")
        self.close_ffill = self.close.ffill()

        frames = {t: indicators.indicator_frame(prices[t].reindex(calendar).dropna(subset=["Close"]),
                                                bench_close) for t in tickers}
        self.ind = {col: pd.DataFrame({t: frames[t][col].reindex(calendar) for t in tickers}, index=calendar)
                    for col in ["close", "ma50", "ma200", "rsi", "macd", "macd_signal",
                                "atr", "volatility", "rel_strength"]}

    def indicators_at(self, date) -> pd.DataFrame:
        return pd.DataFrame({col: m.loc[date] for col, m in self.ind.items()})

    def technical_scores_at(self, date) -> pd.Series:
        snap = self.indicators_at(date)
        valid = snap["close"].notna() & snap["ma200"].notna()
        return pd.Series({t: scoring.technical_score(snap.loc[t]) for t in snap.index[valid]}, dtype=float)


def rebalance_schedule(calendar: pd.DatetimeIndex, start, end,
                       every_n_months: int = 1) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(signal_date, execution_date) pairs: last trading day of each month -> next open."""
    cal = calendar[(calendar >= pd.Timestamp(start) - pd.Timedelta(days=40)) & (calendar <= pd.Timestamp(end))]
    s = pd.Series(cal, index=cal)
    month_ends = s.groupby([cal.year, cal.month]).last().tolist()
    pairs = []
    for sig in month_ends:
        pos = calendar.get_loc(sig)
        if pos + 1 < len(calendar):
            exe = calendar[pos + 1]
            if pd.Timestamp(start) <= exe <= pd.Timestamp(end):
                pairs.append((sig, exe))
    step = max(1, int(every_n_months))
    return pairs[::step]


def run_backtest(name: str, panel: Panel, score_fn: Callable[[pd.Timestamp], pd.Series],
                 sectors: dict[str, str], start, end, settings: BacktestSettings,
                 initial_capital: float = 100_000.0) -> BacktestResult:
    cal = panel.calendar[(panel.calendar >= pd.Timestamp(start)) & (panel.calendar <= pd.Timestamp(end))]
    schedule = dict((exe, sig) for sig, exe in rebalance_schedule(panel.calendar, start, end, settings.rebalance_months))
    cost = settings.cost_bps / 10_000

    shares = pd.Series(0.0, index=panel.tickers)
    stops = pd.Series(np.nan, index=panel.tickers)
    cash = initial_capital
    equity = pd.Series(np.nan, index=cal)
    result = BacktestResult(name, equity)

    for date in cal:
        opens = panel.open.loc[date]
        if date in schedule:
            sig = schedule[date]
            # Value the book at today's open (fall back to last close if no open)
            mark = opens.fillna(panel.close_ffill.loc[date])
            value = cash + float((shares * mark).fillna(0).sum())

            scores = score_fn(sig).dropna()
            tradable = scores.index[opens.reindex(scores.index).notna()]
            scores = scores.loc[tradable]
            if settings.equal_weight:
                chosen = list(scores.index)
                weights = np.full(len(chosen), 1 / len(chosen)) if chosen else np.array([])
            else:
                df = pd.DataFrame({"ticker": scores.index, "score": scores.values,
                                   "sector": [sectors.get(t, "Unknown") for t in scores.index]})
                if settings.hold_buffer:
                    held = set(shares[shares > 0].index)
                    picked = portfolio.select_with_buffer(df, held, settings.top_n,
                                                          settings.max_per_sector, settings.hold_buffer)
                else:
                    picked = portfolio.select_top(df, settings.top_n, settings.max_per_sector)
                chosen = picked["ticker"].tolist()
                vols = panel.ind["volatility"].loc[sig].reindex(chosen).values
                weights = portfolio.allocate_weights(picked["score"].values, vols, settings.max_weight)

            # Reserve enough cash for worst-case fees (full rotation = 2x value traded)
            budget = value * (1 - 2 * cost)
            target = pd.Series(0.0, index=panel.tickers)
            if chosen:
                target.loc[chosen] = budget * weights / opens.loc[chosen].values
            # No-trade band: skip tiny adjustments to names already held
            small = (shares > 0) & (target > 0) & \
                    (((target - shares).abs() * mark).fillna(0) < settings.rebalance_band * value)
            target[small] = shares[small]
            traded_value = float(((target - shares).abs() * mark).fillna(0).sum())
            fee = traded_value * cost
            invested = float((target * mark).fillna(0).sum())
            cash = value - invested - fee
            result.turnover.append(traded_value / value / 2 if value else 0.0)
            shares = target
            result.holdings[date] = chosen

            stops[:] = np.nan
            if settings.use_stops and chosen:
                atr_sig = panel.ind["atr"].loc[sig].reindex(chosen)
                stops.loc[chosen] = (opens.loc[chosen] - settings.stop_atr_multiple * atr_sig).values

        if settings.use_stops:
            held = shares[shares > 0].index
            if len(held):
                lows = panel.low.loc[date, held]
                hit = held[(lows <= stops.loc[held]).fillna(False).values]
                for t in hit:
                    exit_px = min(opens[t], stops[t]) if pd.notna(opens[t]) else stops[t]
                    cash += shares[t] * exit_px * (1 - cost)
                    shares[t] = 0.0
                    stops[t] = np.nan
                    result.stops_hit += 1

        equity[date] = cash + float((shares * panel.close_ffill.loc[date]).fillna(0).sum())

    result.equity = equity
    return result


def buy_and_hold(name: str, close: pd.Series, start, end, initial_capital: float = 100_000.0) -> BacktestResult:
    c = close[(close.index >= pd.Timestamp(start)) & (close.index <= pd.Timestamp(end))]
    return BacktestResult(name, c / c.iloc[0] * initial_capital)


def metrics(res: BacktestResult, bench: pd.Series | None = None) -> dict:
    eq = res.equity.dropna()
    rets = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    total = eq.iloc[-1] / eq.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    vol = rets.std() * np.sqrt(252)
    excess = rets - config.RISK_FREE_RATE / 252
    sharpe = excess.mean() / rets.std() * np.sqrt(252) if rets.std() else np.nan
    drawdown = eq / eq.cummax() - 1
    out = {
        "Strategy": res.name,
        "Total return %": round(total * 100, 1),
        "CAGR %": round(cagr * 100, 1),
        "Volatility %": round(vol * 100, 1),
        "Sharpe": round(sharpe, 2),
        "Max drawdown %": round(drawdown.min() * 100, 1),
    }
    if bench is not None:
        m_s = eq.resample("ME").last().pct_change().dropna()
        m_b = bench.reindex(eq.index).ffill().resample("ME").last().pct_change().dropna()
        both = pd.concat([m_s, m_b], axis=1, join="inner").dropna()
        if len(both) and (both.iloc[:, 0] - both.iloc[:, 1]).abs().max() > 1e-12:
            out["Months beating SPY %"] = round((both.iloc[:, 0] > both.iloc[:, 1] + 1e-12).mean() * 100, 0)
        else:
            out["Months beating SPY %"] = None
    # Annualized one-way turnover after the initial purchase (comparable across monthly & quarterly)
    out["Annual turnover %"] = round(sum(res.turnover[1:]) / years * 100, 0) if len(res.turnover) > 1 and years > 0 else None
    out["Stops hit"] = res.stops_hit if res.stops_hit else None
    return out
