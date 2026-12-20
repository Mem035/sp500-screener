"""Live screen: fetch data, score every S&P 500 member, build a portfolio."""
from __future__ import annotations

import concurrent.futures as cf
import logging
import math
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

import config
from . import data, indicators, portfolio, scoring

log = logging.getLogger(__name__)


@dataclass
class ScreenResult:
    candidates: pd.DataFrame          # every stock that passed the filter, scored
    selected: pd.DataFrame            # sector-capped top N
    positions: pd.DataFrame           # sized positions with stops
    uninvested_cash: float
    stats: Counter = field(default_factory=Counter)


def _f(x):
    return scoring._num(x)


def _dividend(info: dict, price: float) -> tuple[float, float | None]:
    """Yield in percent, computed from the dividend rate.

    Avoids info['dividendYield'], whose unit changed between yfinance
    versions (fraction vs percent).
    """
    rate = _f(info.get("dividendRate")) or _f(info.get("trailingAnnualDividendRate"))
    yld = round(rate / price * 100, 2) if rate and price else 0.0
    payout = _f(info.get("payoutRatio"))
    return yld, (round(payout * 100, 1) if payout is not None else None)


def _market_cap_bucket(mc) -> str:
    mc = _f(mc)
    if not mc:
        return "N/A"
    if mc >= 200e9:
        return "Mega cap"
    if mc >= 10e9:
        return "Large cap"
    if mc >= 2e9:
        return "Mid cap"
    return "Small cap"


def _is_cyclical(industry: str | None) -> bool:
    return bool(industry) and any(k.lower() in industry.lower() for k in config.CYCLICAL_KEYWORDS)


def analyze_ticker(ticker: str, ohlc: pd.DataFrame, bench_close: pd.Series,
                   etf_returns: dict) -> tuple[str, dict | None]:
    """Returns (status, row). status is 'ok' or the reason for exclusion."""
    try:
        info = data.fetch_info(ticker)
    except data.RateLimited:
        return "rate_limited", None
    except Exception as e:
        log.debug("%s info failed: %s", ticker, e)
        return "error", None

    fund = {
        "peg": _f(info.get("pegRatio")) or _f(info.get("trailingPegRatio")),
        "roe": _f(info.get("returnOnEquity")),
        "revenue_growth": _f(info.get("revenueGrowth")),
        "operating_margin": _f(info.get("operatingMargins")),
        "debt_to_equity": _f(info.get("debtToEquity")),
        "current_ratio": _f(info.get("currentRatio")),
    }
    passed, reason = scoring.passes_hard_filter(fund)
    if not passed:
        return f"filtered_{reason}", None
    if ohlc is None or len(ohlc) < 60:
        return "no_prices", None

    # Statements are only fetched for survivors to save requests
    try:
        income, balance = data.fetch_statements(ticker)
        fund.update(data.statement_metrics(income, balance))
    except data.RateLimited:
        return "rate_limited", None
    except Exception as e:
        log.debug("%s statements failed: %s", ticker, e)
        fund.update(data.statement_metrics(None, None))

    ind = indicators.indicator_frame(ohlc, bench_close)
    last = ind.iloc[-1]
    close = float(last["close"])
    info_price = _f(info.get("currentPrice")) or _f(info.get("regularMarketPrice"))
    price = info_price or close

    avg_volume = _f(info.get("averageVolume")) or float(ohlc["Volume"].tail(63).mean())
    low_liquidity = avg_volume < config.MIN_AVG_DAILY_VOLUME
    price_mismatch = bool(info_price) and abs(info_price - close) / close > config.PRICE_MISMATCH_THRESHOLD
    suspicious = scoring.is_suspicious(fund)

    target = _f(info.get("targetMeanPrice"))
    upside = (target - price) / price if target else None
    n_analysts = info.get("numberOfAnalystOpinions")

    f_score = scoring.fundamental_score(fund)
    t_score = scoring.technical_score(last)
    a_score = scoring.analyst_score(upside, n_analysts)
    score = scoring.composite_score(f_score, t_score, a_score, suspicious=suspicious,
                                    low_liquidity=low_liquidity, price_mismatch=price_mismatch)

    year = ohlc["Close"].tail(252)
    hi52, lo52 = float(ohlc["High"].tail(252).max()), float(ohlc["Low"].tail(252).min())
    ret_1y = (close / float(year.iloc[0]) - 1) * 100 if len(year) >= 250 else None
    sector = info.get("sector") or "Unknown"
    etf_ret = etf_returns.get(sector)
    div_yield, payout = _dividend(info, price)
    short = _f(info.get("shortPercentOfFloat"))
    inst, insider = _f(info.get("heldPercentInstitutions")), _f(info.get("heldPercentInsiders"))
    pivots = indicators.weekly_pivots(ohlc)
    fib = indicators.fibonacci_nearest(hi52, lo52, price)
    b = indicators.beta(ohlc["Close"], bench_close)

    def r(x, nd=2):
        x = _f(x)
        return round(x, nd) if x is not None else None

    row = {
        "ticker": ticker,
        "name": info.get("shortName", ""),
        "sector": sector,
        "industry": info.get("industry", ""),
        "price": round(price, 2),
        "score": round(score, 1),
        "fundamental_score": round(f_score, 1),
        "technical_score": round(t_score, 1),
        "analyst_score": round(a_score, 1),
        # fundamentals
        "peg": r(fund["peg"]),
        "roe_pct": r(fund["roe"] * 100, 1),
        "revenue_growth_pct": r(fund["revenue_growth"] * 100, 1),
        "operating_margin_pct": r(fund["operating_margin"] * 100, 1),
        "debt_to_equity": r(fund["debt_to_equity"], 1),
        "current_ratio": r(fund["current_ratio"]),
        "interest_coverage": r(fund["interest_coverage"], 1),
        "share_count_change_pct": r((fund["share_count_change"] or 0) * 100, 2)
                                  if fund["share_count_change"] is not None else None,
        "consistently_profitable": fund["consistently_profitable"],
        "margin_volatility": r(fund["margin_volatility"], 3),
        "trailing_pe": r(info.get("trailingPE"), 1),
        "forward_pe": r(info.get("forwardPE"), 1),
        # technicals
        "ma50": r(last["ma50"]), "ma200": r(last["ma200"]),
        "rsi": r(last["rsi"], 1),
        "macd": r(last["macd"], 3), "macd_signal": r(last["macd_signal"], 3),
        "rel_strength_pct": r(last["rel_strength"] * 100, 1) if pd.notna(last["rel_strength"]) else None,
        "atr": r(last["atr"]),
        "volatility": r(last["volatility"]),
        "beta": r(b),
        "return_1y_pct": r(ret_1y, 1),
        "from_52w_high_pct": r((price / hi52 - 1) * 100, 1),
        "from_52w_low_pct": r((price / lo52 - 1) * 100, 1),
        "pivot": pivots["pivot"] if pivots else None,
        "support_1": pivots["s1"] if pivots else None,
        "support_2": pivots["s2"] if pivots else None,
        "resistance_1": pivots["r1"] if pivots else None,
        "fib_nearest": f"{fib[0]} (${fib[1]})" if fib else None,
        # analyst / ownership / other
        "analyst_target": r(target),
        "analyst_upside_pct": r(upside * 100, 1) if upside is not None else None,
        "analyst_count": n_analysts,
        "sector_etf_return_1y_pct": etf_ret,
        "beats_sector_etf": (ret_1y > etf_ret) if (ret_1y is not None and etf_ret is not None) else None,
        "short_float_pct": r(short * 100, 1) if short is not None else None,
        "dividend_yield_pct": div_yield,
        "payout_ratio_pct": payout,
        "institutional_pct": r(inst * 100, 1) if inst is not None else None,
        "insider_pct": r(insider * 100, 1) if insider is not None else None,
        "market_cap_bucket": _market_cap_bucket(info.get("marketCap")),
        "macro_sensitivity": config.MACRO_SENSITIVITY_MAP.get(sector, "Unknown"),
        # flags
        "flag_cyclical": _is_cyclical(info.get("industry")),
        "flag_low_liquidity": low_liquidity,
        "flag_suspicious_data": suspicious,
        "flag_price_mismatch": price_mismatch,
        "flag_high_short": short is not None and short > config.SHORT_INTEREST_WARNING,
        "flag_risky_payout": payout is not None and div_yield > 0 and payout > config.PAYOUT_RATIO_WARNING * 100,
        "flag_overbought": pd.notna(last["rsi"]) and last["rsi"] > config.TECH_RSI_OVERBOUGHT,
        "flag_strong_institutional": inst is not None and inst > config.STRONG_INSTITUTIONAL_OWNERSHIP,
    }
    return "ok", row


def add_sector_pe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pe = pd.to_numeric(df["trailing_pe"], errors="coerce")
    df["sector_median_pe"] = pe.groupby(df["sector"]).transform("median").round(1)
    df["pe_vs_sector"] = [
        "N/A" if pd.isna(p) or pd.isna(m) else ("cheaper than sector" if p < m else "pricier than sector")
        for p, m in zip(pe, df["sector_median_pe"])
    ]
    return df


def run_screen(capital: float, max_weight_pct: float, cash_reserve_pct: float,
               progress=None, cache_dir=None) -> ScreenResult:
    universe = data.get_sp500_constituents(cache_dir)
    tickers = universe["ticker"].tolist()
    log.info("Universe: %d S&P 500 tickers", len(tickers))

    etfs = list(config.SECTOR_ETF_MAP.values())
    prices = data.download_prices(tickers + [config.BENCHMARK] + etfs, period=config.PRICE_HISTORY_PERIOD)
    if config.BENCHMARK not in prices:
        raise RuntimeError("Could not download benchmark prices; Yahoo may be unreachable.")
    bench_close = prices[config.BENCHMARK]["Close"]

    etf_returns = {}
    for sector, etf in config.SECTOR_ETF_MAP.items():
        if etf in prices:
            c = prices[etf]["Close"].tail(252)
            etf_returns[sector] = round((c.iloc[-1] / c.iloc[0] - 1) * 100, 1)

    stats: Counter = Counter()
    rows = []
    with cf.ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as ex:
        futures = {ex.submit(analyze_ticker, t, prices.get(t), bench_close, etf_returns): t for t in tickers}
        for fut in cf.as_completed(futures):
            status, row = fut.result()
            stats[status] += 1
            if row:
                rows.append(row)
            if progress:
                progress(futures[fut], status, row)

    if not rows:
        return ScreenResult(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), capital, stats)

    candidates = add_sector_pe(pd.DataFrame(rows)).sort_values("score", ascending=False).reset_index(drop=True)
    selected = portfolio.select_top(candidates, config.MAX_POSITIONS, config.MAX_PER_SECTOR)
    investable = capital * (1 - cash_reserve_pct / 100)
    positions, leftover = portfolio.size_positions(selected, investable, max_weight_pct)
    return ScreenResult(candidates, selected, positions, leftover, stats)
