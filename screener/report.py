"""Console output and CSV export for the live screen."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

import config
from .screen import ScreenResult

LINE = "=" * 88
THIN = "-" * 88

FLAG_LABELS = {
    "flag_cyclical": "CYCLICAL",
    "flag_low_liquidity": "LOW LIQUIDITY",
    "flag_suspicious_data": "SUSPICIOUS DATA",
    "flag_price_mismatch": "PRICE MISMATCH",
    "flag_high_short": "HIGH SHORT",
    "flag_risky_payout": "RISKY PAYOUT",
    "flag_overbought": "RSI OVERBOUGHT",
}


def _v(x, suffix="", prefix="", nd=None):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "N/A"
    if nd is not None and isinstance(x, (int, float)):
        x = round(x, nd)
    return f"{prefix}{x}{suffix}"


def flags(row) -> list[str]:
    return [label for col, label in FLAG_LABELS.items() if bool(row.get(col))]


def banner():
    print(f"""
{LINE}
  S&P 500 HYBRID STOCK SCREENER
{LINE}
  Fundamental score (60%) + technical score (30%) + analyst upside (10%)
  Soft filtering: only clearly unsuitable companies are removed; the rest is scored.
  Positions: score-tilted inverse-volatility weights, sector cap, ATR-based stops.

  DISCLAIMER: This is a quantitative screening tool, not investment advice.
  Data comes from Yahoo Finance via yfinance and may be delayed or wrong.
  Past performance does not guarantee future results. Do your own research.
{LINE}""")


def progress_line(ticker, status, row):
    if row:
        f = flags(row)
        tail = f" | {', '.join(f)}" if f else ""
        print(f"[+] {ticker:<6} score {row['score']:>5} | fund {row['fundamental_score']:>5} "
              f"| tech {row['technical_score']:>5}{tail}")
    elif status in ("rate_limited", "error"):
        print(f"[!] {ticker:<6} {status}")


def print_stats(stats):
    print(f"\n{THIN}\nScan summary: " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))
    if stats.get("rate_limited"):
        print("[!] Some tickers were rate-limited by Yahoo. Re-run later or lower MAX_WORKERS in config.py.")
    if stats.get("filtered_missing_data", 0) > 300:
        print("[!] Most tickers are missing core fundamentals; Yahoo may have changed its fields.")


def _table(df: pd.DataFrame, title: str):
    print(f"\n{LINE}\n{title}\n{LINE}")
    print(f"{'#':<3} {'Ticker':<7} {'Score':>6} {'Fund':>6} {'Tech':>6} {'Price':>10}  Sector")
    print(THIN)
    for i, (_, r) in enumerate(df.iterrows(), 1):
        print(f"{i:<3} {r['ticker']:<7} {r['score']:>6} {r['fundamental_score']:>6} "
              f"{r['technical_score']:>6} {r['price']:>10.2f}  {r['sector']}")


def detail(r):
    print(f"\n{THIN}\n{r['ticker']} - {r['name']} | {r['sector']} / {r['industry']} | {r['market_cap_bucket']}")
    print(f"Score {r['score']}  (fundamental {r['fundamental_score']}, technical {r['technical_score']}, "
          f"analyst {r['analyst_score']})")
    f = flags(r)
    if f:
        print(f"Warnings: {', '.join(f)}")
    print("  Fundamentals")
    print(f"    PEG {_v(r['peg'])} | ROE {_v(r['roe_pct'], '%')} | Revenue growth {_v(r['revenue_growth_pct'], '%')}"
          f" | Op. margin {_v(r['operating_margin_pct'], '%')}")
    print(f"    Debt/Equity {_v(r['debt_to_equity'], '%')} | Current ratio {_v(r['current_ratio'])}"
          f" | Interest coverage {_v(r['interest_coverage'], 'x')}")
    sc = r['share_count_change_pct']
    sc_txt = "N/A" if sc is None or pd.isna(sc) else (f"{sc}% (buyback)" if sc < 0 else f"+{sc}% (dilution)")
    print(f"    Share count change {sc_txt} | Profitable 3y: {_v(r['consistently_profitable'])}")
    print(f"    P/E trailing/forward {_v(r['trailing_pe'])} / {_v(r['forward_pe'])}"
          f" | Sector median P/E {_v(r['sector_median_pe'])} -> {r['pe_vs_sector']}")
    print("  Technicals")
    print(f"    RSI {_v(r['rsi'])} | MACD {_v(r['macd'])} vs signal {_v(r['macd_signal'])}"
          f" | MA50 {_v(r['ma50'])} / MA200 {_v(r['ma200'])}")
    print(f"    Rel. strength vs SPY (12-1m) {_v(r['rel_strength_pct'], '%')} | Beta {_v(r['beta'])}"
          f" | Daily vol {_v(r['volatility'], '%')} | ATR {_v(r['atr'])}")
    print(f"    1y return {_v(r['return_1y_pct'], '%')} vs sector ETF {_v(r['sector_etf_return_1y_pct'], '%')}"
          f" | From 52w high {_v(r['from_52w_high_pct'], '%')}, low {_v(r['from_52w_low_pct'], '%')}")
    print(f"    Weekly pivot {_v(r['pivot'])} (S1 {_v(r['support_1'])}, S2 {_v(r['support_2'])},"
          f" R1 {_v(r['resistance_1'])}) | Fibonacci {_v(r['fib_nearest'])}")
    print("  Other")
    print(f"    Analyst target {_v(r['analyst_target'], prefix='$')} ({_v(r['analyst_upside_pct'], '%')},"
          f" {_v(r['analyst_count'])} analysts) | Short float {_v(r['short_float_pct'], '%')}")
    print(f"    Dividend {_v(r['dividend_yield_pct'], '%')} (payout {_v(r['payout_ratio_pct'], '%')})"
          f" | Institutions {_v(r['institutional_pct'], '%')} | Insiders {_v(r['insider_pct'], '%')}")
    print(f"    Macro: {r['macro_sensitivity']}")


def print_result(res: ScreenResult, capital: float, cash_reserve_pct: float, staged_weeks: int):
    print_stats(res.stats)
    if res.candidates.empty:
        print("\n[!] No stock passed the filters.")
        return
    _table(res.candidates.head(20), f"STEP 1: TOP 20 OF {len(res.candidates)} CANDIDATES")
    _table(res.selected, f"STEP 2: TOP {config.MAX_POSITIONS} WITH SECTOR CAP (max {config.MAX_PER_SECTOR} per sector)")
    print(f"\n{LINE}\nSTEP 3: DETAILED REPORTS\n{LINE}")
    for _, r in res.selected.iterrows():
        detail(r)

    pos = res.positions
    investable = capital * (1 - cash_reserve_pct / 100)
    print(f"\n{LINE}\nSTEP 4: POSITION SIZING\n{LINE}")
    print(f"Capital ${capital:,.2f} | Cash reserve ${capital - investable:,.2f} | Investable ${investable:,.2f}")
    print(f"{'Ticker':<7} {'Wt%':>5} {'Shares':>7} {'Amount':>12} {'Price':>10} {'Stop':>10} {'Stop%':>7} {'Target':>10}")
    print(THIN)
    for _, p in pos.iterrows():
        print(f"{p['ticker']:<7} {p['target_weight_pct']:>5} {p['shares']:>7} {p['allocation']:>12,.2f} "
              f"{p['price']:>10.2f} {p['stop_loss']:>10.2f} {p['stop_distance_pct']:>7} {p['take_profit']:>10.2f}")
    print(THIN)
    print(f"Invested ${pos['allocation'].sum():,.2f} | Unallocated (rounding / caps) ${res.uninvested_cash:,.2f}")
    print(f"Stops: entry - {config.STOP_ATR_MULTIPLE} x ATR({config.ATR_PERIOD}); "
          f"targets at {config.REWARD_RISK_RATIO:g}x the stop distance.")

    if staged_weeks > 1:
        print(f"\nSTAGED ENTRY over {staged_weeks} weeks")
        for _, p in pos.iterrows():
            print(f"  {p['ticker']:<7} ${p['allocation']:>11,.2f} total -> ${p['allocation'] / staged_weeks:>10,.2f} / week")


def save_csv(res: ScreenResult, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    cand = output_dir / f"screen_{stamp}.csv"
    pos = output_dir / f"positions_{stamp}.csv"
    res.candidates.to_csv(cand, index=False)
    res.positions.to_csv(pos, index=False)
    return cand, pos
