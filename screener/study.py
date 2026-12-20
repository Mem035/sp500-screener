"""Backtest study: compares the strategy variants against benchmarks."""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

import config
from . import backtest as bt
from . import data, scoring

log = logging.getLogger(__name__)


def run_study(years: int, output_dir: Path, fundamentals_csv: Path | None = None,
              top_n: int = config.MAX_POSITIONS) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    universe = data.get_sp500_constituents(output_dir)
    sectors = dict(zip(universe["ticker"], universe["gics_sector"]))
    end = pd.Timestamp(date.today())
    start = end - pd.DateOffset(years=years)
    fetch_start = start - pd.Timedelta(days=config.BACKTEST_WARMUP_DAYS)

    log.info("Downloading prices %s -> %s for %d tickers", fetch_start.date(), end.date(), len(universe))
    prices = data.download_prices(universe["ticker"].tolist() + [config.BENCHMARK],
                                  start=fetch_start.date().isoformat(), end=(end + pd.Timedelta(days=1)).date().isoformat())
    bench = prices.pop(config.BENCHMARK)["Close"]
    start = bench.index[bench.index >= start][0]
    end = bench.index[-1]

    log.info("Computing indicators for %d tickers", len(prices))
    panel = bt.Panel(prices, bench)
    settings = bt.BacktestSettings(top_n=top_n)
    buffer_settings = bt.BacktestSettings(top_n=top_n, hold_buffer=config.HOLD_BUFFER_RANK, rebalance_band=0.02)
    quarterly_buffer = bt.BacktestSettings(top_n=top_n, hold_buffer=config.HOLD_BUFFER_RANK,
                                           rebalance_months=config.LOW_TURNOVER_REBALANCE_MONTHS, rebalance_band=0.02)
    stop_settings = bt.BacktestSettings(top_n=top_n, use_stops=True)

    cache: dict = {}

    def tech(sig):
        if sig not in cache:
            cache[sig] = panel.technical_scores_at(sig)
        return cache[sig]

    def all_members(sig):
        valid = panel.close.loc[sig].dropna().index
        return pd.Series(1.0, index=valid)

    runs = [
        bt.run_backtest("Technical score (monthly)", panel, tech, sectors, start, end, settings),
        bt.run_backtest(f"Technical score (hold buffer top {config.HOLD_BUFFER_RANK})", panel, tech, sectors,
                        start, end, buffer_settings),
        bt.run_backtest(f"Technical score (quarterly + top {config.HOLD_BUFFER_RANK} buffer)", panel, tech, sectors,
                        start, end, quarterly_buffer),
        bt.run_backtest("Technical score + ATR stops", panel, tech, sectors, start, end, stop_settings),
    ]

    if fundamentals_csv and Path(fundamentals_csv).exists():
        fund = pd.read_csv(fundamentals_csv).set_index("ticker")["fundamental_score"]
        w = config.COMPOSITE_WEIGHTS
        wf, wt = w["fundamental"], w["technical"]

        def hybrid(sig):
            t = tech(sig)
            common = t.index.intersection(fund.index)
            return (fund.loc[common] * wf + t.loc[common] * wt) / (wf + wt)

        runs.append(bt.run_backtest("Hybrid (today's fundamentals - BIASED)", panel, hybrid, sectors,
                                    start, end, settings))
        runs.append(bt.run_backtest("Hybrid + ATR stops (BIASED)", panel, hybrid, sectors,
                                    start, end, stop_settings))

    runs.append(bt.run_backtest("Equal-weight current S&P 500", panel, all_members, sectors, start, end,
                                bt.BacktestSettings(equal_weight=True, cost_bps=0)))
    runs.append(bt.buy_and_hold(f"{config.BENCHMARK} buy & hold", bench, start, end))

    table = pd.DataFrame([bt.metrics(r, bench) for r in runs])
    curves = {r.name: r.equity for r in runs}
    tag = f"{years}y"
    pd.DataFrame(curves).to_csv(output_dir / f"backtest_{tag}_equity_curves.csv")
    table.to_csv(output_dir / f"backtest_{tag}_metrics.csv", index=False)

    holdings = runs[1].holdings
    pd.DataFrame([{"execution_date": d.date(), "tickers": " ".join(t)} for d, t in holdings.items()]) \
        .to_csv(output_dir / f"backtest_{tag}_holdings_buffer.csv", index=False)

    _plot(curves, output_dir / f"backtest_{tag}_equity_curves.png", start, end)
    _write_markdown(table, output_dir / f"backtest_{tag}_summary.md", start, end, len(prices), top_n)
    return table, curves


def _plot(curves: dict, path: Path, start, end):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed; skipping chart")
        return
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, eq in curves.items():
        eq = eq.dropna()
        style = "--" if "buy & hold" in name or "Equal-weight" in name else "-"
        ax.plot(eq.index, eq / eq.iloc[0] * 100, style, label=name, linewidth=1.6)
    ax.set_title(f"Growth of 100 ({start.date()} - {end.date()}, 10 bps costs)")
    ax.set_ylabel("Portfolio value (start = 100)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _write_markdown(table: pd.DataFrame, path: Path, start, end, n_tickers: int, top_n: int):
    lines = [
        f"# Backtest summary ({start.date()} to {end.date()})",
        "",
        f"- Universe: {n_tickers} current S&P 500 members (survivorship bias: today's members only)",
        f"- Top {top_n} names, max {config.MAX_PER_SECTOR} per GICS sector (monthly or quarterly rebalance)",
        f"- Signal at month-end close, execution at next open, {config.TRANSACTION_COST_BPS} bps per side",
        f"- Sharpe uses a {config.RISK_FREE_RATE:.0%} risk-free rate",
        "",
        table.to_markdown(index=False) if _has_tabulate() else table.to_string(index=False),
        "",
        "Strategies marked BIASED use fundamentals as of today, which were not known at the",
        "time of each historical decision. Treat them as an optimistic upper bound.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
