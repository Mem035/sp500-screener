# S&P 500 Hybrid Stock Screener & Backtester

A modular Python CLI that screens S&P 500 constituents using fundamental, trend-following technical, and analyst consensus signals, sizes a sector-capped portfolio with ATR-based risk levels, and evaluates the strategy with a monthly-rebalanced backtest.

> **Disclaimer:** This project is a quantitative screening and research tool, **not** investment advice. Market data is fetched from Yahoo Finance via `yfinance` and may be delayed, incomplete, or inaccurate. Past performance does not guarantee future results.

---

## Features

- **Soft filtering & continuous scoring** — only clearly unsuitable companies are filtered out (`PEG`, revenue growth, `ROE`, operating margin); everything else is scored continuously on a `0–100` scale without cliff effects.
- **Three-pillar composite score (`60%` Fundamental / `30%` Technical / `10%` Analyst)** — separates analyst target upside from technical indicators and avoids contradictory technical signals.
- **Data-quality & rate-limit resilience** — bulk OHLCV downloads in chunks, exponential backoff on `YFRateLimitError`, CIK-based deduplication of dual share classes (`GOOG`/`GOOGL`, `FOX`/`FOXA`), `trailingPegRatio` fallback, dividend yield computed from `dividendRate / price`, and multiplicative penalties for suspicious metrics, low liquidity, or price mismatches.
- **Portfolio construction** — sector-capped top `N` (default: 10 names, max 2 per GICS sector), score-tilted inverse-volatility weighting with cap redistribution, whole-share greedy cash allocation (plus optional fractional mode), and `2.5 × ATR(14)` stop-loss / `2:1` reward-to-risk targets.
- **Causal backtest engine** — monthly or quarterly rebalance (signal at month-end close, execution at next day's open), configurable transaction costs (`10 bps` per side), low-turnover hold buffer (keep held names while they stay in the top 30), no-trade band, optional intraday ATR stops, and explicit separation between point-in-time and look-ahead-biased variants.

---

## Quick Start

Requires Python 3.10+.

```bash
git clone <https://github.com/Mem035/sp500-screener>
cd stock-screener

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Run the interactive menu

```bash
python main.py
```

### Run directly from the CLI

```bash
# Scan the S&P 500 and size a $10,000 portfolio
python main.py screen --capital 10000 --max-weight 15 --cash-reserve 10

# Run a 5-year backtest (includes monthly, low-turnover buffer, quarterly, and benchmark variants)
python main.py backtest --years 5
```

Outputs are written to `results/` (`screen_YYYY-MM-DD.csv`, `positions_YYYY-MM-DD.csv`, `backtest_5y_metrics.csv`, `backtest_5y_equity_curves.csv`, `backtest_5y_equity_curves.png`, `backtest_5y_summary.md`).

### Run unit tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

---

## Scoring Overview

All weights and thresholds live in [`config.py`](config.py).

| Pillar | Weight | Inputs |
| --- | ---: | --- |
| **Fundamental** | 60% | PEG (20%), Revenue Growth (20%), ROE (15%), Operating Margin (10%), Debt/Equity (10%), Interest Coverage (10%), Share Count Change / Buybacks (10%), Current Ratio (5%) |
| **Technical** | 30% | Trend-following: MA50 vs MA200 (±15), Price vs MA200 (±10), MACD vs Signal (±10), 12-1m Relative Strength vs SPY (±10), RSI pullback in uptrend (+10) / overbought (-15) / falling knife (-5) |
| **Analyst** | 10% | Mean target upside (requires ≥ 3 covering analysts; otherwise neutral 50) |

Data-quality multipliers are applied after combining the three pillars:
- Suspicious metrics (`ROE > 150%`, `operating margin > 70%`, or `PEG < 0.05`): `× 0.70`
- Low liquidity (`avg volume < 500,000`): `× 0.85`
- Price mismatch (`> 2%` between `info` and latest close): `× 0.90`

---

## 5-Year Backtest Results (2021-12-20 to 2026-12-18)

Covers a full market cycle including the 2022 bear market.

- **Universe:** 500 current S&P 500 members (deduplicated by CIK)
- **Rules:** Top 10 names, max 2 per GICS sector, month-end close signal → next day's open execution, `10 bps` cost per side, `4%` risk-free rate for Sharpe.

| Strategy | Total Return | CAGR | Volatility | Sharpe | Max Drawdown | Months Beating SPY | Annual Turnover | Stops Hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Technical score (monthly) | 25.1% | 4.6% | 18.5% | 0.12 | -37.3% | 43% | 1083% | — |
| Technical score (hold buffer top 30) | 47.2% | 8.0% | 18.5% | 0.30 | -34.8% | 42% | 962% | — |
| **Technical score (quarterly + top 30 buffer)** | **93.7%** | **14.2%** | 19.1% | **0.58** | -32.5% | 48% | **343%** | — |
| Technical score + ATR stops | 9.9% | 1.9% | 13.9% | -0.08 | -34.4% | 40% | 866% | 270 |
| *Hybrid (today's fundamentals — BIASED)* | *471.1%* | *41.8%* | *23.0%* | *1.46* | *-26.9%* | *68%* | *444%* | — |
| *Hybrid + ATR stops (BIASED)* | *206.2%* | *25.1%* | *18.7%* | *1.08* | *-25.2%* | *57%* | *502%* | *238* |
| Equal-weight current S&P 500 | 87.5% | 13.4% | 16.9% | 0.60 | -19.8% | 55% | 1% | — |
| SPY buy & hold | 70.9% | 11.3% | 17.6% | 0.47 | -24.5% | — | — | — |

![5-Year Backtest Equity Curves](docs/backtest_5y_equity_curves.png)

### Key Takeaways & Limitations

1. **Churn kills monthly rebalancing:** Full monthly re-ranking generated `1083%` annual turnover and returned only `+25.1%` over 5 years (`0.12` Sharpe) — badly trailing `SPY` (`+70.9%`). Keeping existing holdings while they stay in the top 30 and rebalancing quarterly cut annual turnover to `343%` and lifted 5-year return to `+93.7%` (`14.2%` CAGR, `0.58` Sharpe), beating both `SPY` and the equal-weight current S&P 500 on total return (though with deeper concentration drawdown: `-32.5%` vs `-24.5%`).
2. **Look-ahead bias in the Hybrid variant:** Yahoo Finance only exposes *current* fundamental snapshots, not historical point-in-time financials. The Hybrid curve (`+471.1%`) selects past holdings using today's known winners — it is explicitly labeled `BIASED` and should be treated only as an optimistic upper bound.
3. **Survivorship bias:** The universe consists of *today's* S&P 500 members. Notice that **Equal-weight current S&P 500** returned `+87.5%` vs `SPY`'s `+70.9%` over the same period; part of that gap reflects survivorship bias (companies dropped from the index are absent).
4. **ATR stops:** Using `2.5 × ATR(14)` stops lowered volatility (`13.9%` vs `18.5%`), but triggered `270` exits over five years and reduced total return to `+9.9%` (`-0.08` Sharpe) due to whipsaws during normal pullbacks.

---

## Project Structure

```text
stock-screener/
├── config.py                  # All weights, thresholds, and reference maps
├── main.py                    # CLI & interactive menu
├── screener/
│   ├── data.py                # S&P 500 list, bulk price download, retry/backoff
│   ├── indicators.py          # Causal technical indicators (SMA, RSI, MACD, ATR, beta, pivots)
│   ├── scoring.py             # Hard filter, fundamental/technical/analyst/composite scoring
│   ├── portfolio.py           # Sector cap, inverse-vol sizing, ATR stops
│   ├── screen.py              # Live S&P 500 screening pipeline
│   ├── backtest.py            # Monthly-rebalanced backtest engine & metrics
│   ├── study.py               # Multi-variant backtest runner, CSV & chart export
│   └── report.py              # Console tables & CSV output
├── tests/                     # 40 unit tests (no network required)
├── docs/                      # Backtest chart for README
├── requirements.txt
├── requirements-dev.txt
├── LICENSE
└── .github/workflows/tests.yml
```

---

## License

[MIT](LICENSE)
