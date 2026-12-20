"""Data access: S&P 500 constituents, bulk prices, per-ticker fundamentals."""
from __future__ import annotations

import logging
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

import config

log = logging.getLogger(__name__)

try:  # yfinance >= 0.2.54
    from yfinance.exceptions import YFRateLimitError
except ImportError:  # pragma: no cover
    class YFRateLimitError(Exception):
        pass


class RateLimited(Exception):
    """Raised when Yahoo keeps rate-limiting after all retries."""


def with_retry(fn, what: str = "request"):
    """Call fn() with exponential backoff on rate limits and transient errors."""
    last = None
    for attempt in range(config.REQUEST_RETRIES):
        try:
            return fn()
        except YFRateLimitError as e:
            last = e
            delay = config.RETRY_BASE_DELAY_SEC * 2 ** attempt
            log.debug("Rate limited on %s, retrying in %.0fs", what, delay)
            time.sleep(delay)
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e
            time.sleep(config.RETRY_BASE_DELAY_SEC)
    if isinstance(last, YFRateLimitError):
        raise RateLimited(what) from last
    raise last


def get_sp500_constituents(cache_dir: Path | None = None) -> pd.DataFrame:
    """Ticker, name and GICS sector from Wikipedia (cached copy as fallback)."""
    cache = Path(cache_dir) / "sp500_constituents.csv" if cache_dir else None
    try:
        html = requests.get(config.SP500_WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
        table = pd.read_html(StringIO(html))[0]
        # Multiple share classes (GOOG/GOOGL, FOX/FOXA, NWS/NWSA) share one CIK:
        # keep only the first so one company cannot take two slots.
        if "CIK" in table.columns:
            table = table.drop_duplicates(subset="CIK", keep="first")
        df = pd.DataFrame({
            "ticker": table["Symbol"].str.replace(".", "-", regex=False),
            "name": table["Security"],
            "gics_sector": table["GICS Sector"],
        })
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index=False)
        return df
    except Exception as e:
        if cache and cache.exists():
            log.warning("Could not fetch S&P 500 list (%s); using cached copy", e)
            return pd.read_csv(cache)
        raise


def download_prices(tickers: list[str], *, period: str | None = None,
                    start=None, end=None) -> dict[str, pd.DataFrame]:
    """Bulk OHLCV download in chunks. Returns {ticker: DataFrame}.

    One bulk request per chunk is far lighter on Yahoo's rate limits than
    one history() call per ticker.
    """
    out: dict[str, pd.DataFrame] = {}
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), config.DOWNLOAD_CHUNK_SIZE):
        chunk = tickers[i:i + config.DOWNLOAD_CHUNK_SIZE]
        raw = with_retry(lambda: yf.download(
            chunk, period=period, start=start, end=end, auto_adjust=True,
            group_by="ticker", threads=True, progress=False,
        ), what=f"price chunk {i // config.DOWNLOAD_CHUNK_SIZE + 1}")
        if raw is None or raw.empty:
            continue
        for t in chunk:
            if isinstance(raw.columns, pd.MultiIndex):
                if t not in raw.columns.get_level_values(0):
                    continue
                df = raw[t]
            else:
                df = raw
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            if len(df):
                df.index = pd.DatetimeIndex(df.index).tz_localize(None)
                out[t] = df
    missing = len(tickers) - len(out)
    if missing:
        log.warning("No price data for %d of %d tickers", missing, len(tickers))
    return out


def _row(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            s = pd.to_numeric(df.loc[n], errors="coerce")
            if isinstance(s, pd.DataFrame):
                s = s.iloc[0]
            return s
    return None


def statement_metrics(income: pd.DataFrame, balance: pd.DataFrame) -> dict:
    """Interest coverage, share-count change and margin stability from statements.

    Columns are fiscal years, most recent first (yfinance convention).
    """
    out = {"interest_coverage": None, "share_count_change": None,
           "consistently_profitable": None, "margin_volatility": None}

    op_inc = _row(income, ["Operating Income", "EBIT"])
    interest = _row(income, ["Interest Expense", "Interest Expense Non Operating"])
    if op_inc is not None and interest is not None:
        oi, ie = op_inc.iloc[0], interest.iloc[0]
        if pd.notna(oi) and pd.notna(ie) and ie != 0:
            out["interest_coverage"] = abs(oi / ie)

    revenue = _row(income, ["Total Revenue"])
    net = _row(income, ["Net Income"])
    if revenue is not None:
        if net is not None:
            m = (net / revenue).dropna().head(3)
            if len(m) >= 3:
                out["consistently_profitable"] = bool((m > 0).all())
        if op_inc is not None:
            om = (op_inc / revenue).dropna().head(4)
            if len(om) >= 3:
                out["margin_volatility"] = float(om.std())

    shares = _row(balance, ["Ordinary Shares Number", "Share Issued"])
    if shares is not None:
        s = shares.dropna()
        if len(s) >= 2 and s.iloc[1]:
            out["share_count_change"] = float((s.iloc[0] - s.iloc[1]) / s.iloc[1])
    return out


def fetch_info(ticker: str) -> dict:
    info = with_retry(lambda: yf.Ticker(ticker).info, what=f"{ticker} info")
    return info or {}


def fetch_statements(ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = yf.Ticker(ticker)
    income = with_retry(lambda: t.income_stmt, what=f"{ticker} income statement")
    balance = with_retry(lambda: t.balance_sheet, what=f"{ticker} balance sheet")
    return income, balance
