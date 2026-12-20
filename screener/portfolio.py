"""Portfolio construction: sector-capped selection, sizing, stops."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config


def select_top(df: pd.DataFrame, n: int, max_per_sector: int,
               score_col: str = "score", sector_col: str = "sector") -> pd.DataFrame:
    """Highest scores first, at most `max_per_sector` names per sector."""
    ranked = df.sort_values(score_col, ascending=False)
    return ranked.groupby(sector_col, sort=False).head(max_per_sector).head(n)


def select_with_buffer(df: pd.DataFrame, held: set[str], n: int, max_per_sector: int,
                       hold_buffer: int, score_col: str = "score",
                       sector_col: str = "sector", ticker_col: str = "ticker") -> pd.DataFrame:
    """Low-turnover selection: keep held names while they stay in top `hold_buffer`.

    Only slots vacated by names falling outside `hold_buffer` are filled from
    the top of the ranking, still enforcing `max_per_sector`.
    """
    ranked = df.sort_values(score_col, ascending=False)
    top_buf = ranked.head(max(hold_buffer, n))
    chosen_idx = []
    chosen_tickers: set[str] = set()
    sector_counts: dict[str, int] = {}

    def _try_add(idx, row) -> bool:
        t = row[ticker_col]
        sec = row[sector_col]
        if t in chosen_tickers or sector_counts.get(sec, 0) >= max_per_sector:
            return False
        chosen_idx.append(idx)
        chosen_tickers.add(t)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        return True

    # 1. Keep currently held names that remain inside the buffer
    for idx, row in top_buf.iterrows():
        if len(chosen_idx) >= n:
            break
        if row[ticker_col] in held:
            _try_add(idx, row)

    # 2. Fill remaining slots from the top of the full ranking
    for idx, row in ranked.iterrows():
        if len(chosen_idx) >= n:
            break
        _try_add(idx, row)

    return ranked.loc[chosen_idx]


def allocate_weights(scores, vols, max_weight: float) -> np.ndarray:
    """Score-tilted inverse-volatility weights with a per-name cap.

    weight_i ~ score_i / vol_i. Weight above the cap is redistributed
    proportionally to the uncapped names. If n * max_weight < 1 the
    weights cannot sum to 1 and the remainder stays in cash.
    """
    scores = np.asarray(scores, dtype=float)
    vols = np.asarray(vols, dtype=float)
    n = len(scores)
    if n == 0:
        return np.array([])
    vols = np.where(np.isfinite(vols), vols, 2.0)
    vols = np.clip(vols, *config.VOL_CLIP_PCT)
    raw = np.clip(np.nan_to_num(scores), 1e-9, None) / vols
    w = raw / raw.sum()

    capped = np.zeros(n, dtype=bool)
    for _ in range(n):
        over = (w > max_weight + 1e-12) & ~capped
        if not over.any():
            break
        capped |= over
        w[capped] = max_weight
        free = ~capped
        remaining = 1.0 - w[capped].sum()
        if not free.any() or remaining <= 0:
            break
        w[free] = raw[free] / raw[free].sum() * remaining
    return w


def stop_levels(price: float, atr_value: float | None, vol_pct: float | None) -> tuple[float, float]:
    """ATR-based stop-loss and a take-profit at REWARD_RISK_RATIO x risk.

    Falls back to 1.5x daily volatility * sqrt(10) (about two weeks of
    noise) when ATR is unavailable.
    """
    if atr_value is not None and np.isfinite(atr_value) and atr_value > 0:
        risk = config.STOP_ATR_MULTIPLE * atr_value
    else:
        vol = vol_pct if vol_pct is not None and np.isfinite(vol_pct) else 2.0
        risk = price * vol / 100 * 1.5 * math.sqrt(10)
    risk = min(risk, price * 0.5)
    stop = price - risk
    take = price + config.REWARD_RISK_RATIO * risk
    return round(stop, 2), round(take, 2)


def size_positions(selected: pd.DataFrame, capital: float, max_weight_pct: float,
                   fractional: bool = False) -> tuple[pd.DataFrame, float]:
    """Position sizes. Returns (positions, uninvested_cash).

    With whole shares, flooring leaves cash behind (badly so for small
    accounts and expensive stocks). A greedy pass then buys one more share
    of the most under-weight name that still fits the cash and the cap.
    """
    if selected.empty or capital <= 0:
        return pd.DataFrame(), capital
    weights = allocate_weights(selected["score"], selected["volatility"], max_weight_pct / 100)
    prices = selected["price"].to_numpy(dtype=float)
    targets = capital * weights
    if fractional:
        shares = np.where(prices > 0, np.floor(targets / prices * 1e4) / 1e4, 0.0)
    else:
        shares = np.where(prices > 0, np.floor(targets / prices), 0.0)
        cap_value = capital * max_weight_pct / 100
        cash = capital - float((shares * prices).sum())
        while True:
            fits = (prices <= cash) & ((shares + 1) * prices <= cap_value) & (prices > 0)
            if not fits.any():
                break
            shortfall = np.where(fits, (targets - shares * prices) / np.maximum(targets, 1e-9), -np.inf)
            i = int(np.argmax(shortfall))
            shares[i] += 1
            cash -= prices[i]

    rows = []
    for w, n, (_, r) in zip(weights, shares, selected.iterrows()):
        price = r["price"]
        stop, take = stop_levels(price, r.get("atr"), r.get("volatility"))
        rows.append({
            "ticker": r["ticker"],
            "sector": r["sector"],
            "price": price,
            "target_weight_pct": round(w * 100, 1),
            "shares": n if fractional else int(n),
            "allocation": round(n * price, 2),
            "score": r["score"],
            "fundamental_score": r["fundamental_score"],
            "technical_score": r["technical_score"],
            "beta": r.get("beta"),
            "volatility": r.get("volatility"),
            "stop_loss": stop,
            "take_profit": take,
            "stop_distance_pct": round((stop / price - 1) * 100, 1) if price > 0 else None,
        })
    positions = pd.DataFrame(rows)
    return positions, round(capital - positions["allocation"].sum(), 2)
