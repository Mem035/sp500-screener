"""Scoring: hard filter, fundamental, technical, analyst and composite scores."""
from __future__ import annotations

import math
from typing import Mapping

import config


def _num(x) -> float | None:
    """Convert to float, treating None/NaN/inf/non-numeric as missing."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def scale(value, worst: float, best: float) -> float | None:
    """Linearly map value to 0-100 (worst -> 0, best -> 100), clamped."""
    v = _num(value)
    if v is None:
        return None
    pct = (v - worst) / (best - worst) * 100
    return max(0.0, min(100.0, pct))


def passes_hard_filter(f: Mapping) -> tuple[bool, str]:
    """Remove only clearly unsuitable companies. Returns (passed, reason)."""
    peg, growth = _num(f.get("peg")), _num(f.get("revenue_growth"))
    roe, margin = _num(f.get("roe")), _num(f.get("operating_margin"))
    if None in (peg, growth, roe, margin):
        return False, "missing_data"
    if not 0 < peg <= config.MAX_PEG:
        return False, "peg"
    if growth < config.MIN_REVENUE_GROWTH:
        return False, "growth"
    if roe < config.MIN_ROE:
        return False, "roe"
    if margin < config.MIN_OPERATING_MARGIN:
        return False, "margin"
    return True, "ok"


def fundamental_score(f: Mapping) -> float:
    total = 0.0
    for name, (worst, best, weight) in config.FUNDAMENTAL_FACTORS.items():
        s = scale(f.get(name), worst, best)
        total += (50.0 if s is None else s) * weight
    return total


def technical_score(t: Mapping) -> float:
    """Trend-following technical score (0-100). Missing inputs add nothing."""
    score = 50.0
    close, ma50, ma200 = _num(t.get("close")), _num(t.get("ma50")), _num(t.get("ma200"))
    rsi_v = _num(t.get("rsi"))
    macd_v, macd_sig = _num(t.get("macd")), _num(t.get("macd_signal"))
    rel = _num(t.get("rel_strength"))

    uptrend = None
    if ma50 is not None and ma200 is not None:
        uptrend = ma50 > ma200
        score += config.TECH_TREND_POINTS if uptrend else -config.TECH_TREND_POINTS
    if close is not None and ma200 is not None:
        score += config.TECH_PRICE_VS_MA200_POINTS if close > ma200 else -config.TECH_PRICE_VS_MA200_POINTS
    if macd_v is not None and macd_sig is not None:
        score += config.TECH_MACD_POINTS if macd_v > macd_sig else -config.TECH_MACD_POINTS
    if rsi_v is not None:
        lo, hi = config.TECH_RSI_PULLBACK_RANGE
        if rsi_v > config.TECH_RSI_OVERBOUGHT:
            score += config.TECH_RSI_OVERBOUGHT_POINTS
        elif uptrend and lo <= rsi_v <= hi:
            score += config.TECH_RSI_PULLBACK_POINTS
        elif uptrend is False and rsi_v < config.TECH_RSI_OVERSOLD:
            score += config.TECH_RSI_FALLING_KNIFE_POINTS
    if rel is not None:
        if rel > config.TECH_REL_STRENGTH_THRESHOLD:
            score += config.TECH_REL_STRENGTH_POINTS
        elif rel < -config.TECH_REL_STRENGTH_THRESHOLD:
            score -= config.TECH_REL_STRENGTH_POINTS
    return max(0.0, min(100.0, score))


def analyst_score(upside, analyst_count) -> float:
    count = _num(analyst_count) or 0
    if count < config.MIN_ANALYST_COUNT:
        return 50.0
    s = scale(upside, *config.ANALYST_UPSIDE_RANGE)
    return 50.0 if s is None else s


def is_suspicious(f: Mapping) -> bool:
    """Values that are almost always data errors or one-off distortions."""
    roe, margin, peg = _num(f.get("roe")), _num(f.get("operating_margin")), _num(f.get("peg"))
    return (roe is not None and roe > 1.5) or (margin is not None and margin > 0.70) or \
           (peg is not None and peg < 0.05)


def composite_score(fund: float, tech: float, analyst: float, *, suspicious=False,
                    low_liquidity=False, price_mismatch=False) -> float:
    w = config.COMPOSITE_WEIGHTS
    score = fund * w["fundamental"] + tech * w["technical"] + analyst * w["analyst"]
    if suspicious:
        score *= config.SUSPICIOUS_DATA_PENALTY
    if low_liquidity:
        score *= config.LOW_LIQUIDITY_PENALTY
    if price_mismatch:
        score *= config.PRICE_MISMATCH_PENALTY
    return score
