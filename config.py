"""Central configuration for the screener and the backtest.

Every threshold and weight lives here so the strategy can be tuned
without touching the logic.
"""

# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
BENCHMARK = "SPY"
PRICE_HISTORY_PERIOD = "2y"     # enough for MA200 + 12-month momentum
DOWNLOAD_CHUNK_SIZE = 100       # tickers per bulk price request
MAX_WORKERS = 8                 # parallel fundamental requests (keep low: Yahoo rate-limits)
REQUEST_RETRIES = 4
RETRY_BASE_DELAY_SEC = 2.0      # exponential backoff: 2, 4, 8, 16 s

# --------------------------------------------------------------------------
# Hard filters: only obviously unsuitable companies are removed here.
# Everything else is handled by the continuous score (no cliff effects).
# --------------------------------------------------------------------------
MAX_PEG = 3.0
MIN_REVENUE_GROWTH = 0.03
MIN_ROE = 0.03
MIN_OPERATING_MARGIN = 0.03

# --------------------------------------------------------------------------
# Fundamental score
# name: (worst_value, best_value, weight)
# Values are linearly mapped to 0-100 between worst and best and clamped.
# worst > best means "lower is better" (e.g. PEG, debt).
# Missing optional values get a neutral 50.
# --------------------------------------------------------------------------
FUNDAMENTAL_FACTORS = {
    "peg":                 (3.0, 0.5, 0.20),
    "roe":                 (0.0, 0.40, 0.15),
    "revenue_growth":      (0.0, 0.30, 0.20),
    "operating_margin":    (0.0, 0.35, 0.10),
    "debt_to_equity":      (250.0, 0.0, 0.10),   # Yahoo reports this in percent
    "current_ratio":       (0.8, 2.5, 0.05),
    "interest_coverage":   (2.0, 15.0, 0.10),
    "share_count_change":  (0.03, -0.03, 0.10),  # buybacks are rewarded
}

# Analyst upside: (worst, best). Ignored (neutral) with too few analysts.
ANALYST_UPSIDE_RANGE = (-0.10, 0.30)
MIN_ANALYST_COUNT = 3

# Composite score weights (must sum to 1)
COMPOSITE_WEIGHTS = {"fundamental": 0.60, "technical": 0.30, "analyst": 0.10}

# --------------------------------------------------------------------------
# Technical score (base 50, clamped to 0-100). Trend-following logic:
# reward established uptrends, reward pullbacks *inside* uptrends,
# penalise overbought and falling-knife situations.
# --------------------------------------------------------------------------
TECH_TREND_POINTS = 15           # MA50 above / below MA200
TECH_PRICE_VS_MA200_POINTS = 10
TECH_MACD_POINTS = 10
TECH_RSI_OVERBOUGHT = 75
TECH_RSI_OVERBOUGHT_POINTS = -15
TECH_RSI_PULLBACK_RANGE = (40, 55)
TECH_RSI_PULLBACK_POINTS = 10
TECH_RSI_OVERSOLD = 30
TECH_RSI_FALLING_KNIFE_POINTS = -5
TECH_REL_STRENGTH_THRESHOLD = 0.10   # 12-1 month return vs benchmark
TECH_REL_STRENGTH_POINTS = 10

# --------------------------------------------------------------------------
# Data-quality penalties (multiplicative)
# --------------------------------------------------------------------------
SUSPICIOUS_DATA_PENALTY = 0.70
LOW_LIQUIDITY_PENALTY = 0.85
PRICE_MISMATCH_PENALTY = 0.90
MIN_AVG_DAILY_VOLUME = 500_000
PRICE_MISMATCH_THRESHOLD = 0.02

# Informational flags
SHORT_INTEREST_WARNING = 0.20
PAYOUT_RATIO_WARNING = 0.70
STRONG_INSTITUTIONAL_OWNERSHIP = 0.70
CYCLICAL_KEYWORDS = [
    "Semiconductor", "Steel", "Auto", "Airline", "Oil", "Gas", "Shipping",
    "Copper", "Aluminum", "Chemical", "Mining", "Homebuilding", "Paper",
    "Memory", "Machinery", "Marine",
]

# --------------------------------------------------------------------------
# Portfolio construction
# --------------------------------------------------------------------------
MAX_POSITIONS = 10
MAX_PER_SECTOR = 2
DEFAULT_MAX_WEIGHT_PCT = 15.0
DEFAULT_CASH_RESERVE_PCT = 10.0
STAGED_ENTRY_WEEKS = 4
VOL_CLIP_PCT = (0.5, 5.0)        # daily volatility clamp used in sizing
ATR_PERIOD = 14
STOP_ATR_MULTIPLE = 2.5
REWARD_RISK_RATIO = 2.0

# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------
BACKTEST_YEARS = 5
BACKTEST_WARMUP_DAYS = 420       # calendar days of history before the test window
HOLD_BUFFER_RANK = 30            # keep existing holdings while they stay in top N
LOW_TURNOVER_REBALANCE_MONTHS = 3
TRANSACTION_COST_BPS = 10        # per side, applied to traded value
RISK_FREE_RATE = 0.04            # annual, used for the Sharpe ratio

# --------------------------------------------------------------------------
# Reference maps
# --------------------------------------------------------------------------
SECTOR_ETF_MAP = {
    "Technology": "XLK", "Financial Services": "XLF", "Healthcare": "XLV",
    "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Energy": "XLE",
    "Industrials": "XLI", "Basic Materials": "XLB", "Utilities": "XLU",
    "Real Estate": "XLRE", "Communication Services": "XLC",
}

MACRO_SENSITIVITY_MAP = {
    "Financial Services": "Interest-rate sensitive",
    "Real Estate": "Interest-rate sensitive",
    "Utilities": "Interest-rate sensitive (defensive)",
    "Consumer Defensive": "Inflation sensitive (defensive)",
    "Energy": "Inflation / commodity sensitive",
    "Basic Materials": "Inflation / commodity sensitive",
    "Consumer Cyclical": "Consumer-confidence sensitive",
    "Industrials": "Business-cycle sensitive",
    "Technology": "Growth / rate sensitive",
    "Communication Services": "Moderate macro sensitivity",
    "Healthcare": "Low macro sensitivity",
}
