"""
CryptoWave — central config with per-symbol parameter support.

DATA CONTRACT:
------------------------------------------------------------------------
File:    data/cache/{symbol}.csv
Columns: open, high, low, close, volume (case-insensitive)
BTC-USD: daily candles (~5 years). ETH-USD: 4-hour candles (~2 years).
------------------------------------------------------------------------

IMPORTANT — ALL PERIOD PARAMETERS ARE IN CANDLES, NOT DAYS.
On BTC (daily):  SMA 200 = 200 days.
On ETH (4h, 6 candles/day):  SMA 200 = ~33 days. SLOPE_LOOKBACK 12 = 2 days.
ETH overrides below are chosen with that conversion in mind.
"""
from types import SimpleNamespace

SYMBOLS = ["BTC-USD", "ETH-USD"]
DATA_DIR = "data/cache"
DATA_EXT = ".csv"
LOOKBACK_DAYS = 1825   # used by BTC fetch; ETH plan lives in data/fetch.py

# --- Portfolio (global) ---
INITIAL_CAPITAL = 10_000.0
POSITION_FRACTION = 0.95

DEFAULTS = dict(
    # "cross" — EMA(fast) crosses above EMA(slow). Patient. BTC default.
    # "slope" — SMA(TREND_SMA) higher than SLOPE_LOOKBACK candles ago,
    #           and SMA(REGIME_SMA) also rising. Fires throughout a trend.
    ENTRY_MODE="cross",

    EMA_FAST=9,
    EMA_SLOW=21,
    RSI_PERIOD=14,
    RSI_MIN=35,
    RSI_MAX=65,
    TREND_SMA=50,
    REGIME_SMA=200,
    SLOPE_LOOKBACK=5,

    VOLUME_CONFIRMATION=True,
    VOLUME_AVG_WINDOW=20,
    VOLUME_MULTIPLIER=1.0,
    EMA_GAP_MIN=0.0,

    TAKE_PROFIT=0.15,
    STOP_LOSS=0.07,
    ZSCORE_WINDOW=20,
    ZSCORE_EXIT=-1.0,
    ZSCORE_EXIT_ONLY_WHEN_RED=True,
    USE_TRAILING_STOP=False,
    TRAILING_STOP=0.10,

    FEE_BPS=10,
    SLIPPAGE_BPS=5,
)

SYMBOL_PARAMS = {
    "BTC-USD": dict(
        # Daily candles. Patient cross strategy. Untouched.
    ),
    "ETH-USD": dict(
        # 4-HOUR CANDLES. All periods below are in 4h candles (6/day).
        ENTRY_MODE="slope",
        TREND_SMA=60,            # 60 × 4h = 10 days  (was 50 days on daily)
        REGIME_SMA=300,          # 300 × 4h = 50 days regime gate
        SLOPE_LOOKBACK=12,       # 12 × 4h = 2 days of rising SMA required.
                                 # N=3 (12 hours) is in tune.py's grid — the
                                 # out-of-sample data decides, not the calendar.
        RSI_PERIOD=14,
        ZSCORE_WINDOW=30,        # 30 × 4h = 5 days
        TAKE_PROFIT=0.08,        # 4h swings are smaller; 15% TP would never hit
        STOP_LOSS=0.05,          # tighter stop to keep reward:risk ≈ 1.6
        VOLUME_CONFIRMATION=False,
    ),
}


def params_for(symbol: str) -> SimpleNamespace:
    """Return DEFAULTS with symbol-specific overrides applied."""
    merged = dict(DEFAULTS)
    merged.update(SYMBOL_PARAMS.get(symbol, {}))
    return SimpleNamespace(**merged)