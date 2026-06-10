"""
CryptoWave — central config.

DATA CONTRACT (matches fetch.py → clean.py pipeline):
------------------------------------------------------------------------
File:    data/cache/{symbol}.csv   (e.g. data/cache/BTC-USD.csv)
         A date/timestamp column (any of: Date, Datetime, timestamp, date)
Columns: open, high, low, close, volume  (case-insensitive; loader normalizes)
Rows:    one per day, ascending, no NaNs/dupes/zero-volume (clean.py's job)
------------------------------------------------------------------------
"""

SYMBOLS = ["BTC-USD", "ETH-USD"]
DATA_DIR = "data/cache"
DATA_EXT = ".csv"
LOOKBACK_DAYS = 1825   # ~5 years. Do not shrink this to make fetches faster.

# --- Entry rules (all must be true on bar t; execution at open of t+1) ---
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
RSI_MIN = 40
RSI_MAX = 60
TREND_SMA = 50          # close must be above this

# --- Regime filter ---
REGIME_SMA = 200        # only enter longs when close > 200-day SMA (bull macro only)

# --- Confirmation filters (kill false EMA crossovers) ---
VOLUME_CONFIRMATION = True   # entry candle volume must be above 20-day avg
VOLUME_AVG_WINDOW = 20
VOLUME_MULTIPLIER = 1.1      # at least 1.1x average volume
EMA_GAP_MIN = 0.002          # ema_fast must be >= 0.2% above ema_slow at entry

# --- Exit rules ---
TAKE_PROFIT = 0.15      # +15%
STOP_LOSS = 0.07        # -7%
ZSCORE_WINDOW = 20
ZSCORE_EXIT = -1.0      # exit if z-score of close drops below this
ZSCORE_EXIT_ONLY_WHEN_RED = True  # zscore exit fires ONLY if trade is losing.
                                  # Winners run to TP/stop; zscore = crash protection.
USE_TRAILING_STOP = False
TRAILING_STOP = 0.10    # 10% off high-water mark (alt exit mode to test)

# --- Costs (per side). Do NOT lower these to make results look better. ---
FEE_BPS = 10            # 0.10% taker fee
SLIPPAGE_BPS = 5        # 0.05%

# --- Portfolio ---
INITIAL_CAPITAL = 10_000.0
POSITION_FRACTION = 0.95