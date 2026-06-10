"""
CryptoWave — central config.

DATA CONTRACT (matches partner's fetch.py → clean.py pipeline):
------------------------------------------------------------------------
File:    data/cache/{symbol}.csv   (e.g. data/cache/BTC-USD.csv)
         A date/timestamp column (any of: Date, Datetime, timestamp, date)
Columns: open, high, low, close, volume  (case-insensitive; loader normalizes)
Rows:    one per day, ascending, no NaNs/dupes/zero-volume (clean.py's job)
------------------------------------------------------------------------
NOTE: 365 days is too small a sample for this strategy's trade frequency.
Change fetch.py to pull 5 years: yf.download(..., period="5y").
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

# --- Exit rules ---
TAKE_PROFIT = 0.15      # +15%
STOP_LOSS = 0.07        # -7%
ZSCORE_WINDOW = 20      # outline says 3 — that's noise; test both: [3, 20]
ZSCORE_EXIT = -1.0      # exit if z-score of close drops below this
USE_TRAILING_STOP = False
TRAILING_STOP = 0.10    # 10% off the high-water mark (alt exit mode to test)

# --- Costs (per side). Do NOT lower these to make results look better. ---
FEE_BPS = 10            # 0.10% taker fee
SLIPPAGE_BPS = 5        # 0.05% — generous for BTC/ETH majors at small size

# --- Portfolio ---
INITIAL_CAPITAL = 10_000.0
POSITION_FRACTION = 0.95   # fraction of equity deployed per trade (one position at a time per symbol)