# config.py
from datetime import datetime, timedelta

# --- Universe ---
FUTURES_UNIVERSE = {
    "equity":  ["ES=F", "NQ=F"],
    "crypto":  ["BTC=F", "ETH=F"],
    "metals":  ["GC=F", "SI=F", "HG=F"],
    "energy":  ["CL=F", "NG=F"],
    "fx":      ["6E=F"]
}

ALL_TICKERS = [t for group in FUTURES_UNIVERSE.values() for t in group]

# --- Data ---
END_DATE   = datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=365*5)).strftime("%Y-%m-%d")
DATA_DIR   = "data/"
INTERVAL   = "1d"

# --- Z-Score Signal ---
ZSCORE_LOOKBACK   = 5     # 5 trading days (one week)
VOL_LOOKBACK      = 21    # 21 days for realized volatility
ZSCORE_ENTRY      = 1.5   # entry threshold
ZSCORE_EXIT       = 0.1   # exit when Z-Score returns to near zero
ANNUALIZATION     = 252

# --- Stop Loss ---
STOP_LOSS_K       = 1.5   # 1.5x daily vol

# --- Time Stop ---
MAX_HOLD_DAYS     = 5     # exit after 5 days if neither target nor stop hit

# --- Position Sizing ---
TARGET_VOL        = 0.10  # 10% annualized target vol per position
MAX_POSITION      = 2.0   # max leverage per market
MAX_CLASS_EXPOSURE = 0.40 # max 40% in any one asset class
MAX_PORTFOLIO_VOL  = 0.15 # 15% annualized portfolio vol cap

# --- Costs ---
SLIPPAGE_BPS             = 5
COMMISSION_PER_CONTRACT  = 2.50

# --- Backtest ---
INITIAL_CAPITAL = 100_000