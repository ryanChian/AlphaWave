# config.py
from datetime import datetime, timedelta

# --- Universe ---
FUTURES_UNIVERSE = {
    "equity":      ["ES=F", "NQ=F"],
    "rates":       ["ZT=F", "ZF=F", "ZN=F"],
    "commodities": ["CL=F", "GC=F", "HG=F", "NG=F"],
    "fx":          ["6E=F", "6J=F", "6B=F", "6A=F", "6C=F"]
}

ALL_TICKERS = [t for group in FUTURES_UNIVERSE.values() for t in group]

# --- Data ---
END_DATE   = datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=365*14)).strftime("%Y-%m-%d")
DATA_DIR   = "data/"
INTERVAL   = "1d"

# --- Trend Signals (in trading days) ---
LOOKBACK_WINDOWS = {
    "1M":  21,
    "3M":  63,
    "6M":  126,
    "12M": 252
}

# --- Volatility Targeting ---
TARGET_VOL    = 0.10
VOL_LOOKBACK  = 21
ANNUALIZATION = 252

# --- Position Limits ---
MAX_POSITION        = 2.0
MAX_CLASS_EXPOSURE  = 0.40
MAX_PORTFOLIO_VOL   = 0.15

# --- Costs ---
SLIPPAGE_BPS             = 5
COMMISSION_PER_CONTRACT  = 2.50

# --- Backtest ---
REBALANCE_FREQ  = "ME"
INITIAL_CAPITAL = 100_000