from datetime import datetime, timedelta

# --- Universe ---
FUTURES_UNIVERSE = {
    "equity":      ["ES=F", "NQ=F"],
    "crypto":      ["BTC=F", "ETH=F"],
    "metals":      ["GC=F", "SI=F", "HG=F"],
    "energy":      ["CL=F", "NG=F"],
    "rates":       ["ZT=F", "ZF=F", "ZN=F"],
    "fx":          ["6E=F", "6J=F", "6B=F", "6A=F", "6C=F"]
}

ALL_TICKERS = [t for group in FUTURES_UNIVERSE.values() for t in group]

# --- Data ---
END_DATE   = datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=365*14)).strftime("%Y-%m-%d")
DATA_DIR   = "data/"
INTERVAL   = "1d"

# --- Trend Signal (Momentum) ---
MOMENTUM_LOOKBACK = 252        # 12M — best performing signal
VOL_LOOKBACK      = 21
ANNUALIZATION     = 252

# --- Z-Score Filter (Mean Reversion Risk Reducer) ---
ZSCORE_LOOKBACK   = 5          # 5 day return
ZSCORE_THRESHOLD  = 2.0        # reduce position if market overstretched
POSITION_REDUCE   = 0.5        # cut position in half when overstretched

# --- Volatility Targeting ---
TARGET_VOL         = 0.10
MAX_POSITION       = 2.0
MAX_CLASS_EXPOSURE = 0.40
MAX_PORTFOLIO_VOL  = 0.15

# --- Costs ---
SLIPPAGE_BPS             = 5
COMMISSION_PER_CONTRACT  = 2.50

# --- Backtest ---
REBALANCE_FREQ  = "ME"
INITIAL_CAPITAL = 100_000