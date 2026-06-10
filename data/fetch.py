import yfinance as yf
import pandas as pd
import os
import config

SYMBOL_MAP = {
    "BTC/USDT": "BTC-USD",
    "ETH/USDT": "ETH-USD",
}

def fetch_ohlcv(symbol: str, lookback_days: int = config.LOOKBACK_DAYS) -> pd.DataFrame:
    ticker = SYMBOL_MAP[symbol]
    df = yf.download(ticker, period=f"{lookback_days}d", interval="1d", auto_adjust=True, progress=False)
    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[["open", "high", "low", "close", "volume"]]
    df = df[~df.index.duplicated(keep="last")]
    df.sort_index(inplace=True)
    return df

def fetch_all() -> dict[str, pd.DataFrame]:
    os.makedirs("data/cache", exist_ok=True)
    result = {}
    for symbol in config.SYMBOLS:
        print(f"Fetching {symbol}...")
        df = fetch_ohlcv(symbol)
        safe_name = symbol.replace("/", "_")
        df.to_csv(f"data/cache/{safe_name}.csv")
        result[symbol] = df
        print(f"  {len(df)} candles saved.")
    return result

if __name__ == "__main__":
    fetch_all()