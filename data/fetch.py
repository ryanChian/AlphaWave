import ccxt
import pandas as pd
from datetime import datetime, timedelta
import os
import config

def fetch_ohlcv(symbol: str, timeframe: str = config.TIMEFRAME, lookback_days: int = config.LOOKBACK_DAYS) -> pd.DataFrame:
    exchange = ccxt.binance()
    since_ms = int((datetime.utcnow() - timedelta(days=lookback_days)).timestamp() * 1000)

    all_candles = []
    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=1000)
        if not candles:
            break
        all_candles.extend(candles)
        last_ts = candles[-1][0]
        if last_ts >= int(datetime.utcnow().timestamp() * 1000):
            break
        since_ms = last_ts + 1
        if len(candles) < 1000:
            break

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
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