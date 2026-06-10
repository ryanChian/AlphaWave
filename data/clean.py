import pandas as pd

def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Drop rows with any nulls
    df = df.dropna()

    # Remove duplicate timestamps
    df = df[~df.index.duplicated(keep="last")]

    # Sort chronologically
    df = df.sort_index()

    # Drop zero-volume candles (dead/missing data)
    df = df[df["volume"] > 0]

    # Forward-fill any remaining gaps (shouldn't be any after above, but safety net)
    df = df.ffill()

    return df

if __name__ == "__main__":
    import glob
    for path in glob.glob("data/cache/*.csv"):
        raw = pd.read_csv(path, index_col=0, parse_dates=True)
        cleaned = clean(raw)
        print(f"{path}: {len(raw)} → {len(cleaned)} rows after cleaning")