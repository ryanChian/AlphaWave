# signals/ranking.py

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, ANNUALIZATION, VOL_LOOKBACK

def trend_strength_score(close_df, lookback=252):
    """
    How strong is the current momentum signal?
    Uses the magnitude of the 12M return — bigger move = stronger trend.
    Normalized to 0-1 across all markets each day.
    """
    past_return = close_df.pct_change(periods=lookback).abs()
    # Rank across markets each day — strongest trend gets highest score
    score = past_return.rank(axis=1, pct=True)
    return score


def vol_stability_score(close_df, short_window=21, long_window=63):
    """
    Is volatility predictable or erratic?
    Compares short term vol to longer term vol.
    If short vol is close to long vol → stable → higher score
    If short vol is spiking vs long vol → unstable → lower score
    """
    returns = close_df.pct_change()
    short_vol = returns.rolling(short_window).std() * np.sqrt(ANNUALIZATION)
    long_vol  = returns.rolling(long_window).std()  * np.sqrt(ANNUALIZATION)

    # Ratio of short to long vol — closer to 1.0 = more stable
    ratio = short_vol / long_vol.replace(0, np.nan)

    # Stability = inverse of how far ratio deviates from 1.0
    stability = 1 / (1 + (ratio - 1).abs())

    # Rank across markets
    score = stability.rank(axis=1, pct=True)
    return score


def recent_performance_score(close_df, lookback=63):
    """
    Has this market's signal worked recently?
    Measures 3-month return in the direction of the 12M signal.
    If momentum signal says long and 3M return is positive → signal working
    If momentum signal says long and 3M return is negative → signal failing
    """
    from signals.trend import momentum_signal
    signal_12m  = momentum_signal(close_df, lookback=252)
    return_3m   = close_df.pct_change(periods=lookback)

    # Signal-aligned return — positive means signal is working
    aligned = signal_12m * return_3m

    # Rank across markets
    score = aligned.rank(axis=1, pct=True)
    return score


def drawdown_score(close_df, lookback=63):
    """
    Is this market currently hurting the portfolio?
    Markets in deep recent drawdown get lower scores.
    """
    returns = close_df.pct_change()

    # Rolling 63-day drawdown for each market
    rolling_max = close_df.rolling(lookback).max()
    drawdown    = (close_df - rolling_max) / rolling_max

    # Less negative drawdown = better score
    # Rank: market with smallest drawdown gets highest score
    score = drawdown.rank(axis=1, pct=True)
    return score


def composite_rank(close_df,
                   w_trend=0.40,
                   w_vol=0.20,
                   w_perf=0.20,
                   w_dd=0.20):
    """
    Combines all four scores into one composite ranking.

    Weights from your research outline:
        Trend strength        40%
        Vol stability         20%
        Recent performance    20%
        Drawdown behavior     20%

    Returns a DataFrame of scores between 0 and 1.
    Higher score = more attractive market = gets more capital.
    """
    trend = trend_strength_score(close_df)
    vol   = vol_stability_score(close_df)
    perf  = recent_performance_score(close_df)
    dd    = drawdown_score(close_df)

    composite = (w_trend * trend +
                 w_vol   * vol   +
                 w_perf  * perf  +
                 w_dd    * dd)

    return composite


def rank_scaled_positions(positions, close_df, min_scale=0.25, max_scale=1.75):
    """
    Scales position sizes based on composite ranking.

    Best ranked market  → gets up to 1.75x its normal position
    Worst ranked market → gets as little as 0.25x its normal position

    This keeps all markets in the portfolio but tilts toward
    stronger opportunities.
    """
    ranks = composite_rank(close_df)

    # Convert rank (0-1) to scale factor (min_scale to max_scale)
    # rank 0.0 → min_scale (0.25x)
    # rank 0.5 → 1.0x (no change)
    # rank 1.0 → max_scale (1.75x)
    scale = min_scale + ranks * (max_scale - min_scale)

    # Apply scale to positions
    scaled = positions * scale

    # Cap again after scaling
    from config import MAX_POSITION
    scaled = scaled.clip(-MAX_POSITION, MAX_POSITION)

    return scaled, ranks


if __name__ == "__main__":
    path = os.path.join("data", "processed", "close_prices_clean.csv")
    close_df = pd.read_csv(path, index_col=0, parse_dates=True)

    from signals.trend import volatility_sized_positions
    from signals.zscore import overstretch_filter

    positions, signal, vol = volatility_sized_positions(close_df)
    positions, zscores     = overstretch_filter(positions, close_df)

    # Get composite ranks
    ranks = composite_rank(close_df)

    # Apply ranking to positions
    scaled_positions, ranks = rank_scaled_positions(positions, close_df)

    print("--- Composite Rankings (last day, sorted) ---")
    today_ranks = ranks.iloc[-1].sort_values(ascending=False)
    for ticker, rank in today_ranks.items():
        bar = "█" * int(rank * 20)
        print(f"  {ticker:<8} {rank:.3f}  {bar}")

    print("\n--- Position Before Ranking (last row) ---")
    print(positions.iloc[-1].round(3))

    print("\n--- Position After Ranking (last row) ---")
    print(scaled_positions.iloc[-1].round(3))