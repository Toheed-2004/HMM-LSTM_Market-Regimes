"""
Generate Sample BTCUSDT Data for Testing

Creates realistic synthetic cryptocurrency data
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_btc_data(n_days=1000, start_price=30000, volatility=0.03,
                      trend=0.0001, start_date='2021-01-01'):
    """
    Generate synthetic BTCUSDT data
    
    Parameters:
    -----------
    n_days : int
        Number of days to generate
    start_price : float
        Starting BTC price
    volatility : float
        Daily volatility (std dev of returns)
    trend : float
        Daily drift
    start_date : str
        Start date 'YYYY-MM-DD'
        
    Returns:
    --------
    df : pd.DataFrame
        Synthetic OHLCV data
    """
    
    print(f"Generating {n_days} days of synthetic BTCUSDT data...")
    
    # Generate timestamps
    start = pd.to_datetime(start_date)
    timestamps = [start + timedelta(days=i) for i in range(n_days)]
    
    # Generate price path (geometric Brownian motion)
    np.random.seed(42)
    
    returns = np.random.normal(trend, volatility, n_days)
    price = start_price * np.exp(np.cumsum(returns))
    
    # Add some regime changes (bull/bear cycles)
    regime_length = 100
    for i in range(0, n_days, regime_length):
        regime = np.random.choice(['bull', 'bear', 'sideways'])
        
        if regime == 'bull':
            drift = 0.001
            vol = 0.02
        elif regime == 'bear':
            drift = -0.001
            vol = 0.04
        else:  # sideways
            drift = 0
            vol = 0.025
        
        end_idx = min(i + regime_length, n_days)
        regime_returns = np.random.normal(drift, vol, end_idx - i)
        
        if i == 0:
            price[i:end_idx] = start_price * np.exp(np.cumsum(regime_returns))
        else:
            price[i:end_idx] = price[i-1] * np.exp(np.cumsum(regime_returns))
    
    # Generate OHLCV
    data = []
    
    for i in range(n_days):
        close = price[i]
        
        # Intraday volatility
        intraday_range = close * np.random.uniform(0.005, 0.03)  # 0.5-3% range
        
        high = close + np.random.uniform(0, intraday_range)
        low = close - np.random.uniform(0, intraday_range)
        
        # Open price (related to previous close)
        if i == 0:
            open_price = start_price
        else:
            gap = np.random.normal(0, close * 0.005)  # Small gap
            open_price = price[i-1] + gap
        
        # Volume (higher on big moves)
        base_volume = 1e9  # 1 billion USDT
        move = abs(close - open_price) / open_price
        volume = base_volume * (1 + move * 10) * np.random.uniform(0.5, 1.5)
        
        data.append({
            'timestamp': timestamps[i],
            'open': max(0.01, open_price),
            'high': max(0.01, high),
            'low': max(0.01, low),
            'close': max(0.01, close),
            'volume': max(0, volume)
        })
    
    df = pd.DataFrame(data)
    
    # Ensure high >= low
    df['high'] = df[['high', 'close', 'open', 'low']].max(axis=1)
    df['low'] = df[['high', 'close', 'open', 'low']].min(axis=1)
    
    print(f"Generated data from {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"Average daily volume: ${df['volume'].mean()/1e9:.2f}B")
    
    return df


def add_anomalies(df, n_crashes=3, n_pumps=3):
    """
    Add flash crashes and pump events for realism
    """
    
    df = df.copy()
    
    # Flash crashes
    crash_indices = np.random.choice(len(df), n_crashes, replace=False)
    for idx in crash_indices:
        crash_size = np.random.uniform(0.1, 0.3)  # 10-30% drop
        df.loc[idx, 'low'] = df.loc[idx, 'close'] * (1 - crash_size)
        df.loc[idx, 'close'] = df.loc[idx, 'open'] * (1 - crash_size * 0.5)
        df.loc[idx, 'volume'] *= 5  # High volume on crash
    
    # Pumps
    pump_indices = np.random.choice(len(df), n_pumps, replace=False)
    for idx in pump_indices:
        pump_size = np.random.uniform(0.15, 0.4)  # 15-40% pump
        df.loc[idx, 'high'] = df.loc[idx, 'close'] * (1 + pump_size)
        df.loc[idx, 'close'] = df.loc[idx, 'open'] * (1 + pump_size * 0.6)
        df.loc[idx, 'volume'] *= 3  # High volume on pump
    
    return df


def generate_hourly_data(n_hours=1000, **kwargs):
    """Generate hourly data instead of daily"""
    
    df = generate_btc_data(n_days=n_hours, **kwargs)
    
    # Adjust timestamps to hourly
    start = df['timestamp'].iloc[0]
    df['timestamp'] = [start + timedelta(hours=i) for i in range(n_hours)]
    
    return df


if __name__ == "__main__":
    """
    Generate sample datasets
    """
    
    print("="*60)
    print("BTCUSDT Sample Data Generator")
    print("="*60)
    
    # Generate daily data (main dataset)
    print("\n[1] Generating daily data...")
    df_daily = generate_btc_data(
        n_days=2000,
        start_price=30000,
        volatility=0.03,
        trend=0.0002,
        start_date='2020-01-01'
    )
    
    # Add some drama
    df_daily = add_anomalies(df_daily, n_crashes=5, n_pumps=5)
    
    # Save
    output_file = 'btcusdt_daily_sample.csv'
    df_daily.to_csv(output_file, index=False)
    print(f"\n✓ Saved to {output_file}")
    
    # Generate 4-hour data
    print("\n[2] Generating 4-hour data...")
    df_4h = generate_btc_data(
        n_days=2000,  # Actually 4h bars
        start_price=30000,
        volatility=0.015,  # Lower volatility for 4h
        trend=0.00005,
        start_date='2020-01-01'
    )
    
    # Adjust timestamps
    start = df_4h['timestamp'].iloc[0]
    df_4h['timestamp'] = [start + timedelta(hours=4*i) for i in range(len(df_4h))]
    
    df_4h = add_anomalies(df_4h, n_crashes=8, n_pumps=8)
    
    output_file_4h = 'btcusdt_4h_sample.csv'
    df_4h.to_csv(output_file_4h, index=False)
    print(f"✓ Saved to {output_file_4h}")
    
    # Display statistics
    print("\n" + "="*60)
    print("Dataset Statistics")
    print("="*60)
    
    for name, df in [("Daily", df_daily), ("4-Hour", df_4h)]:
        print(f"\n{name} Dataset:")
        print(f"  Samples: {len(df)}")
        print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
        print(f"  Total return: {(df['close'].iloc[-1]/df['close'].iloc[0]-1)*100:.2f}%")
        print(f"  Max drawdown: {((df['close'].cummax() - df['close'])/df['close'].cummax()).max()*100:.2f}%")
        print(f"  Volatility: {df['close'].pct_change().std()*100:.2f}% per period")
    
    print("\n" + "="*60)
    print("Sample data generated successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run: python main_pipeline.py")
    print("2. Or import and use in your code:")
    print("   from main_pipeline import BTCHMMLSTMPipeline")
