"""
Download Real BTCUSDT Data from Binance

No API key needed - uses public historical data
"""

import pandas as pd
import requests
from datetime import datetime, timedelta
import time


def download_binance_data(
    symbol="BTCUSDT",
    interval="1d",
    start_date="2020-01-01",
    end_date=None,
    output_file="btcusdt_real_data.csv",
):
    """
    Download historical OHLCV data from Binance public API

    Parameters:
    -----------
    symbol : str
        Trading pair (default: 'BTCUSDT')
    interval : str
        Timeframe: '1m', '5m', '15m', '1h', '4h', '1d', '1w'
    start_date : str
        Start date 'YYYY-MM-DD'
    end_date : str or None
        End date 'YYYY-MM-DD' (None = today)
    output_file : str
        Output CSV filename
    """

    print("=" * 70)
    print("Downloading Real BTC Data from Binance")
    print("=" * 70)
    print(f"Symbol: {symbol}")
    print(f"Interval: {interval}")
    print(f"Start: {start_date}")
    print(f"End: {end_date or 'Today'}")
    print()

    # Convert dates to timestamps
    start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp() * 1000)

    if end_date:
        end_ts = int(datetime.strptime(end_date, "%Y-%m-%d").timestamp() * 1000)
    else:
        end_ts = int(datetime.now().timestamp() * 1000)

    # Binance API endpoint
    url = "https://api.binance.com/api/v3/klines"

    # Collect all data
    all_data = []
    current_ts = start_ts

    # Binance limits to 1000 candles per request
    limit = 1000

    # Calculate interval in milliseconds
    interval_ms = {
        "1m": 60 * 1000,
        "5m": 5 * 60 * 1000,
        "15m": 15 * 60 * 1000,
        "1h": 60 * 60 * 1000,
        "4h": 4 * 60 * 60 * 1000,
        "1d": 24 * 60 * 60 * 1000,
        "1w": 7 * 24 * 60 * 60 * 1000,
    }[interval]

    request_count = 0

    while current_ts < end_ts:
        # Make request
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_ts,
            "endTime": end_ts,
            "limit": limit,
        }

        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()

            if not data:
                break

            all_data.extend(data)
            request_count += 1

            # Update timestamp for next batch
            current_ts = data[-1][0] + interval_ms

            # Progress
            current_date = datetime.fromtimestamp(current_ts / 1000)
            print(
                f"Downloaded: {len(all_data)} candles (up to {current_date.strftime('%Y-%m-%d')})"
            )

            # Rate limiting (be nice to Binance)
            time.sleep(0.5)

        except requests.exceptions.RequestException as e:
            print(f"Error downloading data: {e}")
            break

    if not all_data:
        print("❌ No data downloaded!")
        return None

    # Convert to DataFrame
    df = pd.DataFrame(
        all_data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )

    # Convert timestamp to datetime
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    # Select and convert columns
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]

    # Convert to numeric
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove duplicates
    df = df.drop_duplicates(subset="timestamp").reset_index(drop=True)

    # Save to CSV
    df.to_csv(output_file, index=False)

    print()
    print("=" * 70)
    print("✅ Download Complete!")
    print("=" * 70)
    print(f"Total candles: {len(df)}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"Saved to: {output_file}")
    print()
    print("Data preview:")
    print(df.head())
    print()
    print(df.tail())

    return df


def download_multiple_timeframes():
    """
    Download multiple timeframes for comparison
    """

    print("Downloading multiple timeframes...")
    print()

    timeframes = {
        "1d": "btcusdt_daily.csv",
        "4h": "btcusdt_4h.csv",
        "1h": "btcusdt_1h.csv",
    }

    for interval, filename in timeframes.items():
        print(f"\n{'='*70}")
        print(f"Downloading {interval} data...")
        print("=" * 70)

        download_binance_data(
            symbol="BTCUSDT",
            interval=interval,
            start_date="2020-01-01",
            output_file=filename,
        )

        time.sleep(2)  # Be nice to API


def verify_data_quality(filename):
    """
    Check data quality
    """

    print(f"\nVerifying data quality: {filename}")
    print("=" * 70)

    df = pd.read_csv(filename)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Check for issues
    issues = []

    # 1. Missing values
    missing = df.isnull().sum()
    if missing.any():
        issues.append(f"Missing values found: {missing[missing > 0].to_dict()}")

    # 2. Duplicate timestamps
    duplicates = df["timestamp"].duplicated().sum()
    if duplicates > 0:
        issues.append(f"Duplicate timestamps: {duplicates}")

    # 3. Price anomalies (extreme wicks)
    df["wick_ratio"] = df["high"] / df["low"]
    extreme_wicks = (df["wick_ratio"] > 1.5).sum()
    if extreme_wicks > 0:
        issues.append(f"Extreme wicks (>50% range): {extreme_wicks}")

    # 4. Zero volume
    zero_volume = (df["volume"] == 0).sum()
    if zero_volume > 0:
        issues.append(f"Zero volume candles: {zero_volume}")

    # 5. Gaps in time series
    df["time_diff"] = df["timestamp"].diff()
    expected_diff = df["time_diff"].mode()[0]
    gaps = (df["time_diff"] > expected_diff * 1.5).sum()
    if gaps > 0:
        issues.append(f"Time gaps detected: {gaps}")

    if issues:
        print("⚠️  Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nRecommendation: Clean data before training")
    else:
        print("✅ Data quality looks good!")

    # Statistics
    print(f"\nData Statistics:")
    print(f"  Rows: {len(df)}")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"  Mean price: ${df['close'].mean():.2f}")
    print(f"  Volatility: {df['close'].pct_change().std() * 100:.2f}%")
    print(f"  Mean volume: {df['volume'].mean():.2e}")


def clean_data(filename, output_filename=None):
    """
    Clean downloaded data
    """

    if output_filename is None:
        output_filename = filename.replace(".csv", "_cleaned.csv")

    print(f"\nCleaning data: {filename}")
    print("=" * 70)

    df = pd.read_csv(filename)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    initial_rows = len(df)

    # 1. Remove duplicates
    df = df.drop_duplicates(subset="timestamp")

    # 2. Sort by timestamp
    df = df.sort_values("timestamp").reset_index(drop=True)

    # 3. Remove rows with missing values
    df = df.dropna()

    # 4. Remove extreme wicks (likely errors)
    df["wick_ratio"] = df["high"] / df["low"]
    df = df[df["wick_ratio"] < 1.5]  # Max 50% intraday range
    df = df.drop("wick_ratio", axis=1)

    # 5. Remove zero volume
    df = df[df["volume"] > 0]

    # 6. Ensure high >= low
    df["high"] = df[["high", "close", "open", "low"]].max(axis=1)
    df["low"] = df[["high", "close", "open", "low"]].min(axis=1)

    # 7. Remove outliers (price changes > 50% in one candle - likely errors)
    df["price_change"] = df["close"].pct_change().abs()
    df = df[df["price_change"] < 0.5]
    df = df.drop("price_change", axis=1)

    final_rows = len(df)

    # Save
    df.to_csv(output_filename, index=False)

    print(f"✅ Cleaning complete!")
    print(f"  Rows before: {initial_rows}")
    print(f"  Rows after: {final_rows}")
    print(
        f"  Removed: {initial_rows - final_rows} ({(initial_rows - final_rows)/initial_rows*100:.1f}%)"
    )
    print(f"  Saved to: {output_filename}")

    return df


if __name__ == "__main__":
    """
    Main execution
    """

    print(
        """
    ╔════════════════════════════════════════════════════════════════╗
    ║                                                                ║
    ║           BTCUSDT Real Data Downloader                         ║
    ║                                                                ║
    ║  Downloads historical data from Binance public API             ║
    ║  No API key needed - completely free                           ║
    ║                                                                ║
    ╚════════════════════════════════════════════════════════════════╝
    """
    )

    print("Choose an option:")
    print("  1. Download daily data (recommended for training)")
    print("  2. Download 4-hour data")
    print("  3. Download 1-hour data")
    print("  4. Download all timeframes")
    print("  5. Custom download")

    choice = input("\nYour choice (1-5): ").strip()

    if choice == "1":
        df = download_binance_data(
            symbol="BTCUSDT",
            interval="1d",
            start_date="2020-01-01",
            output_file="btcusdt_daily.csv",
        )
        verify_data_quality("btcusdt_daily.csv")
        clean_data("btcusdt_daily.csv", "btcusdt_daily_cleaned.csv")

    elif choice == "2":
        df = download_binance_data(
            symbol="BTCUSDT",
            interval="4h",
            start_date="2020-01-01",
            output_file="btcusdt_4h.csv",
        )
        verify_data_quality("btcusdt_4h.csv")
        clean_data("btcusdt_4h.csv", "btcusdt_4h_cleaned.csv")

    elif choice == "3":
        df = download_binance_data(
            symbol="BTCUSDT",
            interval="1h",
            start_date="2022-01-01",  # Less data for 1h
            output_file="btcusdt_1h.csv",
        )
        verify_data_quality("btcusdt_1h.csv")
        clean_data("btcusdt_1h.csv", "btcusdt_1h_cleaned.csv")

    elif choice == "4":
        download_multiple_timeframes()

    elif choice == "5":
        print("\nCustom download:")
        symbol = input("Symbol (default: BTCUSDT): ").strip() or "BTCUSDT"
        interval = input("Interval (1d, 4h, 1h): ").strip() or "1d"
        start_date = input("Start date (YYYY-MM-DD): ").strip() or "2020-01-01"

        df = download_binance_data(
            symbol=symbol,
            interval=interval,
            start_date=start_date,
            output_file=f"{symbol.lower()}_{interval}.csv",
        )

    else:
        print("Invalid choice!")

    print("\n" + "=" * 70)
    print("Next steps:")
    print("  1. Review the downloaded CSV file")
    print("  2. Use the cleaned version for training:")
    print("     python main_pipeline.py")
    print("=" * 70)
