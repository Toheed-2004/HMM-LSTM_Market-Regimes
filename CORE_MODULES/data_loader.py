"""
BTCUSDT Data Loader and Feature Engineering
Adapted for cryptocurrency markets
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


class BTCDataLoader:
    """
    Loads and preprocesses BTCUSDT data for HMM-LSTM model

    Key differences from stock market:
    1. 24/7 trading (no weekends/holidays)
    2. Higher volatility
    3. Different market microstructure
    4. No fundamental metrics (P/E, etc.)
    """

    def __init__(self, data_source="binance"):
        self.data_source = data_source

    def fetch_data(self, start_date, end_date, timeframe="1d"):
        """
        Fetch BTCUSDT data

        Placeholder - replace with actual data source:
        - Binance API via ccxt
        - CSV file
        - Database

        Parameters:
        -----------
        start_date : str
            Format: 'YYYY-MM-DD'
        end_date : str
            Format: 'YYYY-MM-DD'
        timeframe : str
            '1h', '4h', '1d', etc.

        Returns:
        --------
        df : pd.DataFrame
            Columns: timestamp, open, high, low, close, volume
        """

        # PLACEHOLDER - Replace with actual data fetch
        # Example using ccxt (when network available):
        """
        import ccxt
        exchange = ccxt.binance()
        since = exchange.parse8601(f'{start_date}T00:00:00Z')
        
        ohlcv = exchange.fetch_ohlcv('BTC/USDT', timeframe, since)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        """

        # For now, create sample data structure
        print(f"[INFO] Fetch BTCUSDT data from {start_date} to {end_date}")
        print(f"[INFO] Timeframe: {timeframe}")
        print(f"[INFO] Replace this with actual data source")

        # Sample structure
        dates = pd.date_range(start=start_date, end=end_date, freq="D")
        df = pd.DataFrame(
            {
                "timestamp": dates,
                "open": np.nan,
                "high": np.nan,
                "low": np.nan,
                "close": np.nan,
                "volume": np.nan,
            }
        )

        return df

    def load_from_csv(self, filepath):
        """
        Load data from CSV file

        Expected columns: timestamp, open, high, low, close, volume
        """
        df = pd.read_csv(filepath)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        return df


class CryptoFeatureEngineer:
    """
    Feature engineering specifically designed for cryptocurrency

    Categories:
    1. Price Action (OHLCV-based)
    2. Volatility & Risk
    3. Momentum & Trend
    4. Volume Analysis
    5. Market Microstructure
    6. Cyclical/Temporal
    """

    def __init__(self):
        self.feature_names = []

    def compute_all_features(self, df):
        """
        Compute all feature categories

        Parameters:
        -----------
        df : pd.DataFrame
            Must contain: open, high, low, close, volume

        Returns:
        --------
        df_features : pd.DataFrame
            All engineered features
        """

        df = df.copy()

        # Ensure we have required columns
        required = ["open", "high", "low", "close", "volume"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        print("[INFO] Computing crypto features...")

        # Category 1: Price Action Features (similar to "Market Factor")
        df = self._add_price_action_features(df)

        # Category 2: Volatility & Risk Features
        df = self._add_volatility_features(df)

        # Category 3: Momentum & Trend Features
        df = self._add_momentum_features(df)

        # Category 4: Volume Analysis Features
        df = self._add_volume_features(df)

        # Category 5: Market Microstructure Features
        df = self._add_microstructure_features(df)

        # Category 6: Cyclical Features (crypto-specific)
        df = self._add_cyclical_features(df)

        # Category 7: On-Chain Proxies (volume-based since we don't have real on-chain)
        df = self._add_onchain_proxies(df)

        # Category 8: Multi-timeframe Features
        df = self._add_multitimeframe_features(df)

        # Drop rows with NaN (from indicators with lookback)
        initial_len = len(df)
        df = df.dropna().reset_index(drop=True)
        print(f"[INFO] Dropped {initial_len - len(df)} rows with NaN values")

        print(f"[INFO] Total features created: {len(self.feature_names)}")

        return df

    def _add_price_action_features(self, df):
        """Price-based features (Category 1)"""

        # Returns at different horizons
        for period in [1, 3, 5, 7, 10, 14, 21, 30]:
            df[f"return_{period}d"] = df["close"].pct_change(period)
            self.feature_names.append(f"return_{period}d")

        # Log returns
        df["log_return_1d"] = np.log(df["close"] / df["close"].shift(1))
        self.feature_names.append("log_return_1d")

        # Price relative to moving averages
        for window in [7, 14, 21, 30, 50, 100, 200]:
            ma = df["close"].rolling(window).mean()
            df[f"price_to_ma{window}"] = df["close"] / ma
            self.feature_names.append(f"price_to_ma{window}")

        # High-Low range
        df["hl_ratio"] = (df["high"] - df["low"]) / df["close"]
        self.feature_names.append("hl_ratio")

        # Open-Close
        df["oc_ratio"] = (df["close"] - df["open"]) / df["open"]
        self.feature_names.append("oc_ratio")

        # Gap (important for crypto with 24/7 trading, but less pronounced)
        df["gap"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)
        self.feature_names.append("gap")

        return df

    def _add_volatility_features(self, df):
        """Volatility and risk features (Category 2)"""

        # Historical volatility at different windows
        for window in [7, 14, 21, 30, 60]:
            df[f"volatility_{window}d"] = df["log_return_1d"].rolling(window).std()
            self.feature_names.append(f"volatility_{window}d")

        # Parkinson volatility (uses high-low)
        for window in [7, 14, 30]:
            hl_ratio = np.log(df["high"] / df["low"])
            df[f"parkinson_vol_{window}d"] = np.sqrt(
                (1 / (4 * window * np.log(2))) * hl_ratio.rolling(window).sum()
            )
            self.feature_names.append(f"parkinson_vol_{window}d")

        # Average True Range (ATR)
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift())
        low_close = np.abs(df["low"] - df["close"].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

        for window in [7, 14, 21]:
            df[f"atr_{window}d"] = true_range.rolling(window).mean()
            df[f"atr_{window}d_normalized"] = df[f"atr_{window}d"] / df["close"]
            self.feature_names.extend([f"atr_{window}d", f"atr_{window}d_normalized"])

        # Volatility ratio (short/long term)
        df["vol_ratio_7_30"] = df["volatility_7d"] / df["volatility_30d"]
        df["vol_ratio_14_60"] = df["volatility_14d"] / df["volatility_60d"]
        self.feature_names.extend(["vol_ratio_7_30", "vol_ratio_14_60"])

        # Realized volatility (sum of squared returns)
        for window in [7, 14, 30]:
            df[f"realized_vol_{window}d"] = np.sqrt(
                (df["log_return_1d"] ** 2).rolling(window).sum()
            )
            self.feature_names.append(f"realized_vol_{window}d")

        return df

    def _add_momentum_features(self, df):
        """Momentum and trend features (Category 3)"""

        # RSI (Relative Strength Index)
        for period in [7, 14, 21]:
            delta = df["close"].diff()
            gain = (delta.where(delta > 0, 0)).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / loss
            df[f"rsi_{period}d"] = 100 - (100 / (1 + rs))
            self.feature_names.append(f"rsi_{period}d")

        # MACD
        ema_12 = df["close"].ewm(span=12, adjust=False).mean()
        ema_26 = df["close"].ewm(span=26, adjust=False).mean()
        df["macd"] = ema_12 - ema_26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]
        self.feature_names.extend(["macd", "macd_signal", "macd_hist"])

        # Rate of Change (ROC)
        for period in [7, 14, 21, 30]:
            df[f"roc_{period}d"] = (
                (df["close"] - df["close"].shift(period))
                / df["close"].shift(period)
                * 100
            )
            self.feature_names.append(f"roc_{period}d")

        # Momentum
        for period in [7, 14, 21]:
            df[f"momentum_{period}d"] = df["close"] - df["close"].shift(period)
            self.feature_names.append(f"momentum_{period}d")

        # Moving Average Convergence
        for fast, slow in [(7, 21), (14, 50), (30, 100)]:
            ma_fast = df["close"].rolling(fast).mean()
            ma_slow = df["close"].rolling(slow).mean()
            df[f"ma_conv_{fast}_{slow}"] = (ma_fast - ma_slow) / ma_slow
            self.feature_names.append(f"ma_conv_{fast}_{slow}")

        # Bollinger Bands
        for period in [14, 21]:
            ma = df["close"].rolling(period).mean()
            std = df["close"].rolling(period).std()
            df[f"bb_upper_{period}d"] = ma + (2 * std)
            df[f"bb_lower_{period}d"] = ma - (2 * std)
            df[f"bb_width_{period}d"] = (
                df[f"bb_upper_{period}d"] - df[f"bb_lower_{period}d"]
            ) / ma
            df[f"bb_position_{period}d"] = (df["close"] - df[f"bb_lower_{period}d"]) / (
                df[f"bb_upper_{period}d"] - df[f"bb_lower_{period}d"]
            )
            self.feature_names.extend([f"bb_width_{period}d", f"bb_position_{period}d"])

        return df

    def _add_volume_features(self, df):
        """Volume analysis features (Category 4)"""

        # Volume change
        for period in [1, 3, 7, 14]:
            df[f"volume_change_{period}d"] = df["volume"].pct_change(period)
            self.feature_names.append(f"volume_change_{period}d")

        # Volume moving averages
        for window in [7, 14, 21, 30]:
            vol_ma = df["volume"].rolling(window).mean()
            df[f"volume_to_ma{window}"] = df["volume"] / vol_ma
            self.feature_names.append(f"volume_to_ma{window}")

        # On-Balance Volume (OBV)
        df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
        df["obv_ema_7"] = df["obv"].ewm(span=7, adjust=False).mean()
        df["obv_ema_21"] = df["obv"].ewm(span=21, adjust=False).mean()
        self.feature_names.extend(["obv", "obv_ema_7", "obv_ema_21"])

        # Volume-Price Trend (VPT)
        df["vpt"] = (
            (
                df["volume"]
                * ((df["close"] - df["close"].shift(1)) / df["close"].shift(1))
            )
            .fillna(0)
            .cumsum()
        )
        self.feature_names.append("vpt")

        # Force Index
        df["force_index"] = df["close"].diff() * df["volume"]
        df["force_index_ema13"] = df["force_index"].ewm(span=13, adjust=False).mean()
        self.feature_names.extend(["force_index", "force_index_ema13"])

        # Money Flow Index (MFI)
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        money_flow = typical_price * df["volume"]

        for period in [14, 21]:
            delta_tp = typical_price.diff()
            positive_flow = money_flow.where(delta_tp > 0, 0).rolling(period).sum()
            negative_flow = money_flow.where(delta_tp < 0, 0).rolling(period).sum()
            money_ratio = positive_flow / negative_flow
            df[f"mfi_{period}d"] = 100 - (100 / (1 + money_ratio))
            self.feature_names.append(f"mfi_{period}d")

        return df

    def _add_microstructure_features(self, df):
        """Market microstructure features (Category 5)"""

        # Amihud Illiquidity (volume impact)
        for period in [7, 14, 21]:
            df[f"amihud_{period}d"] = (
                (df["log_return_1d"].abs() / df["volume"]).rolling(period).mean()
            )
            self.feature_names.append(f"amihud_{period}d")

        # Price efficiency (autocorrelation)
        for lag in [1, 2, 3, 5]:
            df[f"return_autocorr_lag{lag}"] = (
                df["log_return_1d"]
                .rolling(30)
                .apply(lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan)
            )
            self.feature_names.append(f"return_autocorr_lag{lag}")

        # Bid-ask spread proxy (high-low as percentage of close)
        df["spread_proxy"] = (df["high"] - df["low"]) / df["close"]
        df["spread_proxy_ma7"] = df["spread_proxy"].rolling(7).mean()
        self.feature_names.extend(["spread_proxy", "spread_proxy_ma7"])

        # Trade imbalance proxy (using close position in range)
        df["trade_imbalance"] = (df["close"] - df["low"]) / (df["high"] - df["low"])
        self.feature_names.append("trade_imbalance")

        return df

    def _add_cyclical_features(self, df):
        """Cyclical/temporal features specific to crypto (Category 6)"""

        # Note: Crypto trades 24/7, but patterns exist

        # Day of week (0=Monday, 6=Sunday)
        df["day_of_week"] = df["timestamp"].dt.dayofweek

        # Encode cyclically (sin/cos to preserve circular nature)
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        self.feature_names.extend(["day_of_week_sin", "day_of_week_cos"])

        # Day of month
        df["day_of_month"] = df["timestamp"].dt.day
        df["day_of_month_sin"] = np.sin(2 * np.pi * df["day_of_month"] / 31)
        df["day_of_month_cos"] = np.cos(2 * np.pi * df["day_of_month"] / 31)
        self.feature_names.extend(["day_of_month_sin", "day_of_month_cos"])

        # Month of year
        df["month"] = df["timestamp"].dt.month
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        self.feature_names.extend(["month_sin", "month_cos"])

        # Is weekend (Sat/Sun - may have different patterns)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        self.feature_names.append("is_weekend")

        # Quarter
        df["quarter"] = df["timestamp"].dt.quarter
        self.feature_names.append("quarter")

        return df

    def _add_onchain_proxies(self, df):
        """On-chain proxies using volume (Category 7)"""

        # These are proxies in absence of real on-chain data
        # In production, replace with actual on-chain metrics

        # Volume velocity (proxy for on-chain activity)
        for window in [7, 14, 30]:
            df[f"volume_velocity_{window}d"] = (
                df["volume"].rolling(window).sum() / window
            )
            self.feature_names.append(f"volume_velocity_{window}d")

        # Large trade indicator (proxy for whale activity)
        vol_ma = df["volume"].rolling(30).mean()
        vol_std = df["volume"].rolling(30).std()
        df["large_trade_indicator"] = (df["volume"] > (vol_ma + 2 * vol_std)).astype(
            int
        )
        self.feature_names.append("large_trade_indicator")

        # Accumulation/Distribution indicator
        df["acc_dist"] = (
            (
                ((df["close"] - df["low"]) - (df["high"] - df["close"]))
                / (df["high"] - df["low"])
                * df["volume"]
            )
            .fillna(0)
            .cumsum()
        )
        self.feature_names.append("acc_dist")

        return df

    def _add_multitimeframe_features(self, df):
        """Multi-timeframe features (Category 8)"""

        # Fast/slow momentum
        fast_periods = [3, 5, 7]
        slow_periods = [14, 21, 30]

        for fast in fast_periods:
            for slow in slow_periods:
                if fast < slow:
                    fast_ret = df["close"].pct_change(fast)
                    slow_ret = df["close"].pct_change(slow)
                    df[f"momentum_ratio_{fast}_{slow}"] = fast_ret / (slow_ret + 1e-10)
                    self.feature_names.append(f"momentum_ratio_{fast}_{slow}")

        # Volatility term structure
        vol_short = df["volatility_7d"]
        vol_long = df["volatility_30d"]
        df["vol_term_structure"] = vol_short / (vol_long + 1e-10)
        self.feature_names.append("vol_term_structure")

        return df

    def get_feature_categories(self):
        """
        Group features by category for separate HMM models
        Similar to original paper's 8 categories
        """

        categories = {
            "price_action": [],
            "volatility": [],
            "momentum": [],
            "volume": [],
            "microstructure": [],
            "cyclical": [],
            "onchain": [],
            "multitimeframe": [],
        }

        for feat in self.feature_names:
            if any(
                x in feat
                for x in ["return", "ma", "hl_ratio", "oc_ratio", "gap", "price_to"]
            ):
                categories["price_action"].append(feat)
            elif any(
                x in feat for x in ["volatility", "vol", "atr", "parkinson", "realized"]
            ):
                categories["volatility"].append(feat)
            elif any(
                x in feat for x in ["rsi", "macd", "roc", "momentum", "bb", "ma_conv"]
            ):
                categories["momentum"].append(feat)
            elif any(x in feat for x in ["volume", "obv", "vpt", "force", "mfi"]):
                categories["volume"].append(feat)
            elif any(x in feat for x in ["amihud", "autocorr", "spread", "imbalance"]):
                categories["microstructure"].append(feat)
            elif any(x in feat for x in ["day_of", "month", "weekend", "quarter"]):
                categories["cyclical"].append(feat)
            elif any(x in feat for x in ["velocity", "large_trade", "acc_dist"]):
                categories["onchain"].append(feat)
            elif any(x in feat for x in ["ratio", "term_structure"]):
                categories["multitimeframe"].append(feat)

        return categories


def create_labels_triple_barrier(
    df, profit_target=0.05, stop_loss=-0.05, max_holding_period=10
):
    """
    Triple barrier method for labeling
    Adapted for crypto (higher volatility)

    Parameters:
    -----------
    df : pd.DataFrame
        Must contain 'close' column
    profit_target : float
        Upper barrier (e.g., 0.02 = 2% gain)
    stop_loss : float
        Lower barrier (e.g., -0.02 = 2% loss)
    max_holding_period : int
        Vertical barrier (days to wait)

    Returns:
    --------
    labels : pd.Series
        1 = uptrend, -1 = downtrend, 0 = sideways
    touch_times : pd.Series
        Days until barrier hit
    """

    labels = pd.Series(index=df.index, dtype=int)
    touch_times = pd.Series(index=df.index, dtype=int)

    for i in range(len(df) - max_holding_period):
        entry_price = df.loc[i, "close"]

        # Define barriers
        upper_barrier = entry_price * (1 + profit_target)
        lower_barrier = entry_price * (1 + stop_loss)

        # Check future prices
        future_prices = df.loc[i + 1 : i + max_holding_period, "close"]

        # Find first barrier hit
        upper_hit = future_prices >= upper_barrier
        lower_hit = future_prices <= lower_barrier

        if upper_hit.any():
            upper_idx = upper_hit.idxmax()
        else:
            upper_idx = np.inf

        if lower_hit.any():
            lower_idx = lower_hit.idxmax()
        else:
            lower_idx = np.inf

        # Determine label
        if upper_idx < lower_idx:
            labels.iloc[i] = 1  # Profit hit first
            touch_times.iloc[i] = upper_idx - i
        elif lower_idx < upper_idx:
            labels.iloc[i] = -1  # Stop loss hit first
            touch_times.iloc[i] = lower_idx - i
        else:
            # Vertical barrier hit (time expired)
            final_return = (future_prices.iloc[-1] - entry_price) / entry_price
            if final_return > 0:
                labels.iloc[i] = 1
            elif final_return < 0:
                labels.iloc[i] = -1
            else:
                labels.iloc[i] = 0
            touch_times.iloc[i] = max_holding_period

    # Last few rows can't be labeled
    labels.iloc[-max_holding_period:] = 0
    touch_times.iloc[-max_holding_period:] = 0

    return labels, touch_times


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("BTCUSDT Data Loader and Feature Engineering")
    print("=" * 60)

    # Initialize
    loader = BTCDataLoader()
    engineer = CryptoFeatureEngineer()

    # Load data (replace with actual data source)
    print("\n[STEP 1] Load data")
    df = loader.load_from_csv(
        r"C:\Users\It complex\Downloads\btc_hmm_lstm\btcusdt_daily_cleaned.csv"
    )
    print("Replace with actual data loading!")

    # Compute features
    print("\n[STEP 2] Engineer features")
    df_features = engineer.compute_all_features(df)

    # Get feature categories
    print("\n[STEP 3] Get feature categories")
    categories = engineer.get_feature_categories()
    for cat_name, features in categories.items():
        print(f"{cat_name}: {len(features)} features")

    # Create labels
    print("\n[STEP 4] Create labels")
    labels, touch_times = create_labels_triple_barrier(df)

    print("\n[INFO] Setup complete. Ready for HMM-LSTM training.")
