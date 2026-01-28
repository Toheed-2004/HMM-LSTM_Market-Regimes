"""
Real-time Inference for BTCUSDT Predictions

Load trained models and make predictions on new data
"""

import numpy as np
import pandas as pd
import pickle
import os
from CORE_MODULES.data_loader import CryptoFeatureEngineer


class BTCPredictor:
    """
    Real-time prediction using trained HMM-LSTM models
    """

    def __init__(self, model_dir="./models"):
        """
        Load all trained models

        Parameters:
        -----------
        model_dir : str
            Directory containing saved models
        """

        self.model_dir = model_dir
        self.hmm_models = {}
        self.lstm_model = None
        self.feature_engineer = CryptoFeatureEngineer()

        # Load models
        self._load_models()

    def _load_models(self):
        """Load HMM and LSTM models"""

        print("Loading models...")

        # Load HMM models
        categories = [
            "price_action",
            "volatility",
            "momentum",
            "volume",
            "microstructure",
            "cyclical",
            "onchain",
            "multitimeframe",
        ]

        for cat in categories:
            model_path = os.path.join(self.model_dir, f"hmm_{cat}.pkl")

            if os.path.exists(model_path):
                from CORE_MODULES.xgb_hmm import XGBHMM

                hmm_model = XGBHMM()
                hmm_model.load(model_path)
                self.hmm_models[cat] = hmm_model
                print(f"  ✓ Loaded {cat} HMM")
            else:
                print(f"  ✗ Missing {cat} HMM (skipping)")

        if len(self.hmm_models) == 0:
            raise ValueError(f"No HMM models found in {self.model_dir}")

        # Load LSTM model
        lstm_path = os.path.join(self.model_dir, "lstm")
        if os.path.exists(f"{lstm_path}_model.h5"):
            from CORE_MODULES.lstm_model import LSTMPredictor

            self.lstm_model = LSTMPredictor()
            self.lstm_model.load(lstm_path)
            print(f"  ✓ Loaded LSTM model")
        else:
            raise ValueError(f"LSTM model not found at {lstm_path}_model.h5")

        print(f"\n✓ Loaded {len(self.hmm_models)} HMM models + 1 LSTM model")

    def prepare_data(self, df):
        """
        Prepare data for prediction

        Parameters:
        -----------
        df : pd.DataFrame
            Raw OHLCV data (at least 200 rows for feature computation)

        Returns:
        --------
        df_features : pd.DataFrame
            Engineered features
        """

        if len(df) < 200:
            print(
                f"[WARNING] Only {len(df)} rows provided. Need 200+ for stable features."
            )

        # Compute features
        df_features = self.feature_engineer.compute_all_features(df)

        return df_features

    def predict(self, df, return_proba=True):
        """
        Make prediction on new data

        Parameters:
        -----------
        df : pd.DataFrame
            Raw OHLCV data (timestamp, open, high, low, close, volume)
        return_proba : bool
            Return probabilities in addition to label

        Returns:
        --------
        prediction : dict
            {
                'label': int (-1, 0, 1),
                'confidence': float (max probability),
                'proba': array [p_rise, p_neutral, p_fall],
                'timestamp': timestamp of prediction
            }
        """

        # Prepare features
        df_features = self.prepare_data(df)

        if len(df_features) < self.lstm_model.lookback:
            raise ValueError(
                f"Need at least {self.lstm_model.lookback} rows after feature "
                f"engineering. Provided data results in {len(df_features)} rows."
            )

        # Get feature categories
        feature_categories = self.feature_engineer.get_feature_categories()

        # Generate HMM state probabilities
        state_probas = []

        for cat_name, hmm_model in self.hmm_models.items():
            feature_names = feature_categories[cat_name]
            X_cat = df_features[feature_names].values

            # Predict state probabilities
            proba = hmm_model.predict_proba(X_cat, lengths=[len(X_cat)])
            state_probas.append(proba)

        # Concatenate
        X_hmm = np.hstack(state_probas)

        # LSTM prediction
        proba = self.lstm_model.predict_proba(X_hmm, lengths=[len(X_hmm)])
        label = self.lstm_model.predict(X_hmm, lengths=[len(X_hmm)])

        # Get latest prediction
        latest_proba = proba[-1]
        latest_label = label[-1]
        confidence = np.max(latest_proba)

        # Create prediction dict
        prediction = {
            "label": int(latest_label),
            "confidence": float(confidence),
            "proba": latest_proba.tolist(),
            "timestamp": df_features["timestamp"].iloc[-1],
        }

        return prediction

    def predict_sequence(self, df):
        """
        Predict for entire sequence (useful for backtesting)

        Parameters:
        -----------
        df : pd.DataFrame
            Raw OHLCV data

        Returns:
        --------
        predictions : pd.DataFrame
            Predictions for each timestamp
        """

        # Prepare features
        df_features = self.prepare_data(df)

        # Get feature categories
        feature_categories = self.feature_engineer.get_feature_categories()

        # Generate HMM state probabilities
        state_probas = []

        for cat_name, hmm_model in self.hmm_models.items():
            feature_names = feature_categories[cat_name]
            X_cat = df_features[feature_names].values

            proba = hmm_model.predict_proba(X_cat, lengths=[len(X_cat)])
            state_probas.append(proba)

        # Concatenate
        X_hmm = np.hstack(state_probas)

        # LSTM predictions
        proba = self.lstm_model.predict_proba(X_hmm, lengths=[len(X_hmm)])
        labels = self.lstm_model.predict(X_hmm, lengths=[len(X_hmm)])

        # Create results dataframe
        # Note: First lookback periods don't have predictions
        skip = self.lstm_model.lookback

        results = pd.DataFrame(
            {
                "timestamp": df_features["timestamp"].iloc[skip:].values,
                "close": df_features["close"].iloc[skip:].values,
                "prediction": labels,
                "confidence": np.max(proba, axis=1),
                "prob_rise": proba[:, 0] if proba.shape[1] == 3 else proba[:, 2],
                "prob_neutral": proba[:, 1],
                "prob_fall": proba[:, 2] if proba.shape[1] == 3 else proba[:, 0],
            }
        )

        return results


def example_usage():
    """
    Example: Load models and make predictions
    """

    print("=" * 60)
    print("BTCUSDT Predictor - Example Usage")
    print("=" * 60)

    # Load models
    predictor = BTCPredictor(model_dir="./models_btc")

    # Load test data (replace with your data source)
    print("\nLoading test data...")
    df = pd.read_csv("btcusdt_daily_sample.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"Loaded {len(df)} rows")

    # Example 1: Predict on latest data
    print("\n" + "=" * 60)
    print("Example 1: Latest Prediction")
    print("=" * 60)

    latest_data = df.tail(200)  # Use last 200 rows
    prediction = predictor.predict(latest_data)

    print(f"\nTimestamp: {prediction['timestamp']}")
    print(f"Prediction: {prediction['label']}")

    label_map = {-1: "FALL", 0: "NEUTRAL", 1: "RISE"}
    print(f"Signal: {label_map[prediction['label']]}")
    print(f"Confidence: {prediction['confidence']:.2%}")
    print(f"\nProbabilities:")
    print(f"  Rise:    {prediction['proba'][0]:.2%}")
    print(f"  Neutral: {prediction['proba'][1]:.2%}")
    print(f"  Fall:    {prediction['proba'][2]:.2%}")

    # Trading signal
    if prediction["confidence"] > 0.7:
        if prediction["label"] == 1:
            print("\n🟢 STRONG BUY SIGNAL")
        elif prediction["label"] == -1:
            print("\n🔴 STRONG SELL SIGNAL")
        else:
            print("\n⚪ NEUTRAL - HOLD")
    else:
        print(f"\n⚠️  LOW CONFIDENCE - No action recommended")

    # Example 2: Predict sequence (backtest)
    print("\n" + "=" * 60)
    print("Example 2: Sequence Predictions (Backtest)")
    print("=" * 60)

    test_data = df.tail(500)  # Last 500 rows
    predictions = predictor.predict_sequence(test_data)

    print(f"\nGenerated {len(predictions)} predictions")
    print(f"\nSample predictions:")
    print(predictions.head(10).to_string())

    # Calculate accuracy (if you have labels)
    # accuracy = (predictions['prediction'] == true_labels).mean()
    # print(f"\nBacktest Accuracy: {accuracy:.2%}")

    # Save predictions
    output_file = "predictions.csv"
    predictions.to_csv(output_file, index=False)
    print(f"\n✓ Predictions saved to {output_file}")


def live_trading_example():
    """
    Example: Continuous prediction for live trading

    Note: This is pseudocode - adapt to your exchange API
    """

    print(
        """
    ====================================================================
    Live Trading Example (Pseudocode)
    ====================================================================
    
    import time
    import ccxt  # Exchange library
    
    # Initialize
    exchange = ccxt.binance()
    predictor = BTCPredictor(model_dir='./models_btc')
    
    # Trading loop
    while True:
        # Fetch latest data
        ohlcv = exchange.fetch_ohlcv('BTC/USDT', '1d', limit=200)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        # Predict
        prediction = predictor.predict(df)
        
        print(f"[{prediction['timestamp']}] Signal: {prediction['label']}, "
              f"Confidence: {prediction['confidence']:.2%}")
        
        # Execute trade (with risk management)
        if prediction['confidence'] > 0.75:
            if prediction['label'] == 1:
                # Buy signal
                portfolio_pct = 0.1  # Risk 10% of portfolio
                amount = calculate_position_size(portfolio_pct)
                exchange.create_market_buy_order('BTC/USDT', amount)
                print(f"✓ Bought {amount} BTC")
                
            elif prediction['label'] == -1:
                # Sell signal
                balance = exchange.fetch_balance()
                btc_amount = balance['BTC']['free']
                if btc_amount > 0:
                    exchange.create_market_sell_order('BTC/USDT', btc_amount)
                    print(f"✓ Sold {btc_amount} BTC")
        
        # Wait for next bar
        time.sleep(86400)  # 1 day for daily predictions
    
    ====================================================================
    """
    )


if __name__ == "__main__":
    # Run examples
    try:
        example_usage()
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print("\nMake sure you have:")
        print("1. Trained models in ./models_btc/")
        print("2. Sample data: btcusdt_daily_sample.csv")
        print("\nRun these first:")
        print("  python generate_sample_data.py")
        print("  python main_pipeline.py")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback

        traceback.print_exc()

    # Show live trading example
    print("\n" + "=" * 60)
    live_trading_example()
