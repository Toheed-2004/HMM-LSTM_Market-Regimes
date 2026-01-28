"""
Main Training Pipeline for BTCUSDT HMM-LSTM Model

Complete workflow:
1. Load and prepare data
2. Engineer features
3. Create labels (triple barrier)
4. Train 8 XGB-HMM models (one per feature category)
5. Combine state probabilities
6. Train LSTM
7. Evaluate and save
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import (
    BTCDataLoader,
    CryptoFeatureEngineer,
    create_labels_triple_barrier,
)
from xgb_hmm import XGBHMM
from lstm_model import LSTMPredictor


class BTCHMMLSTMPipeline:
    """
    Complete training pipeline for BTCUSDT prediction
    """

    def __init__(self, n_states=3, lookback=10, save_dir="./models"):
        """
        Parameters:
        -----------
        n_states : int
            Number of HMM hidden states (3: bullish, bearish, neutral)
        lookback : int
            LSTM lookback window
        save_dir : str
            Directory to save models
        """

        self.n_states = n_states
        self.lookback = lookback
        self.save_dir = save_dir

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Components
        self.data_loader = BTCDataLoader()
        self.feature_engineer = CryptoFeatureEngineer()
        self.hmm_models = {}  # One per feature category
        self.lstm_model = None

        # Data
        self.df = None
        self.features = None
        self.labels = None
        self.feature_categories = None

    def load_data(self, filepath=None, start_date=None, end_date=None):
        """
        Load BTCUSDT data

        Parameters:
        -----------
        filepath : str or None
            Path to CSV file (priority)
        start_date : str or None
            Start date 'YYYY-MM-DD' (if fetching from API)
        end_date : str or None
            End date 'YYYY-MM-DD' (if fetching from API)
        """

        print("\n" + "=" * 60)
        print("STEP 1: Loading Data")
        print("=" * 60)

        if filepath:
            print(f"Loading from CSV: {filepath}")
            self.df = self.data_loader.load_from_csv(filepath)
        elif start_date and end_date:
            print(f"Fetching data from {start_date} to {end_date}")
            self.df = self.data_loader.fetch_data(start_date, end_date)
        else:
            raise ValueError("Provide either filepath or start_date/end_date")

        print(f"Loaded {len(self.df)} rows")
        print(
            f"Date range: {self.df['timestamp'].min()} to {self.df['timestamp'].max()}"
        )

        return self.df

    def engineer_features(self):
        """
        Compute all features
        """

        print("\n" + "=" * 60)
        print("STEP 2: Engineering Features")
        print("=" * 60)

        self.df = self.feature_engineer.compute_all_features(self.df)

        # Get feature categories
        self.feature_categories = self.feature_engineer.get_feature_categories()

        print("\nFeature Categories:")
        for cat_name, features in self.feature_categories.items():
            print(f"  {cat_name}: {len(features)} features")

        return self.df

    def create_labels(self, profit_target=0.05, stop_loss=-0.05, max_holding_period=10):
        """
        Create labels using triple barrier method

        Parameters:
        -----------
        profit_target : float
            Profit threshold (e.g., 0.02 = 2%)
        stop_loss : float
            Stop loss threshold (e.g., -0.02 = -2%)
        max_holding_period : int
            Maximum days to hold
        """

        print("\n" + "=" * 60)
        print("STEP 3: Creating Labels (Triple Barrier)")
        print("=" * 60)
        print(f"Profit target: {profit_target*100:.1f}%")
        print(f"Stop loss: {stop_loss*100:.1f}%")
        print(f"Max holding: {max_holding_period} periods")

        self.labels, touch_times = create_labels_triple_barrier(
            self.df,
            profit_target=profit_target,
            stop_loss=stop_loss,
            max_holding_period=max_holding_period,
        )

        # Add to dataframe
        self.df["label"] = self.labels
        self.df["touch_time"] = touch_times

        # Remove unlabeled rows
        valid_mask = self.df["label"].notna()
        self.df = self.df[valid_mask].reset_index(drop=True)
        self.labels = self.df["label"].values

        # Label distribution
        label_counts = pd.Series(self.labels).value_counts()
        print("\nLabel Distribution:")
        print(
            f"  Rise (+1):   {label_counts.get(1, 0):5d} ({label_counts.get(1, 0)/len(self.labels)*100:.1f}%)"
        )
        print(
            f"  Fall (-1):   {label_counts.get(-1, 0):5d} ({label_counts.get(-1, 0)/len(self.labels)*100:.1f}%)"
        )
        print(
            f"  Neutral (0): {label_counts.get(0, 0):5d} ({label_counts.get(0, 0)/len(self.labels)*100:.1f}%)"
        )

        return self.labels

    def train_hmm_models(self, train_ratio=0.7):
        """
        Train one XGB-HMM model per feature category

        Parameters:
        -----------
        train_ratio : float
            Fraction of data for training (rest for testing)
        """

        print("\n" + "=" * 60)
        print("STEP 4: Training XGB-HMM Models")
        print("=" * 60)

        # Split train/test
        split_idx = int(len(self.df) * train_ratio)
        self.train_idx = split_idx

        print(f"Train samples: {split_idx}")
        print(f"Test samples: {len(self.df) - split_idx}")

        # Train one model per category
        for cat_idx, (cat_name, feature_names) in enumerate(
            self.feature_categories.items()
        ):
            if len(feature_names) == 0:
                print(f"\n[{cat_idx+1}/8] Skipping {cat_name} (no features)")
                continue

            print(f"\n[{cat_idx+1}/8] Training {cat_name} HMM")
            print(f"  Features: {len(feature_names)}")

            # Prepare data
            X_cat = self.df[feature_names].values
            X_train = X_cat[:split_idx]

            # Train HMM
            hmm_model = XGBHMM(
                n_states=self.n_states,
                max_iter=50,
                confidence_threshold=0.9,
                verbose=False,
            )

            hmm_model.fit(X_train, lengths=[len(X_train)])

            # Save model
            model_path = os.path.join(self.save_dir, f"hmm_{cat_name}.pkl")
            hmm_model.save(model_path)

            self.hmm_models[cat_name] = hmm_model

            print(f"  ✓ Trained and saved to {model_path}")

        print(f"\n✓ All {len(self.hmm_models)} HMM models trained")

    def generate_hmm_features(self):
        """
        Generate state probabilities from all HMM models

        Returns:
        --------
        X_hmm : array (n_samples, n_states * n_models)
            Combined state probabilities from all HMM models
        """

        print("\n" + "=" * 60)
        print("STEP 5: Generating HMM State Probabilities")
        print("=" * 60)

        state_probas = []

        for cat_name, hmm_model in self.hmm_models.items():
            feature_names = self.feature_categories[cat_name]
            X_cat = self.df[feature_names].values

            # Predict state probabilities
            proba = hmm_model.predict_proba(X_cat, lengths=[len(X_cat)])
            state_probas.append(proba)

            print(f"  {cat_name}: {proba.shape}")

        # Concatenate all state probabilities
        X_hmm = np.hstack(state_probas)

        print(f"\nCombined shape: {X_hmm.shape}")
        print(
            f"  (n_samples={X_hmm.shape[0]}, "
            f"n_features={X_hmm.shape[1]} = {len(self.hmm_models)} models × {self.n_states} states)"
        )

        return X_hmm

    def train_lstm(self, X_hmm, epochs=100, batch_size=32):
        """
        Train LSTM on HMM state probabilities

        Parameters:
        -----------
        X_hmm : array (n_samples, n_features)
            State probabilities from HMM models
        epochs : int
            Training epochs
        batch_size : int
            Batch size
        """

        print("\n" + "=" * 60)
        print("STEP 6: Training LSTM Model")
        print("=" * 60)

        # Train-test split
        X_train = X_hmm[: self.train_idx]
        y_train = self.labels[: self.train_idx]

        # Train LSTM
        self.lstm_model = LSTMPredictor(
            lookback=self.lookback,
            lstm_units=40,
            dense_units=30,
            dropout=0.2,
            learning_rate=0.01,
        )

        history = self.lstm_model.fit(
            X_train,
            y_train,
            lengths=[len(X_train)],
            validation_split=0.2,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1,
        )

        # Save model
        lstm_path = os.path.join(self.save_dir, "lstm")
        self.lstm_model.save(lstm_path)

        print(f"\n✓ LSTM model saved to {lstm_path}_*")

        return history

    def evaluate(self, X_hmm):
        """
        Evaluate complete pipeline on test set

        Parameters:
        -----------
        X_hmm : array (n_samples, n_features)
            State probabilities from HMM models
        """

        print("\n" + "=" * 60)
        print("STEP 7: Evaluation on Test Set")
        print("=" * 60)

        # Test data
        X_test = X_hmm[self.train_idx :]
        y_test = self.labels[self.train_idx :]

        # Predict
        y_pred = self.lstm_model.predict(X_test, lengths=[len(X_test)])
        y_proba = self.lstm_model.predict_proba(X_test, lengths=[len(X_test)])

        # Accuracy
        accuracy = np.mean(y_pred == y_test)
        print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

        # Per-class accuracy
        for label in [-1, 0, 1]:
            mask = y_test == label
            if mask.sum() > 0:
                acc = np.mean(y_pred[mask] == label)
                print(f"  Class {label:+2d}: {acc:.4f} ({mask.sum()} samples)")

        # Confusion matrix
        from sklearn.metrics import confusion_matrix, classification_report

        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(
            classification_report(
                y_test, y_pred, target_names=["Fall", "Neutral", "Rise"]
            )
        )

        return accuracy, y_pred, y_proba

    def plot_predictions(self, save_path=None):
        """
        Visualize predictions on test set
        """

        print("\n" + "=" * 60)
        print("Plotting Results")
        print("=" * 60)

        # Get predictions
        X_hmm = self.generate_hmm_features()
        X_test = X_hmm[self.train_idx :]
        y_test = self.labels[self.train_idx :]
        y_pred = self.lstm_model.predict(X_test, lengths=[len(X_test)])

        # Get test prices
        df_test = self.df.iloc[self.train_idx :].reset_index(drop=True)

        # Skip first lookback periods (LSTM needs history)
        skip = self.lookback
        df_test = df_test.iloc[skip:].reset_index(drop=True)
        y_test = y_test[skip:]
        y_pred = y_pred[: len(y_test)]

        # Create figure
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))

        # Plot 1: Price with predictions
        ax1 = axes[0]
        ax1.plot(
            df_test["timestamp"], df_test["close"], "k-", label="BTC Price", alpha=0.7
        )

        # Color by prediction
        for i in range(len(df_test)):
            if i >= len(y_pred):
                break

            if y_pred[i] == 1:
                color = "green"
                marker = "^"
            elif y_pred[i] == -1:
                color = "red"
                marker = "v"
            else:
                color = "gray"
                marker = "o"

            ax1.scatter(
                df_test.iloc[i]["timestamp"],
                df_test.iloc[i]["close"],
                c=color,
                marker=marker,
                s=30,
                alpha=0.6,
            )

        ax1.set_xlabel("Date")
        ax1.set_ylabel("Price (USDT)")
        ax1.set_title("BTCUSDT Price with HMM-LSTM Predictions")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Accuracy over time
        ax2 = axes[1]

        # Rolling accuracy
        window = 50
        rolling_correct = np.array([y_pred[i] == y_test[i] for i in range(len(y_pred))])
        rolling_acc = pd.Series(rolling_correct.astype(float)).rolling(window).mean()

        ax2.plot(
            df_test["timestamp"][: len(rolling_acc)],
            rolling_acc,
            "b-",
            label=f"{window}-period Rolling Accuracy",
        )
        ax2.axhline(y=0.5, color="r", linestyle="--", label="Random Baseline")
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Model Performance Over Time")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Plot saved to {save_path}")
        else:
            plt.savefig(os.path.join(self.save_dir, "predictions.png"), dpi=150)
            print(f"Plot saved to {os.path.join(self.save_dir, 'predictions.png')}")

        plt.close()

    def run_complete_pipeline(
        self,
        data_source,
        profit_target=0.05,
        stop_loss=-0.05,
        max_holding_period=10,
        train_ratio=0.7,
        epochs=100,
    ):
        """
        Run complete training pipeline

        Parameters:
        -----------
        data_source : str
            Path to CSV file or 'api' to fetch
        profit_target : float
            Triple barrier profit target
        stop_loss : float
            Triple barrier stop loss
        max_holding_period : int
            Triple barrier time limit
        train_ratio : float
            Train/test split ratio
        epochs : int
            LSTM training epochs
        """

        print("\n" + "=" * 80)
        print(" " * 20 + "BTCUSDT HMM-LSTM PIPELINE")
        print("=" * 80)

        # Load data
        if data_source.endswith(".csv"):
            self.load_data(filepath=data_source)
        else:
            # Implement API fetch
            raise NotImplementedError("API fetching not implemented. Use CSV file.")

        # Engineer features
        self.engineer_features()

        # Create labels
        self.create_labels(
            profit_target=profit_target,
            stop_loss=stop_loss,
            max_holding_period=max_holding_period,
        )

        # Train HMM models
        self.train_hmm_models(train_ratio=train_ratio)

        # Generate HMM features
        X_hmm = self.generate_hmm_features()

        # Train LSTM
        self.train_lstm(X_hmm, epochs=epochs)

        # Evaluate
        accuracy, y_pred, y_proba = self.evaluate(X_hmm)

        # Plot
        self.plot_predictions()

        print("\n" + "=" * 80)
        print("PIPELINE COMPLETE!")
        print("=" * 80)
        print(f"Test Accuracy: {accuracy*100:.2f}%")
        print(f"Models saved to: {self.save_dir}")

        return accuracy


if __name__ == "__main__":
    """
    Example usage:

    python main_pipeline.py
    """

    print(__doc__)

    # Configuration
    DATA_FILE = "btcusdt_daily_cleaned.csv"  # Replace with your data file
    SAVE_DIR = "./models_btc"

    # Hyperparameters
    PROFIT_TARGET = 0.05  # 2% profit target
    STOP_LOSS = -0.05  # 2% stop loss
    MAX_HOLDING = 10  # 5 days max
    TRAIN_RATIO = 0.7  # 70% train, 30% test
    EPOCHS = 100  # LSTM epochs

    # Initialize pipeline
    pipeline = BTCHMMLSTMPipeline(n_states=3, lookback=10, save_dir=SAVE_DIR)

    # Run pipeline
    try:
        accuracy = pipeline.run_complete_pipeline(
            data_source=DATA_FILE,
            profit_target=PROFIT_TARGET,
            stop_loss=STOP_LOSS,
            max_holding_period=MAX_HOLDING,
            train_ratio=TRAIN_RATIO,
            epochs=EPOCHS,
        )

        print(f"\n✓ Final Test Accuracy: {accuracy*100:.2f}%")

    except FileNotFoundError:
        print(f"\n[ERROR] Data file not found: {DATA_FILE}")
        print("\nTo use this pipeline:")
        print("1. Download BTCUSDT historical data as CSV")
        print("2. Ensure columns: timestamp, open, high, low, close, volume")
        print("3. Update DATA_FILE path in this script")
        print("4. Run again")
