"""
LSTM Model for BTCUSDT Trend Prediction
Takes state probabilities from XGB-HMM as input
"""

import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split


class LSTMPredictor:
    """
    LSTM model for predicting crypto trends from HMM state probabilities

    Uses TensorFlow/Keras backend
    """

    def __init__(
        self,
        lookback=10,
        lstm_units=40,
        dense_units=30,
        dropout=0.2,
        learning_rate=0.01,
    ):
        """
        Parameters:
        -----------
        lookback : int
            Number of past time steps to use (default 10)
        lstm_units : int
            LSTM layer size (default 40)
        dense_units : int
            Dense layer size (default 30)
        dropout : float
            Dropout rate (default 0.2)
        learning_rate : float
            Learning rate for SGD (default 0.01)
        """

        self.lookback = lookback
        self.lstm_units = lstm_units
        self.dense_units = dense_units
        self.dropout = dropout
        self.learning_rate = learning_rate

        self.model = None
        self.scaler = None
        self.label_encoder = None

    def _create_sequences(self, X, y, lengths):
        """
        Create sequences for LSTM

        Parameters:
        -----------
        X : array (n_samples, n_features)
            State probabilities from HMM models
        y : array (n_samples,)
            Labels (-1, 0, 1)
        lengths : list
            Sequence lengths

        Returns:
        --------
        X_seq : array (n_sequences, lookback, n_features)
            Sequence data
        y_seq : array (n_sequences,)
            Labels
        """

        X_seq = []
        y_seq = []

        start_idx = 0
        for length in lengths:
            end_idx = start_idx + length

            X_segment = X[start_idx:end_idx]
            y_segment = y[start_idx:end_idx]

            # Create sequences within this segment
            for i in range(len(X_segment) - self.lookback):
                X_seq.append(X_segment[i : i + self.lookback])
                y_seq.append(y_segment[i + self.lookback])

            start_idx = end_idx

        return np.array(X_seq), np.array(y_seq)

    def _balance_classes(self, X, y):
        """
        Balance classes using random oversampling

        For crypto: Often imbalanced (e.g., more neutral than up/down)
        """

        from collections import Counter

        # Count classes
        class_counts = Counter(y)
        max_count = max(class_counts.values())

        X_balanced = []
        y_balanced = []

        for label in class_counts.keys():
            # Get samples for this class
            mask = y == label
            X_class = X[mask]
            y_class = y[mask]

            # Oversample to match max_count
            n_samples = len(X_class)
            n_needed = max_count - n_samples

            if n_needed > 0:
                # Random oversampling
                indices = np.random.choice(n_samples, n_needed, replace=True)
                X_class = np.vstack([X_class, X_class[indices]])
                y_class = np.hstack([y_class, y_class[indices]])

            X_balanced.append(X_class)
            y_balanced.append(y_class)

        X_balanced = np.vstack(X_balanced)
        y_balanced = np.hstack(y_balanced)

        # Shuffle
        shuffle_idx = np.random.permutation(len(X_balanced))
        X_balanced = X_balanced[shuffle_idx]
        y_balanced = y_balanced[shuffle_idx]

        return X_balanced, y_balanced

    def fit(
        self, X, y, lengths, validation_split=0.2, epochs=100, batch_size=32, verbose=1
    ):
        """
        Fit LSTM model

        Parameters:
        -----------
        X : array (n_samples, n_features)
            State probabilities from multiple HMM models
            Typically (n_samples, 8*3=24) for 8 models × 3 states
        y : array (n_samples,)
            Labels (-1, 0, 1)
        lengths : list
            Sequence lengths
        validation_split : float
            Fraction of data for validation
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        verbose : int
            Verbosity level

        Returns:
        --------
        history : dict
            Training history
        """

        try:
            from tensorflow import keras
            from keras import layers, optimizers
            from keras.callbacks import EarlyStopping, ReduceLROnPlateau
        except ImportError:
            raise ImportError(
                "TensorFlow/Keras required. Install with: pip install tensorflow"
            )

        print("=" * 60)
        print("Training LSTM Model")
        print("=" * 60)
        print(f"Input shape: {X.shape}")
        print(f"Labels: {len(y)}")
        print(f"Sequences: {len(lengths)}")

        # Normalize features
        self.scaler = MinMaxScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Create sequences
        print(f"\nCreating sequences (lookback={self.lookback})...")
        X_seq, y_seq = self._create_sequences(X_scaled, y, lengths)
        print(f"Sequence shape: {X_seq.shape}")
        print(f"Labels: {len(y_seq)}")

        # Encode labels to 0,1,2
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y_seq)

        # Balance classes (using integer labels)
        print("\nBalancing classes...")
        X_balanced, y_balanced_int = self._balance_classes(X_seq, y_encoded)
        print(f"Balanced shape: {X_balanced.shape}")

        # Convert to one-hot AFTER balancing
        n_classes = len(np.unique(y_balanced_int))
        y_balanced_onehot = keras.utils.to_categorical(y_balanced_int, n_classes)

        # Train-validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X_balanced,
            y_balanced_onehot,
            test_size=validation_split,
            random_state=42,
            stratify=y_balanced_int,  # Use integer labels for stratification
        )

        print(f"\nTrain samples: {len(X_train)}")
        print(f"Val samples: {len(X_val)}")

        # Build model
        print("\nBuilding LSTM architecture...")

        n_features = X_seq.shape[2]

        self.model = keras.Sequential(
            [
                # Input
                layers.Input(shape=(self.lookback, n_features)),
                # Dropout
                layers.Dropout(self.dropout),
                # LSTM
                layers.LSTM(self.lstm_units, return_sequences=False),
                layers.BatchNormalization(),
                layers.LeakyReLU(alpha=0.02),
                # Dense hidden
                layers.Dropout(self.dropout),
                layers.Dense(self.dense_units, kernel_initializer="glorot_normal"),
                layers.BatchNormalization(),
                layers.LeakyReLU(alpha=0.02),
                # Output
                layers.Dropout(self.dropout),
                layers.Dense(n_classes, activation="softmax"),
            ]
        )

        # Compile
        optimizer = optimizers.SGD(
            learning_rate=self.learning_rate, momentum=0.9, nesterov=True, decay=1e-4
        )

        self.model.compile(
            loss="categorical_crossentropy", optimizer=optimizer, metrics=["accuracy"]
        )

        print(self.model.summary())

        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor="val_loss", patience=20, restore_best_weights=True, verbose=1
            ),
            ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6, verbose=1
            ),
        ]

        # Train
        print("\nTraining...")
        history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
        )

        # Evaluate
        train_loss, train_acc = self.model.evaluate(X_train, y_train, verbose=0)
        val_loss, val_acc = self.model.evaluate(X_val, y_val, verbose=0)

        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")

        return history.history

    # def fit(
    #     self, X, y, lengths, validation_split=0.2, epochs=100, batch_size=32, verbose=1
    # ):
    #     """
    #     Fit LSTM model

    #     Parameters:
    #     -----------
    #     X : array (n_samples, n_features)
    #         State probabilities from multiple HMM models
    #         Typically (n_samples, 8*3=24) for 8 models × 3 states
    #     y : array (n_samples,)
    #         Labels (-1, 0, 1)
    #     lengths : list
    #         Sequence lengths
    #     validation_split : float
    #         Fraction of data for validation
    #     epochs : int
    #         Number of training epochs
    #     batch_size : int
    #         Batch size
    #     verbose : int
    #         Verbosity level

    #     Returns:
    #     --------
    #     history : dict
    #         Training history
    #     """

    #     try:
    #         from tensorflow import keras
    #         from keras import layers, optimizers
    #         from keras.callbacks import EarlyStopping, ReduceLROnPlateau
    #     except ImportError:
    #         raise ImportError(
    #             "TensorFlow/Keras required. Install with: pip install tensorflow"
    #         )

    #     print("=" * 60)
    #     print("Training LSTM Model")
    #     print("=" * 60)
    #     print(f"Input shape: {X.shape}")
    #     print(f"Labels: {len(y)}")
    #     print(f"Sequences: {len(lengths)}")

    #     # Normalize features
    #     self.scaler = MinMaxScaler()
    #     X_scaled = self.scaler.fit_transform(X)

    #     # Create sequences
    #     print(f"\nCreating sequences (lookback={self.lookback})...")
    #     X_seq, y_seq = self._create_sequences(X_scaled, y, lengths)
    #     print(f"Sequence shape: {X_seq.shape}")
    #     print(f"Labels: {len(y_seq)}")

    #     # Encode labels to 0,1,2
    #     self.label_encoder = LabelEncoder()
    #     y_encoded = self.label_encoder.fit_transform(y_seq)

    #     # Balance classes
    #     print("\nBalancing classes...")
    #     X_balanced, y_balanced = self._balance_classes(X_seq, y_encoded)
    #     print(f"Balanced shape: {X_balanced.shape}")

    #     # Convert to one-hot
    #     n_classes = len(np.unique(y_encoded))
    #     y_onehot = keras.utils.to_categorical(y_encoded, n_classes)

    #     # Train-validation split
    #     X_train, X_val, y_train, y_val = train_test_split(
    #         X_balanced,
    #         y_balanced,
    #         test_size=validation_split,
    #         random_state=42,
    #         stratify=np.argmax(y_balanced, axis=1),
    #     )

    #     print(f"\nTrain samples: {len(X_train)}")
    #     print(f"Val samples: {len(X_val)}")

    #     # Build model
    #     print("\nBuilding LSTM architecture...")

    #     n_features = X_seq.shape[2]

    #     self.model = keras.Sequential(
    #         [
    #             # Input
    #             layers.Input(shape=(self.lookback, n_features)),
    #             # Dropout
    #             layers.Dropout(self.dropout),
    #             # LSTM
    #             layers.LSTM(self.lstm_units, return_sequences=False),
    #             layers.BatchNormalization(),
    #             layers.LeakyReLU(alpha=0.02),
    #             # Dense hidden
    #             layers.Dropout(self.dropout),
    #             layers.Dense(self.dense_units, kernel_initializer="glorot_normal"),
    #             layers.BatchNormalization(),
    #             layers.LeakyReLU(alpha=0.02),
    #             # Output
    #             layers.Dropout(self.dropout),
    #             layers.Dense(n_classes, activation="softmax"),
    #         ]
    #     )

    #     # Compile
    #     optimizer = optimizers.SGD(
    #         learning_rate=self.learning_rate, momentum=0.9, nesterov=True, decay=1e-4
    #     )

    #     self.model.compile(
    #         loss="categorical_crossentropy", optimizer=optimizer, metrics=["accuracy"]
    #     )

    #     print(self.model.summary())

    #     # Callbacks
    #     callbacks = [
    #         EarlyStopping(
    #             monitor="val_loss", patience=20, restore_best_weights=True, verbose=1
    #         ),
    #         ReduceLROnPlateau(
    #             monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6, verbose=1
    #         ),
    #     ]

    #     # Train
    #     print("\nTraining...")
    #     history = self.model.fit(
    #         X_train,
    #         y_train,
    #         validation_data=(X_val, y_val),
    #         epochs=epochs,
    #         batch_size=batch_size,
    #         callbacks=callbacks,
    #         verbose=verbose,
    #     )

    #     # Evaluate
    #     train_loss, train_acc = self.model.evaluate(X_train, y_train, verbose=0)
    #     val_loss, val_acc = self.model.evaluate(X_val, y_val, verbose=0)

    #     print("\n" + "=" * 60)
    #     print("Training Complete!")
    #     print("=" * 60)
    #     print(f"Train Accuracy: {train_acc:.4f}")
    #     print(f"Val Accuracy: {val_acc:.4f}")

    #     return history.history

    def predict_proba(self, X, lengths=None):
        """
        Predict probabilities for each class

        Parameters:
        -----------
        X : array (n_samples, n_features)
            State probabilities from HMM
        lengths : list or None
            Sequence lengths (None = single sequence)

        Returns:
        --------
        proba : array (n_samples, n_classes)
            Probabilities for each class
        """

        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")

        if lengths is None:
            lengths = [len(X)]

        # Scale
        X_scaled = self.scaler.transform(X)

        # Create sequences
        X_seq, _ = self._create_sequences(X_scaled, np.zeros(len(X)), lengths)

        # Predict
        proba = self.model.predict(X_seq, verbose=0)

        return proba

    def predict(self, X, lengths=None):
        """
        Predict class labels

        Returns:
        --------
        labels : array (n_samples,)
            Predicted labels in original encoding (-1, 0, 1)
        """

        proba = self.predict_proba(X, lengths)
        encoded = np.argmax(proba, axis=1)
        labels = self.label_encoder.inverse_transform(encoded)

        return labels

    def save(self, filepath):
        """Save model to file"""
        # Save Keras model
        self.model.save(f"{filepath}_model.h5")

        # Save scaler and encoder
        with open(f"{filepath}_scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)

        with open(f"{filepath}_encoder.pkl", "wb") as f:
            pickle.dump(self.label_encoder, f)

        # Save config
        config = {
            "lookback": self.lookback,
            "lstm_units": self.lstm_units,
            "dense_units": self.dense_units,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
        }
        with open(f"{filepath}_config.pkl", "wb") as f:
            pickle.dump(config, f)

        print(f"[INFO] Model saved to {filepath}_*")

    def load(self, filepath):
        """Load model from file"""
        try:
            from tensorflow import keras
        except ImportError:
            raise ImportError("TensorFlow/Keras required")

        # Load Keras model
        self.model = keras.models.load_model(f"{filepath}_model.h5")

        # Load scaler and encoder
        with open(f"{filepath}_scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)

        with open(f"{filepath}_encoder.pkl", "rb") as f:
            self.label_encoder = pickle.load(f)

        # Load config
        with open(f"{filepath}_config.pkl", "rb") as f:
            config = pickle.load(f)

        self.lookback = config["lookback"]
        self.lstm_units = config["lstm_units"]
        self.dense_units = config["dense_units"]
        self.dropout = config["dropout"]
        self.learning_rate = config["learning_rate"]

        print(f"[INFO] Model loaded from {filepath}_*")
        return self


if __name__ == "__main__":
    # Test with synthetic data
    print("Testing LSTM implementation...")

    # Synthetic data: 8 HMM models × 3 states = 24 features
    np.random.seed(42)
    n_samples = 1000
    n_features = 24  # 8 models × 3 states

    X = np.random.rand(n_samples, n_features)  # State probabilities
    y = np.random.choice([-1, 0, 1], size=n_samples)  # Labels
    lengths = [250, 250, 250, 250]  # 4 sequences

    # Train model
    lstm = LSTMPredictor(lookback=10, lstm_units=40)
    history = lstm.fit(X, y, lengths, epochs=5, verbose=1)

    # Predict
    proba = lstm.predict_proba(X, lengths)
    labels = lstm.predict(X, lengths)

    print(f"\nPredicted labels: {labels[:20]}")
    print(f"Prediction probabilities shape: {proba.shape}")

    # Save
    lstm.save("/home/claude/btc_hmm_lstm/test_lstm")
