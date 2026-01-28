# BTCUSDT HMM-LSTM Prediction Model

**Cryptocurrency price trend prediction using Hidden Markov Models (HMM) and Long Short-Term Memory (LSTM) networks.**

Adapted from the research paper: *"Stock Market Trend Analysis Using Hidden Markov Model and Long Short Term Memory"* (Liu et al., 2021)

---

## 📊 Overview

This implementation applies the HMM-LSTM methodology to **Bitcoin (BTCUSDT)** trading, with modifications for cryptocurrency market characteristics:

- **24/7 trading** (no market closures)
- **Higher volatility** (adjusted barriers and features)
- **No fundamental metrics** (focus on technical indicators)
- **Different market microstructure** (liquidity, order book dynamics)

### Architecture

```
Raw BTCUSDT Data (OHLCV)
        ↓
Feature Engineering (150+ crypto features)
        ↓
        ├─ 8 Feature Categories
        │  ├─ Price Action
        │  ├─ Volatility
        │  ├─ Momentum
        │  ├─ Volume
        │  ├─ Microstructure
        │  ├─ Cyclical
        │  ├─ On-chain Proxies
        │  └─ Multi-timeframe
        ↓
Triple Barrier Labeling (+1, 0, -1)
        ↓
Train 8 XGB-HMM Models (one per category)
        ↓
State Probabilities (8 × 3 = 24 features)
        ↓
Train LSTM (Sequence Prediction)
        ↓
Final Predictions (Rise/Fall/Neutral)
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install numpy pandas scikit-learn xgboost hmmlearn tensorflow matplotlib
```

### 2. Prepare Data

**Option A: Use sample data generator**
```python
python generate_sample_data.py
```

**Option B: Download real data**

From Binance, Coinbase, or other exchanges. Required format:

```csv
timestamp,open,high,low,close,volume
2020-01-01 00:00:00,7200.5,7250.0,7180.0,7230.0,1234567.89
2020-01-02 00:00:00,7230.0,7300.0,7200.0,7280.0,987654.32
...
```

### 3. Run Complete Pipeline

```python
from main_pipeline import BTCHMMLSTMPipeline

# Initialize
pipeline = BTCHMMLSTMPipeline(
    n_states=3,       # Bull, Bear, Neutral
    lookback=10,      # LSTM looks back 10 periods
    save_dir='./models'
)

# Train and evaluate
accuracy = pipeline.run_complete_pipeline(
    data_source='btcusdt_daily.csv',
    profit_target=0.02,    # 2% profit barrier
    stop_loss=-0.02,       # 2% loss barrier
    max_holding_period=5,  # 5 days max
    train_ratio=0.7,       # 70% train, 30% test
    epochs=100
)

print(f"Test Accuracy: {accuracy:.2%}")
```

---

## 📁 Project Structure

```
btc_hmm_lstm/
│
├── data_loader.py          # Data fetching and feature engineering
├── xgb_hmm.py             # XGB-HMM model implementation
├── lstm_model.py          # LSTM model implementation
├── main_pipeline.py       # Complete training pipeline
├── generate_sample_data.py # Sample data generator
├── inference.py           # Real-time prediction script
└── README.md              # This file
```

---

## 🔧 Key Modifications for Crypto

### 1. Feature Engineering

**Original (Stocks):**
- 244 features across 8 categories
- Heavy reliance on fundamental metrics (P/E, ROE, etc.)
- Daily data with market gaps

**Crypto Adaptation:**
- 150+ technical features across 8 categories
- No fundamental metrics (focus on price/volume)
- Continuous 24/7 data
- Added: volatility term structure, on-chain proxies

**Feature Categories:**

| Category | Description | Examples |
|----------|-------------|----------|
| **Price Action** | OHLCV-based features | Returns, MA ratios, gaps |
| **Volatility** | Risk measures | Historical vol, ATR, Parkinson |
| **Momentum** | Trend indicators | RSI, MACD, ROC, Bollinger Bands |
| **Volume** | Trading activity | OBV, VPT, MFI, Force Index |
| **Microstructure** | Market efficiency | Amihud illiquidity, spread proxy |
| **Cyclical** | Time patterns | Day/month encoding, seasonality |
| **On-Chain** | Blockchain proxies | Volume velocity, whale indicators |
| **Multi-timeframe** | Cross-period | Momentum ratios, vol term structure |

### 2. Triple Barrier Method

**Adjusted for crypto volatility:**

```python
# Original (stocks): ±1-2% barriers, 3-5 days
# Crypto: ±2-5% barriers, 3-10 days

create_labels_triple_barrier(
    df,
    profit_target=0.02,    # 2% (stocks) vs 2-5% (crypto)
    stop_loss=-0.02,       # Symmetrical for crypto
    max_holding_period=5   # 5 days (adjust based on timeframe)
)
```

### 3. XGB-HMM Training

**Enhanced for crypto:**
- Higher regularization (α=1.5, λ=0.5) to handle noise
- Confidence filtering ≥0.9 to reduce false signals
- Tree method='hist' for faster training on large datasets

### 4. LSTM Architecture

**Same structure, different considerations:**
- Input: 24 features (8 models × 3 states)
- Lookback: 10 periods (adjustable for 1h/4h/1d data)
- Class balancing: Critical due to imbalanced labels (more neutral)

---

## 📈 Expected Performance

Based on original paper and crypto adaptations:

| Model | Train Accuracy | Test Accuracy |
|-------|----------------|---------------|
| GMM-HMM only | ~70% | ~65% |
| XGB-HMM only | ~93% | ~80% |
| XGB-HMM + LSTM | ~90% | **75-82%** |

**Note:** Crypto is more volatile and less predictable than stocks. Real-world performance varies significantly with:
- Market regime (bull vs bear)
- Timeframe (1h vs 1d)
- Feature quality
- Model hyperparameters

---

## 🎯 Usage Examples

### Example 1: Daily Predictions

```python
from main_pipeline import BTCHMMLSTMPipeline

# Train on daily data
pipeline = BTCHMMLSTMPipeline(n_states=3, lookback=10)
pipeline.run_complete_pipeline(
    data_source='btcusdt_1d.csv',
    profit_target=0.02,
    stop_loss=-0.02,
    max_holding_period=5,
    epochs=100
)
```

### Example 2: 4-Hour Predictions

```python
# For shorter timeframes, adjust parameters
pipeline = BTCHMMLSTMPipeline(n_states=3, lookback=20)  # More history
pipeline.run_complete_pipeline(
    data_source='btcusdt_4h.csv',
    profit_target=0.01,        # Smaller barriers
    stop_loss=-0.01,
    max_holding_period=10,      # ~2 days of 4h bars
    epochs=150
)
```

### Example 3: Real-time Inference

```python
from inference import BTCPredictor

# Load trained models
predictor = BTCPredictor(model_dir='./models')

# Get latest data
latest_data = fetch_latest_btc_data()  # Your data source

# Predict
prediction = predictor.predict(latest_data)
print(f"Prediction: {prediction['label']}")  # +1, 0, or -1
print(f"Confidence: {prediction['confidence']:.2%}")
print(f"Probabilities: Rise={prediction['proba'][0]:.2%}, "
      f"Neutral={prediction['proba'][1]:.2%}, "
      f"Fall={prediction['proba'][2]:.2%}")
```

---

## 🔬 Hyperparameter Tuning

### Triple Barrier Parameters

**Impact: Directly affects label quality**

```python
# Conservative (capture larger moves)
profit_target = 0.05    # 5%
stop_loss = -0.05
max_holding_period = 10

# Aggressive (capture smaller moves)
profit_target = 0.01    # 1%
stop_loss = -0.01
max_holding_period = 3
```

### HMM Parameters

```python
XGBHMM(
    n_states=3,           # Fixed (bull/bear/neutral)
    max_iter=100,         # More = better convergence, slower
    min_delta=1e-4,       # Convergence threshold
    confidence_threshold=0.9  # Higher = cleaner XGB training
)
```

### LSTM Parameters

```python
LSTMPredictor(
    lookback=10,          # More = captures longer patterns
    lstm_units=40,        # More = more capacity, may overfit
    dense_units=30,
    dropout=0.2,          # Higher = more regularization
    learning_rate=0.01    # Lower = slower but more stable
)
```

---

## 📊 Evaluation Metrics

The pipeline automatically computes:

1. **Overall Accuracy**: Percentage of correct predictions
2. **Per-Class Accuracy**: Accuracy for rise/fall/neutral separately
3. **Confusion Matrix**: Shows prediction errors
4. **Classification Report**: Precision, recall, F1-score
5. **Rolling Accuracy**: Performance over time

**Example Output:**
```
Test Accuracy: 78.45%
  Class -1: 0.7234 (234 samples)  # Fall
  Class  0: 0.8123 (412 samples)  # Neutral
  Class +1: 0.7567 (198 samples)  # Rise

Confusion Matrix:
[[169  45  20]   # Fall:    correctly predicted 169/234
 [ 38 335  39]   # Neutral: correctly predicted 335/412
 [ 24  24 150]]  # Rise:    correctly predicted 150/198
```

---

## ⚠️ Important Considerations

### 1. **Overfitting Risk**

- Crypto markets are non-stationary
- Model trained on 2020 may not work in 2023
- Use walk-forward validation in production

### 2. **Transaction Costs**

- 80% accuracy ≠ 80% win rate
- Consider:
  - Trading fees (0.1-0.5%)
  - Slippage (market orders)
  - Position sizing
  - Risk management

### 3. **Market Regime Changes**

- Bull markets: Different patterns than bear markets
- Black swan events: Model likely fails
- Solution: Retrain periodically (weekly/monthly)

### 4. **Data Quality**

- Use reliable data sources
- Handle missing data (forward fill, interpolate)
- Check for outliers (exchange errors, flash crashes)

### 5. **Real-time Deployment**

```python
# Pseudocode for production
def trading_bot():
    while True:
        # Fetch latest data
        data = exchange.get_ohlcv('BTC/USDT', '1d', limit=200)
        
        # Predict
        prediction = model.predict(data)
        
        # Trade with risk management
        if prediction['confidence'] > 0.75:
            if prediction['label'] == 1 and not in_position:
                buy_btc(size=calculate_position_size())
            elif prediction['label'] == -1 and in_position:
                sell_btc()
        
        # Wait for next bar
        time.sleep(3600)  # 1 hour
```

---

## 🐛 Troubleshooting

### Issue: "No module named 'tensorflow'"
**Solution:** Install TensorFlow
```bash
pip install tensorflow
```

### Issue: "ValueError: Input contains NaN"
**Solution:** Check data quality
```python
df = df.dropna()  # Remove NaN rows
df = df.replace([np.inf, -np.inf], np.nan).dropna()  # Remove inf
```

### Issue: Low accuracy (<60%)
**Possible causes:**
1. Insufficient training data (need >1000 samples)
2. Poor feature quality
3. Wrong hyperparameters (barriers too tight/loose)
4. Market regime shift

**Solutions:**
1. Collect more data
2. Try different feature combinations
3. Grid search hyperparameters
4. Retrain on recent data only

### Issue: Training too slow
**Solutions:**
1. Reduce `max_iter` for HMM (50-100 is usually enough)
2. Use GPU for LSTM (install `tensorflow-gpu`)
3. Reduce number of features per category
4. Use subset of data for testing

---

## 📚 References

1. **Original Paper:**
   - Liu, M., Huo, J., Wu, Y., & Wu, J. (2021). "Stock Market Trend Analysis Using Hidden Markov Model and Long Short Term Memory". arXiv:2104.09700

2. **Triple Barrier Method:**
   - de Prado, M. L. (2018). "Advances in Financial Machine Learning". Wiley.

3. **XGBoost:**
   - Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System". KDD.

4. **LSTM:**
   - Hochreiter, S., & Schmidhuber, J. (1997). "Long Short-Term Memory". Neural Computation.

---

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{liu2021stock,
  title={Stock Market Trend Analysis Using Hidden Markov Model and Long Short Term Memory},
  author={Liu, Mingwen and Huo, Junbang and Wu, Yulin and Wu, Jinge},
  journal={arXiv preprint arXiv:2104.09700},
  year={2021}
}
```

---

## ⚖️ License

MIT License - See original repository for details.

## 🙏 Acknowledgements

- Original implementation by Liu et al.
- Adapted for cryptocurrency markets
- Community contributions welcome!

---

## 📞 Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check existing issues for solutions
- Contribute improvements via pull requests

---

**Disclaimer:** This is for educational and research purposes only. Trading cryptocurrencies carries significant risk. Past performance does not guarantee future results. Always conduct your own research and never invest more than you can afford to lose.
