# Complete Visualization Guide for BTC HMM-LSTM

## 📊 Overview

This implementation includes **9 comprehensive visualizations** to analyze regime detection, model performance, and prediction quality.

---

## 🎨 Available Visualizations

### 1. **Regime Detection on Price Chart**
![Regime Detection Example](https://via.placeholder.com/800x400/FF6B6B/FFFFFF?text=Regime+Detection)

**What it shows:**
- BTC price line chart
- Colored background regions showing detected market regimes
  - 🔴 Red = Bearish regime
  - 🔵 Teal = Neutral regime  
  - 🟢 Green = Bullish regime

**Use case:** Identify when the market transitions between different states

**Code:**
```python
from visualizations import BTCVisualizer

viz = BTCVisualizer()
viz.plot_regime_detection(
    df=price_dataframe,      # Must have 'timestamp' and 'close'
    states=hmm_states,       # HMM state sequence (0, 1, 2)
    save_path='regime.png'
)
```

---

### 2. **State Transition Heatmap**
![Transition Matrix](https://via.placeholder.com/600x600/4ECDC4/FFFFFF?text=Transition+Matrix)

**What it shows:**
- Probability heatmap of state transitions
- Diagonal values = regime persistence
- Off-diagonal = switching probabilities

**Use case:** Understand regime stability and transition patterns

**Code:**
```python
viz.plot_state_transitions(
    transition_matrix=hmm_model.A,  # Transition probability matrix
    save_path='transitions.png'
)
```

**Typical output:**
```
From → To:    Bearish  Neutral  Bullish
Bearish:        70%      20%      10%     ← High persistence
Neutral:        20%      60%      20%     ← Moderate persistence
Bullish:        10%      30%      60%     ← High persistence
```

---

### 3. **Regime Characteristics**
![Regime Characteristics](https://via.placeholder.com/800x600/95E1D3/FFFFFF?text=Regime+Characteristics)

**What it shows (4 subplots):**
1. **Returns distribution** by regime (boxplot)
2. **Volatility** by regime
3. **Duration** of each regime
4. **Frequency** of regime occurrence

**Use case:** Understand what defines each market regime

**Code:**
```python
viz.plot_regime_characteristics(
    df=dataframe,           # Must have 'close' column
    states=hmm_states,
    save_path='characteristics.png'
)
```

**Insights:**
- Bearish: Negative returns, high volatility, short duration
- Neutral: Near-zero returns, low volatility, long duration
- Bullish: Positive returns, medium volatility, medium duration

---

### 4. **Predictions vs Actual**
![Predictions](https://via.placeholder.com/800x600/FF6B6B/FFFFFF?text=Predictions+vs+Actual)

**What it shows (2 subplots):**
1. **Price chart with prediction markers**
   - 🟢 Green dots = Predicted rise
   - ⚪ Gray dots = Predicted neutral
   - 🔴 Red dots = Predicted fall

2. **Rolling accuracy over time**
   - Blue line = Model accuracy
   - Red dashed = Random baseline (50%)
   - Green dashed = Mean accuracy

**Use case:** Visual assessment of prediction quality

**Code:**
```python
viz.plot_predictions_vs_actual(
    df=test_data,
    y_true=actual_labels,
    y_pred=predicted_labels,
    y_proba=probabilities,
    save_path='predictions.png'
)
```

---

### 5. **Confusion Matrix (Enhanced)**
![Confusion Matrix](https://via.placeholder.com/800x400/4ECDC4/FFFFFF?text=Confusion+Matrix)

**What it shows (2 matrices):**
1. **Absolute counts** - Raw prediction counts
2. **Percentages** - Row-normalized percentages

**Use case:** Identify which classes are confused most

**Code:**
```python
viz.plot_confusion_matrix(
    y_true=actual_labels,
    y_pred=predicted_labels,
    save_path='confusion.png'
)
```

**Also prints:**
```
Classification Report:
              precision    recall  f1-score   support

   Fall (-1)     0.7234    0.7260    0.7247       146
Neutral (0)     0.8123    0.8138    0.8131       247
   Rise (+1)     0.7567    0.7639    0.7603       144

    accuracy                         0.7845       537
```

---

### 6. **Probability Evolution**
![Probability Evolution](https://via.placeholder.com/800x600/95E1D3/FFFFFF?text=Probability+Evolution)

**What it shows (2 subplots):**
1. **Stacked area chart** - Probabilities sum to 100%
2. **Individual probability lines** - Track each class separately

**Use case:** Monitor model confidence and uncertainty periods

**Code:**
```python
viz.plot_probability_evolution(
    df=dataframe,
    y_proba=prediction_probabilities,  # Shape: (n_samples, 3)
    save_path='probabilities.png'
)
```

**Interpretation:**
- Flat probabilities (33/33/33) = High uncertainty
- Sharp peaks (90/5/5) = High confidence
- Frequent oscillations = Volatile predictions

---

### 7. **Multi-Model Regime Comparison**
![Multi Model](https://via.placeholder.com/800x800/FF6B6B/FFFFFF?text=Multi+Model+Comparison)

**What it shows:**
- Price chart at top
- One regime timeline per feature category
- Shows how different features detect different regimes

**Use case:** Understand consensus/disagreement across models

**Code:**
```python
viz.plot_multi_model_regimes(
    df=dataframe,
    hmm_models={
        'price_action': price_hmm,
        'volatility': vol_hmm,
        'momentum': momentum_hmm,
        # ... all 8 models
    },
    feature_categories=feature_dict,
    save_path='multi_model.png'
)
```

**Insights:**
- Consensus across models = Strong regime signal
- Disagreement = Transitional period or mixed signals

---

### 8. **Training Convergence**
![Convergence](https://via.placeholder.com/800x400/4ECDC4/FFFFFF?text=Training+Convergence)

**What it shows:**
- Log-likelihood improvement per iteration
- Best iteration marked with star
- Improvement annotations between iterations

**Use case:** Verify HMM training has converged

**Code:**
```python
viz.plot_training_convergence(
    log_likelihood_history=hmm_model.log_likelihood_history,
    model_name="Price Action HMM",
    save_path='convergence.png'
)
```

**Good convergence:**
- Steady increase in log-likelihood
- Plateaus after 50-200 iterations
- Small fluctuations near end

**Bad convergence:**
- Large oscillations
- Never plateaus
- Decreasing log-likelihood

---

### 9. **Performance Metrics Dashboard**
![Performance Dashboard](https://via.placeholder.com/1000x800/95E1D3/FFFFFF?text=Performance+Dashboard)

**What it shows (6 panels):**
1. **Per-class accuracy** bar chart
2. **Precision/Recall/F1** horizontal bars
3. **Confidence distribution** histogram
4. **Accuracy vs confidence** scatter plot
5. **Class balance** comparison (true vs predicted)
6. **Summary statistics** text box

**Use case:** Complete model evaluation in one view

**Code:**
```python
viz.plot_performance_metrics(
    y_true=actual_labels,
    y_pred=predicted_labels,
    y_proba=probabilities,
    save_path='performance.png'
)
```

**Key metrics displayed:**
- Overall accuracy
- High-confidence accuracy
- Precision/Recall/F1 (weighted)
- Mean/median/std confidence
- Sample counts

---

## 🚀 Quick Start

### Option 1: Auto-generate All Visualizations

```python
from visualizations import BTCVisualizer

viz = BTCVisualizer()

viz.create_complete_report(
    df=your_dataframe,
    states=hmm_states,
    transition_matrix=A_matrix,
    y_true=actual_labels,
    y_pred=predicted_labels,
    y_proba=probabilities,
    hmm_models=all_trained_models,      # Optional
    feature_categories=feature_groups,  # Optional
    log_likelihood_history=log_liks,    # Optional
    save_dir='./visualizations'
)
```

**Output:**
```
./visualizations/
├── 01_regime_detection.png
├── 02_state_transitions.png
├── 03_regime_characteristics.png
├── 04_predictions_vs_actual.png
├── 05_confusion_matrix.png
├── 06_probability_evolution.png
├── 07_multi_model_regimes.png
├── 08_training_convergence.png
└── 09_performance_metrics.png
```

### Option 2: Integrated with Training Pipeline

```python
from main_pipeline import BTCHMMLSTMPipeline

pipeline = BTCHMMLSTMPipeline(n_states=3, save_dir='./models')

# Train and auto-visualize
pipeline.run_complete_pipeline(
    data_source='btcusdt_data.csv',
    profit_target=0.02,
    stop_loss=-0.02,
    epochs=100
)

# Visualizations automatically saved to:
# ./models/visualizations/
```

### Option 3: Demo with Synthetic Data

```bash
python demo_visualizations.py
```

**Interactive menu:**
```
1. Generate individual plot demos
2. Generate complete report demo
3. Show usage examples
4. Generate all demos
5. Exit
```

---

## 🎨 Customization

### Change Colors

```python
viz = BTCVisualizer()

# Customize regime colors
viz.regime_colors = {
    0: '#E74C3C',  # Red - Bearish
    1: '#F39C12',  # Orange - Neutral
    2: '#27AE60'   # Green - Bullish
}

# Customize regime names
viz.regime_names = {
    0: 'Bear Market',
    1: 'Sideways',
    2: 'Bull Market'
}
```

### Change Figure Size/Quality

```python
viz = BTCVisualizer(
    figsize=(20, 12),  # Width x Height in inches
    dpi=300            # Resolution (150=standard, 300=high-quality)
)
```

### Custom Label Colors

```python
viz.label_colors = {
    -1: '#C0392B',  # Dark red for fall
    0: '#7F8C8D',   # Gray for neutral
    1: '#229954'    # Dark green for rise
}
```

---

## 📋 Data Requirements

### For Each Visualization

| Visualization | Required Data | Shape |
|---------------|---------------|-------|
| Regime Detection | `df`, `states` | df: (n, 2+), states: (n,) |
| State Transitions | `transition_matrix` | (n_states, n_states) |
| Regime Characteristics | `df`, `states` | df: (n, 2+), states: (n,) |
| Predictions vs Actual | `df`, `y_true`, `y_pred`, `y_proba` | Various |
| Confusion Matrix | `y_true`, `y_pred` | Both: (n,) |
| Probability Evolution | `df`, `y_proba` | df: (n, 1+), y_proba: (n, 3) |
| Multi-Model Regimes | `df`, `hmm_models`, `feature_categories` | Complex |
| Training Convergence | `log_likelihood_history` | List of floats |
| Performance Metrics | `y_true`, `y_pred`, `y_proba` | Various |

**Column requirements:**
- `df` must have: `'timestamp'` and `'close'` (minimum)
- Additional helpful columns: `'returns'`, `'volatility'`

---

## 💡 Interpretation Guide

### Reading Regime Detection

**Strong Regimes:**
- Long continuous colored regions
- Clear transitions between colors
- Price trends align with regime colors

**Weak/Noisy Regimes:**
- Rapid color changes
- Short duration regimes
- Price trends don't match regimes

### Reading Transition Matrix

**Persistent Regimes:**
- High diagonal values (>60%)
- Low off-diagonal values (<20%)
- Means: Regimes last a long time

**Unstable Regimes:**
- Low diagonal values (<50%)
- High off-diagonal values (>30%)
- Means: Frequent regime switches

### Reading Confusion Matrix

**Good Model:**
- High values on diagonal (>70%)
- Low values off diagonal (<15%)
- Balanced across classes

**Poor Model:**
- Low diagonal values (<60%)
- High off-diagonal confusion
- Severe class imbalance

---

## 🐛 Troubleshooting

### Issue: "ValueError: x and y must have same first dimension"

**Cause:** Length mismatch between data and predictions

**Solution:**
```python
# LSTM predictions skip first `lookback` samples
skip = lstm_model.lookback
df = df.iloc[skip:]
y_true = y_true[skip:]
y_pred = y_pred[:len(y_true)]
```

### Issue: "KeyError: 'timestamp'"

**Cause:** Dataframe missing required column

**Solution:**
```python
# Ensure timestamp column exists
if 'timestamp' not in df.columns:
    df['timestamp'] = pd.date_range(start='2020-01-01', periods=len(df))
```

### Issue: Plots are blank/empty

**Cause:** Data all NaN or zero length

**Solution:**
```python
# Check data
print(df.isnull().sum())
print(len(states))
print(len(y_pred))

# Remove NaNs
df = df.dropna()
```

### Issue: "ImportError: No module named 'seaborn'"

**Solution:**
```bash
pip install seaborn matplotlib
```

---

## 📊 Example Output Analysis

### Scenario: Good Model Performance

```
Visualizations show:
✓ Regime Detection: Clear, persistent regimes
✓ Transitions: High diagonal (>70%)
✓ Characteristics: Distinct return distributions
✓ Predictions: Accuracy >75%, stable over time
✓ Confusion: Strong diagonal, minimal confusion
✓ Probabilities: High confidence (>0.7) most of time
✓ Convergence: Smooth, plateaus quickly
✓ Metrics: Balanced precision/recall/F1
```

### Scenario: Overfitting

```
Warning signs:
❌ Train accuracy: 95%, Test accuracy: 60%
❌ Probabilities: Either 0.99 or 0.33 (no middle)
❌ Confusion: Perfect on some classes, terrible on others
❌ Convergence: Many iterations, still improving
❌ Predictions: Excellent on train, poor on test
```

**Solution:** Increase regularization, reduce model complexity

### Scenario: Underfitting

```
Warning signs:
❌ All accuracies around 50-60%
❌ Regimes change too frequently (noisy)
❌ Transition matrix: All values similar (~33%)
❌ Probabilities: Always around 0.33 (uniform)
❌ Convergence: Plateaus immediately
```

**Solution:** Add features, increase model complexity

---

## 🎯 Best Practices

### 1. Always Generate Complete Report

```python
# Don't just look at accuracy numbers
# Visual inspection is critical!
viz.create_complete_report(...)
```

### 2. Check Training Convergence First

```python
# Before trusting results, verify training worked
viz.plot_training_convergence(log_likelihood_history)
```

### 3. Compare Multiple Models

```python
# Don't rely on single feature category
viz.plot_multi_model_regimes(...)
```

### 4. Monitor Confidence

```python
# Low confidence predictions are unreliable
# Consider filtering predictions by confidence >0.7
```

### 5. Validate on Unseen Data

```python
# Train/test split is not enough
# Use walk-forward validation for time series
```

---

## 📝 Checklist for Analysis

Before deploying model, verify:

- [ ] Regime detection shows clear, persistent states
- [ ] Transition matrix has high diagonal (>60%)
- [ ] Regime characteristics are distinctly different
- [ ] Test accuracy >70% and stable over time
- [ ] Confusion matrix diagonal >70%
- [ ] Prediction confidence >60% on average
- [ ] Training converged (plateaued log-likelihood)
- [ ] Performance metrics balanced across classes
- [ ] No severe overfitting (train vs test gap <15%)

---

## 🔗 Integration Examples

### With Backtesting

```python
from visualizations import BTCVisualizer
import pandas as pd

# Run backtest
backtest_results = run_backtest(model, data)

# Visualize
viz = BTCVisualizer()
viz.plot_predictions_vs_actual(
    df=backtest_results['df'],
    y_true=backtest_results['actual'],
    y_pred=backtest_results['predicted'],
    y_proba=backtest_results['probabilities']
)
```

### With Live Trading

```python
# Store predictions over time
predictions_log = []

while trading:
    pred = model.predict(latest_data)
    predictions_log.append({
        'timestamp': datetime.now(),
        'prediction': pred['label'],
        'confidence': pred['confidence']
    })
    
    # Weekly visualization
    if len(predictions_log) % 168 == 0:  # 1 week
        df_log = pd.DataFrame(predictions_log)
        viz.plot_probability_evolution(df_log, ...)
```

### With Hyperparameter Tuning

```python
# Compare different configurations
configs = [
    {'profit': 0.01, 'loss': -0.01},
    {'profit': 0.02, 'loss': -0.02},
    {'profit': 0.03, 'loss': -0.03}
]

for i, config in enumerate(configs):
    model = train_model(config)
    viz.plot_performance_metrics(
        y_true, y_pred, y_proba,
        save_path=f'config_{i}_performance.png'
    )
```

---

## 📚 Additional Resources

- **Matplotlib Docs:** https://matplotlib.org/
- **Seaborn Gallery:** https://seaborn.pydata.org/examples/index.html
- **Color Palettes:** https://coolors.co/
- **Plot Ideas:** https://python-graph-gallery.com/

---

## 🙏 Credits

Visualization module created for the BTC HMM-LSTM project.
Based on best practices from quantitative finance and machine learning.

---

**Remember:** Visualizations are not just for presentations - they're critical debugging and validation tools. Always visualize before deploying!
