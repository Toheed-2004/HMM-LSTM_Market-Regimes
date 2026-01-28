"""
Visualization Demo Script

Run this to see all available visualizations with sample data
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from visualizations import BTCVisualizer


def generate_demo_data():
    """Generate synthetic data for demonstration"""
    
    print("Generating demo data...")
    
    # Generate 500 days of data
    n_days = 500
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='D')
    
    # Generate price with regimes
    np.random.seed(42)
    price = [30000]
    states = []
    
    for i in range(n_days - 1):
        # Change regime every 50-100 days
        if i % 70 == 0:
            current_regime = np.random.choice([0, 1, 2])
        
        states.append(current_regime)
        
        # Different dynamics per regime
        if current_regime == 0:  # Bearish
            drift = -0.001
            vol = 0.03
        elif current_regime == 1:  # Neutral
            drift = 0
            vol = 0.02
        else:  # Bullish
            drift = 0.002
            vol = 0.025
        
        change = np.random.normal(drift, vol)
        price.append(price[-1] * (1 + change))
    
    states.append(states[-1])  # Add last state
    
    # Create dataframe
    df = pd.DataFrame({
        'timestamp': dates,
        'close': price,
        'returns': pd.Series(price).pct_change() * 100
    })
    
    # Add volatility
    df['volatility'] = df['returns'].rolling(20).std()
    
    # Generate predictions (with some noise)
    y_true = np.random.choice([-1, 0, 1], size=n_days, p=[0.3, 0.4, 0.3])
    
    # Predictions are mostly correct but with errors
    y_pred = y_true.copy()
    error_indices = np.random.choice(n_days, size=int(n_days * 0.2), replace=False)
    y_pred[error_indices] = np.random.choice([-1, 0, 1], size=len(error_indices))
    
    # Generate probabilities
    y_proba = np.random.dirichlet([2, 2, 2], size=n_days)
    # Boost probability for predicted class
    for i in range(n_days):
        pred_class_idx = {-1: 2, 0: 1, 1: 0}[y_pred[i]]
        y_proba[i, pred_class_idx] += 0.3
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
    
    # Transition matrix (typical for crypto)
    transition_matrix = np.array([
        [0.7, 0.2, 0.1],  # From bearish
        [0.2, 0.6, 0.2],  # From neutral
        [0.1, 0.3, 0.6]   # From bullish
    ])
    
    # Log-likelihood history (convergence)
    log_likelihood_history = [-1000 + 100*np.log(i+1) + np.random.randn()*5 
                              for i in range(50)]
    
    print(f"✓ Generated {n_days} days of data")
    
    return df, np.array(states), transition_matrix, y_true, y_pred, y_proba, log_likelihood_history


def demo_individual_plots():
    """Demo each plot individually"""
    
    print("\n" + "="*70)
    print(" "*20 + "INDIVIDUAL PLOT DEMOS")
    print("="*70)
    
    # Generate data
    df, states, transition_matrix, y_true, y_pred, y_proba, log_ll = generate_demo_data()
    
    # Initialize visualizer
    viz = BTCVisualizer(figsize=(15, 8), dpi=120)
    
    # Create output directory
    import os
    os.makedirs('./demo_plots', exist_ok=True)
    
    # Demo 1: Regime Detection
    print("\n[1] Regime Detection on Price Chart")
    print("-" * 70)
    viz.plot_regime_detection(
        df, states,
        title="Demo: Market Regime Detection",
        save_path='./demo_plots/demo_01_regime_detection.png'
    )
    print("Shows: Price chart with colored backgrounds for detected regimes")
    print("Use case: Identify when market shifts between bull/bear/neutral")
    
    # Demo 2: State Transitions
    print("\n[2] State Transition Heatmap")
    print("-" * 70)
    viz.plot_state_transitions(
        transition_matrix,
        save_path='./demo_plots/demo_02_state_transitions.png'
    )
    print("Shows: Probability of transitioning between states")
    print("Use case: Understand regime persistence and switching patterns")
    
    # Demo 3: Regime Characteristics
    print("\n[3] Regime Characteristics")
    print("-" * 70)
    viz.plot_regime_characteristics(
        df, states,
        save_path='./demo_plots/demo_03_regime_characteristics.png'
    )
    print("Shows: Returns, volatility, duration, and frequency by regime")
    print("Use case: Understand what defines each market regime")
    
    # Demo 4: Predictions vs Actual
    print("\n[4] Predictions vs Actual Labels")
    print("-" * 70)
    viz.plot_predictions_vs_actual(
        df, y_true, y_pred, y_proba,
        save_path='./demo_plots/demo_04_predictions_vs_actual.png'
    )
    print("Shows: Price chart with prediction markers and rolling accuracy")
    print("Use case: Visual assessment of model performance over time")
    
    # Demo 5: Confusion Matrix
    print("\n[5] Confusion Matrix")
    print("-" * 70)
    viz.plot_confusion_matrix(
        y_true, y_pred,
        save_path='./demo_plots/demo_05_confusion_matrix.png'
    )
    print("Shows: Detailed error analysis with counts and percentages")
    print("Use case: Identify which classes are confused most")
    
    # Demo 6: Probability Evolution
    print("\n[6] Probability Evolution")
    print("-" * 70)
    viz.plot_probability_evolution(
        df, y_proba,
        save_path='./demo_plots/demo_06_probability_evolution.png'
    )
    print("Shows: How prediction probabilities change over time")
    print("Use case: Track model confidence and uncertainty periods")
    
    # Demo 7: Training Convergence
    print("\n[7] Training Convergence")
    print("-" * 70)
    viz.plot_training_convergence(
        log_ll, model_name="Demo HMM",
        save_path='./demo_plots/demo_07_training_convergence.png'
    )
    print("Shows: Log-likelihood improvement during training")
    print("Use case: Verify model has converged properly")
    
    # Demo 8: Performance Metrics
    print("\n[8] Performance Metrics Dashboard")
    print("-" * 70)
    viz.plot_performance_metrics(
        y_true, y_pred, y_proba,
        save_path='./demo_plots/demo_08_performance_metrics.png'
    )
    print("Shows: Comprehensive metrics (accuracy, precision, recall, F1, etc.)")
    print("Use case: Complete model evaluation in one view")
    
    print("\n" + "="*70)
    print("✓ All demo plots saved to ./demo_plots/")
    print("="*70)


def demo_complete_report():
    """Demo complete report generation"""
    
    print("\n" + "="*70)
    print(" "*20 + "COMPLETE REPORT DEMO")
    print("="*70)
    
    # Generate data
    df, states, transition_matrix, y_true, y_pred, y_proba, log_ll = generate_demo_data()
    
    # Initialize visualizer
    viz = BTCVisualizer()
    
    # Create complete report
    viz.create_complete_report(
        df=df,
        states=states,
        transition_matrix=transition_matrix,
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        hmm_models=None,  # Would include all HMM models in real scenario
        feature_categories=None,
        log_likelihood_history=log_ll,
        save_dir='./demo_complete_report'
    )
    
    print("\n" + "="*70)
    print("Complete report includes:")
    print("  ✓ Regime detection visualization")
    print("  ✓ State transition analysis")
    print("  ✓ Regime characteristics")
    print("  ✓ Prediction accuracy plots")
    print("  ✓ Confusion matrices")
    print("  ✓ Probability evolution")
    print("  ✓ Training convergence")
    print("  ✓ Performance metrics dashboard")
    print("="*70)


def show_usage_examples():
    """Show code examples for using visualizations"""
    
    print("\n" + "="*70)
    print(" "*20 + "USAGE EXAMPLES")
    print("="*70)
    
    print("""
EXAMPLE 1: Quick Single Plot
────────────────────────────────────────────────────────────────────

from visualizations import BTCVisualizer

viz = BTCVisualizer()

# Plot regime detection
viz.plot_regime_detection(
    df=your_dataframe,          # Must have 'timestamp' and 'close'
    states=hmm_states,           # Array of state sequence
    save_path='regime_plot.png'
)


EXAMPLE 2: Complete Report (Recommended)
────────────────────────────────────────────────────────────────────

from visualizations import BTCVisualizer

viz = BTCVisualizer()

viz.create_complete_report(
    df=df,                              # Price data
    states=states,                      # HMM states
    transition_matrix=A_matrix,         # Transition probabilities
    y_true=actual_labels,               # True labels
    y_pred=predicted_labels,            # Predictions
    y_proba=prediction_probabilities,   # Probabilities
    hmm_models=trained_hmm_models,      # All HMM models (optional)
    feature_categories=feature_cats,    # Feature groupings (optional)
    log_likelihood_history=log_liks,    # Training history (optional)
    save_dir='./visualizations'         # Output directory
)


EXAMPLE 3: Integrate with Main Pipeline
────────────────────────────────────────────────────────────────────

from main_pipeline import BTCHMMLSTMPipeline

pipeline = BTCHMMLSTMPipeline(n_states=3, save_dir='./models')

# Train models
pipeline.run_complete_pipeline(
    data_source='btcusdt_data.csv',
    epochs=100
)

# Visualizations are automatically generated in:
# ./models/visualizations/


EXAMPLE 4: Custom Visualization
────────────────────────────────────────────────────────────────────

from visualizations import BTCVisualizer

viz = BTCVisualizer(figsize=(20, 10), dpi=200)  # Custom size/quality

# Customize colors
viz.regime_colors = {
    0: '#FF0000',  # Red
    1: '#00FF00',  # Green
    2: '#0000FF'   # Blue
}

# Customize names
viz.regime_names = {
    0: 'Crash',
    1: 'Consolidation',
    2: 'Rally'
}

# Generate plot with custom settings
viz.plot_regime_detection(df, states, save_path='custom_plot.png')


EXAMPLE 5: Compare Multiple Models
────────────────────────────────────────────────────────────────────

# After training multiple HMM models
viz.plot_multi_model_regimes(
    df=df,
    hmm_models={
        'price': price_hmm,
        'volume': volume_hmm,
        'momentum': momentum_hmm
    },
    feature_categories=feature_cats,
    save_path='multi_model_comparison.png'
)

# Shows how different feature categories detect different regimes
    """)
    
    print("="*70)


def interactive_menu():
    """Interactive menu for demo"""
    
    while True:
        print("\n" + "="*70)
        print(" "*15 + "BTC HMM-LSTM VISUALIZATION DEMO")
        print("="*70)
        print("\nChoose an option:")
        print("  1. Generate individual plot demos")
        print("  2. Generate complete report demo")
        print("  3. Show usage examples")
        print("  4. Generate all demos")
        print("  5. Exit")
        print("="*70)
        
        choice = input("\nYour choice (1-5): ").strip()
        
        if choice == '1':
            demo_individual_plots()
            input("\nPress Enter to continue...")
        
        elif choice == '2':
            demo_complete_report()
            input("\nPress Enter to continue...")
        
        elif choice == '3':
            show_usage_examples()
            input("\nPress Enter to continue...")
        
        elif choice == '4':
            demo_individual_plots()
            demo_complete_report()
            show_usage_examples()
            input("\nPress Enter to continue...")
        
        elif choice == '5':
            print("\n✓ Exiting demo. Thank you!")
            break
        
        else:
            print("\n❌ Invalid choice. Please enter 1-5.")


if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║                                                                ║
    ║       BTC HMM-LSTM VISUALIZATION TOOLKIT DEMO                  ║
    ║                                                                ║
    ║  This demo showcases all available visualizations with         ║
    ║  synthetic data. In real usage, replace with your own data.    ║
    ║                                                                ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    try:
        interactive_menu()
    except KeyboardInterrupt:
        print("\n\n✓ Demo interrupted. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
