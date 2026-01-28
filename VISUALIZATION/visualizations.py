"""
Comprehensive Visualization Tools for BTC HMM-LSTM

Visualizations:
1. Regime Detection (HMM states overlay on price)
2. State Transition Heatmap
3. Feature Importance by Regime
4. LSTM Predictions vs Actuals
5. Confusion Matrix with Details
6. Performance Metrics Over Time
7. Probability Evolution
8. Drawdown Analysis
9. Multi-Model Regime Comparison
10. Training Convergence
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class BTCVisualizer:
    """
    Complete visualization suite for HMM-LSTM crypto prediction
    """
    
    def __init__(self, figsize=(15, 8), dpi=150):
        self.figsize = figsize
        self.dpi = dpi
        
        # Color schemes
        self.regime_colors = {
            0: '#FF6B6B',  # Red - Bearish
            1: '#4ECDC4',  # Teal - Neutral
            2: '#95E1D3',  # Light Green - Bullish
        }
        
        self.regime_names = {
            0: 'Bearish',
            1: 'Neutral', 
            2: 'Bullish'
        }
        
        self.label_colors = {
            -1: '#E74C3C',  # Red - Fall
            0: '#95A5A6',   # Gray - Neutral
            1: '#2ECC71'    # Green - Rise
        }
    
    def plot_regime_detection(self, df, states, title="Detected Market Regimes",
                             save_path=None):
        """
        Plot 1: Price with colored background showing detected regimes
        
        Parameters:
        -----------
        df : pd.DataFrame
            Must have 'timestamp' and 'close' columns
        states : array
            HMM state sequence (0, 1, 2)
        title : str
            Plot title
        save_path : str or None
            Path to save figure
        """
        
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Plot price
        ax.plot(df['timestamp'], df['close'], 'k-', linewidth=2, 
                label='BTC Price', zorder=3)
        
        # Add regime backgrounds
        for i in range(len(df)):
            if i >= len(states):
                break
            
            state = states[i]
            color = self.regime_colors[state]
            
            # Draw vertical span for this regime
            if i < len(df) - 1:
                ax.axvspan(df['timestamp'].iloc[i], 
                          df['timestamp'].iloc[i+1],
                          alpha=0.3, color=color, zorder=1)
        
        # Add legend for regimes
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=self.regime_colors[0], alpha=0.3, 
                  label=f'State 0: {self.regime_names[0]}'),
            Patch(facecolor=self.regime_colors[1], alpha=0.3,
                  label=f'State 1: {self.regime_names[1]}'),
            Patch(facecolor=self.regime_colors[2], alpha=0.3,
                  label=f'State 2: {self.regime_names[2]}'),
        ]
        
        ax.legend(handles=legend_elements, loc='upper left', fontsize=12)
        
        ax.set_xlabel('Date', fontsize=14)
        ax.set_ylabel('Price (USDT)', fontsize=14)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def plot_state_transitions(self, transition_matrix, save_path=None):
        """
        Plot 2: Heatmap of state transition probabilities
        
        Parameters:
        -----------
        transition_matrix : array (n_states, n_states)
            HMM transition probability matrix A
        save_path : str or None
            Path to save figure
        """
        
        fig, ax = plt.subplots(figsize=(10, 8), dpi=self.dpi)
        
        # Create heatmap
        sns.heatmap(transition_matrix, annot=True, fmt='.3f', 
                   cmap='YlOrRd', cbar_kws={'label': 'Probability'},
                   square=True, linewidths=2, ax=ax)
        
        # Labels
        labels = [self.regime_names[i] for i in range(len(transition_matrix))]
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_yticklabels(labels, fontsize=12, rotation=0)
        
        ax.set_xlabel('To State', fontsize=14, fontweight='bold')
        ax.set_ylabel('From State', fontsize=14, fontweight='bold')
        ax.set_title('State Transition Probability Matrix', 
                    fontsize=16, fontweight='bold')
        
        # Add persistence values
        for i in range(len(transition_matrix)):
            persistence = transition_matrix[i, i]
            ax.text(i + 0.5, i - 0.3, f'Persistence:\n{persistence:.1%}',
                   ha='center', va='bottom', fontsize=10, 
                   fontweight='bold', color='darkblue')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def plot_regime_characteristics(self, df, states, save_path=None):
        """
        Plot 3: Box plots showing price characteristics by regime
        
        Parameters:
        -----------
        df : pd.DataFrame
            Must have 'close' and computed returns
        states : array
            HMM state sequence
        save_path : str or None
            Path to save figure
        """
        
        # Compute returns if not present
        if 'returns' not in df.columns:
            df['returns'] = df['close'].pct_change() * 100
        
        # Compute volatility if not present
        if 'volatility' not in df.columns:
            df['volatility'] = df['returns'].rolling(20).std()
        
        # Add states to dataframe
        df_plot = df.copy()
        df_plot['state'] = states[:len(df_plot)]
        df_plot['state_name'] = df_plot['state'].map(self.regime_names)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=self.dpi)
        
        # Plot 1: Returns distribution by regime
        ax1 = axes[0, 0]
        df_plot.boxplot(column='returns', by='state_name', ax=ax1)
        ax1.set_xlabel('Regime', fontsize=12)
        ax1.set_ylabel('Daily Returns (%)', fontsize=12)
        ax1.set_title('Returns Distribution by Regime', fontsize=14, fontweight='bold')
        ax1.get_figure().suptitle('')  # Remove default title
        ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # Plot 2: Volatility by regime
        ax2 = axes[0, 1]
        df_plot.boxplot(column='volatility', by='state_name', ax=ax2)
        ax2.set_xlabel('Regime', fontsize=12)
        ax2.set_ylabel('Volatility (20-day)', fontsize=12)
        ax2.set_title('Volatility by Regime', fontsize=14, fontweight='bold')
        ax2.get_figure().suptitle('')
        
        # Plot 3: Regime duration
        ax3 = axes[1, 0]
        
        # Calculate regime durations
        durations = []
        current_state = states[0]
        current_duration = 1
        
        for i in range(1, len(states)):
            if states[i] == current_state:
                current_duration += 1
            else:
                durations.append({'state': current_state, 'duration': current_duration})
                current_state = states[i]
                current_duration = 1
        
        durations.append({'state': current_state, 'duration': current_duration})
        df_durations = pd.DataFrame(durations)
        df_durations['state_name'] = df_durations['state'].map(self.regime_names)
        
        df_durations.boxplot(column='duration', by='state_name', ax=ax3)
        ax3.set_xlabel('Regime', fontsize=12)
        ax3.set_ylabel('Duration (periods)', fontsize=12)
        ax3.set_title('Regime Duration Distribution', fontsize=14, fontweight='bold')
        ax3.get_figure().suptitle('')
        
        # Plot 4: Regime frequency
        ax4 = axes[1, 1]
        regime_counts = pd.Series(states).value_counts().sort_index()
        regime_labels = [self.regime_names[i] for i in regime_counts.index]
        
        bars = ax4.bar(regime_labels, regime_counts.values, 
                      color=[self.regime_colors[i] for i in regime_counts.index],
                      alpha=0.7, edgecolor='black', linewidth=2)
        
        # Add percentages
        total = len(states)
        for i, (bar, count) in enumerate(zip(bars, regime_counts.values)):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{count}\n({count/total*100:.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax4.set_xlabel('Regime', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title('Regime Frequency', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def plot_predictions_vs_actual(self, df, y_true, y_pred, y_proba=None,
                                   save_path=None):
        """
        Plot 4: Price chart with predictions vs actual labels
        
        Parameters:
        -----------
        df : pd.DataFrame
            Must have 'timestamp' and 'close'
        y_true : array
            True labels (-1, 0, 1)
        y_pred : array
            Predicted labels (-1, 0, 1)
        y_proba : array or None
            Prediction probabilities (n_samples, 3)
        save_path : str or None
            Path to save figure
        """
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 10), dpi=self.dpi, 
                                sharex=True)
        
        # Plot 1: Price with predictions
        ax1 = axes[0]
        ax1.plot(df['timestamp'], df['close'], 'k-', linewidth=2, 
                label='BTC Price', alpha=0.7)
        
        # Scatter predictions
        for label in [-1, 0, 1]:
            mask = (y_pred == label)
            label_name = {-1: 'Predicted Fall', 0: 'Predicted Neutral', 
                         1: 'Predicted Rise'}[label]
            
            ax1.scatter(df['timestamp'][mask], df['close'][mask],
                       c=self.label_colors[label], s=50, alpha=0.6,
                       marker='o', label=label_name, edgecolors='black',
                       linewidth=0.5)
        
        ax1.set_ylabel('Price (USDT)', fontsize=14)
        ax1.set_title('LSTM Predictions on Price Chart', 
                     fontsize=16, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Prediction accuracy over time
        ax2 = axes[1]
        
        # Rolling accuracy
        correct = (y_pred == y_true).astype(int)
        window = min(50, len(correct) // 10)
        rolling_acc = pd.Series(correct).rolling(window, min_periods=1).mean()
        
        ax2.plot(df['timestamp'], rolling_acc, 'b-', linewidth=2,
                label=f'{window}-period Rolling Accuracy')
        ax2.axhline(y=0.5, color='r', linestyle='--', linewidth=2,
                   label='Random Baseline (50%)')
        ax2.axhline(y=rolling_acc.mean(), color='g', linestyle='--', 
                   linewidth=2, label=f'Mean Accuracy ({rolling_acc.mean():.1%})')
        
        ax2.fill_between(df['timestamp'], 0, rolling_acc, alpha=0.3)
        
        ax2.set_xlabel('Date', fontsize=14)
        ax2.set_ylabel('Accuracy', fontsize=14)
        ax2.set_title('Model Performance Over Time', 
                     fontsize=16, fontweight='bold')
        ax2.set_ylim([0, 1])
        ax2.legend(loc='lower left', fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """
        Plot 5: Enhanced confusion matrix with percentages
        
        Parameters:
        -----------
        y_true : array
            True labels
        y_pred : array
            Predicted labels
        save_path : str or None
            Path to save figure
        """
        
        from sklearn.metrics import confusion_matrix, classification_report
        
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Compute percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=self.dpi)
        
        # Plot 1: Absolute counts
        ax1 = axes[0]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   square=True, cbar_kws={'label': 'Count'},
                   linewidths=2, ax=ax1)
        
        labels = ['Fall (-1)', 'Neutral (0)', 'Rise (+1)']
        ax1.set_xticklabels(labels, fontsize=11)
        ax1.set_yticklabels(labels, fontsize=11, rotation=0)
        ax1.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
        ax1.set_ylabel('True Label', fontsize=13, fontweight='bold')
        ax1.set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
        
        # Plot 2: Percentages
        ax2 = axes[1]
        
        # Create annotation with both count and percentage
        annot = np.empty_like(cm).astype(str)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f'{cm[i,j]}\n({cm_percent[i,j]:.1f}%)'
        
        sns.heatmap(cm_percent, annot=annot, fmt='', cmap='RdYlGn',
                   square=True, cbar_kws={'label': 'Percentage (%)'},
                   linewidths=2, ax=ax2, vmin=0, vmax=100)
        
        ax2.set_xticklabels(labels, fontsize=11)
        ax2.set_yticklabels(labels, fontsize=11, rotation=0)
        ax2.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
        ax2.set_ylabel('True Label', fontsize=13, fontweight='bold')
        ax2.set_title('Confusion Matrix (Percentages)', 
                     fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
        
        # Print classification report
        print("\nClassification Report:")
        print("="*60)
        print(classification_report(y_true, y_pred, 
                                   target_names=labels, digits=4))
    
    def plot_probability_evolution(self, df, y_proba, save_path=None):
        """
        Plot 6: Evolution of prediction probabilities over time
        
        Parameters:
        -----------
        df : pd.DataFrame
            Must have 'timestamp'
        y_proba : array (n_samples, 3)
            Prediction probabilities [P(rise), P(neutral), P(fall)]
        save_path : str or None
            Path to save figure
        """
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 10), dpi=self.dpi,
                                sharex=True)
        
        # Plot 1: Stacked area plot
        ax1 = axes[0]
        
        ax1.fill_between(df['timestamp'], 0, y_proba[:, 0],
                        color=self.label_colors[1], alpha=0.7, 
                        label='P(Rise)')
        ax1.fill_between(df['timestamp'], y_proba[:, 0], 
                        y_proba[:, 0] + y_proba[:, 1],
                        color=self.label_colors[0], alpha=0.7,
                        label='P(Neutral)')
        ax1.fill_between(df['timestamp'], 
                        y_proba[:, 0] + y_proba[:, 1], 1.0,
                        color=self.label_colors[-1], alpha=0.7,
                        label='P(Fall)')
        
        ax1.set_ylabel('Probability', fontsize=14)
        ax1.set_title('Prediction Probability Evolution (Stacked)',
                     fontsize=16, fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.legend(loc='upper right', fontsize=12)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Plot 2: Individual probability lines
        ax2 = axes[1]
        
        ax2.plot(df['timestamp'], y_proba[:, 0], 
                color=self.label_colors[1], linewidth=2, 
                label='P(Rise)', alpha=0.8)
        ax2.plot(df['timestamp'], y_proba[:, 1],
                color=self.label_colors[0], linewidth=2,
                label='P(Neutral)', alpha=0.8)
        ax2.plot(df['timestamp'], y_proba[:, 2],
                color=self.label_colors[-1], linewidth=2,
                label='P(Fall)', alpha=0.8)
        
        # Add confidence threshold line
        ax2.axhline(y=0.7, color='black', linestyle='--', linewidth=2,
                   alpha=0.5, label='High Confidence (0.7)')
        
        ax2.set_xlabel('Date', fontsize=14)
        ax2.set_ylabel('Probability', fontsize=14)
        ax2.set_title('Individual Probability Trends',
                     fontsize=16, fontweight='bold')
        ax2.set_ylim([0, 1])
        ax2.legend(loc='upper right', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def plot_multi_model_regimes(self, df, hmm_models, feature_categories,
                                save_path=None):
        """
        Plot 7: Compare regime detection across different HMM models
        
        Parameters:
        -----------
        df : pd.DataFrame
            Feature dataframe
        hmm_models : dict
            Dictionary of trained HMM models {category_name: model}
        feature_categories : dict
            Dictionary of feature names {category_name: [features]}
        save_path : str or None
            Path to save figure
        """
        
        n_models = len(hmm_models)
        fig, axes = plt.subplots(n_models + 1, 1, 
                                figsize=(15, 3*(n_models+1)), 
                                dpi=self.dpi, sharex=True)
        
        # Plot price at top
        ax_price = axes[0]
        ax_price.plot(df['timestamp'], df['close'], 'k-', linewidth=2)
        ax_price.set_ylabel('Price (USDT)', fontsize=12)
        ax_price.set_title('BTC Price', fontsize=14, fontweight='bold')
        ax_price.grid(True, alpha=0.3)
        
        # Plot each model's regime detection
        for idx, (cat_name, hmm_model) in enumerate(hmm_models.items()):
            ax = axes[idx + 1]
            
            # Get features for this category
            features = feature_categories[cat_name]
            X_cat = df[features].values
            
            # Predict states
            states = hmm_model.predict_states(X_cat, lengths=[len(X_cat)])
            
            # Plot regime bars
            for i in range(len(states)):
                color = self.regime_colors[states[i]]
                if i < len(df):
                    ax.axvspan(df['timestamp'].iloc[i],
                              df['timestamp'].iloc[min(i+1, len(df)-1)],
                              alpha=0.8, color=color)
            
            ax.set_ylabel(cat_name.replace('_', ' ').title(), 
                         fontsize=11, fontweight='bold')
            ax.set_yticks([])
            ax.grid(True, alpha=0.3, axis='x')
        
        axes[-1].set_xlabel('Date', fontsize=14)
        
        # Add overall title
        fig.suptitle('Regime Detection Across Feature Categories',
                    fontsize=16, fontweight='bold', y=0.995)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=self.regime_colors[0], alpha=0.8,
                  label=self.regime_names[0]),
            Patch(facecolor=self.regime_colors[1], alpha=0.8,
                  label=self.regime_names[1]),
            Patch(facecolor=self.regime_colors[2], alpha=0.8,
                  label=self.regime_names[2]),
        ]
        axes[0].legend(handles=legend_elements, loc='upper right', 
                      fontsize=10, ncol=3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def plot_training_convergence(self, log_likelihood_history, 
                                  model_name="HMM", save_path=None):
        """
        Plot 8: Training convergence (log-likelihood over iterations)
        
        Parameters:
        -----------
        log_likelihood_history : list
            Log-likelihood at each iteration
        model_name : str
            Model name for title
        save_path : str or None
            Path to save figure
        """
        
        fig, ax = plt.subplots(figsize=(12, 6), dpi=self.dpi)
        
        iterations = np.arange(1, len(log_likelihood_history) + 1)
        
        # Plot log-likelihood
        ax.plot(iterations, log_likelihood_history, 'b-', 
               linewidth=2, marker='o', markersize=4, label='Log-Likelihood')
        
        # Mark best iteration
        best_iter = np.argmax(log_likelihood_history)
        best_ll = log_likelihood_history[best_iter]
        ax.scatter(best_iter + 1, best_ll, color='red', s=200, 
                  marker='*', zorder=5, label=f'Best (Iter {best_iter+1})')
        
        # Add improvement annotations
        if len(log_likelihood_history) > 1:
            for i in range(1, len(log_likelihood_history)):
                improvement = log_likelihood_history[i] - log_likelihood_history[i-1]
                if improvement > 0:
                    ax.annotate(f'+{improvement:.2f}',
                              xy=(i+1, log_likelihood_history[i]),
                              xytext=(5, 5), textcoords='offset points',
                              fontsize=8, color='green', alpha=0.7)
        
        ax.set_xlabel('Iteration', fontsize=14)
        ax.set_ylabel('Log-Likelihood', fontsize=14)
        ax.set_title(f'{model_name} Training Convergence',
                    fontsize=16, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Add statistics box
        textstr = f'Iterations: {len(log_likelihood_history)}\n'
        textstr += f'Best LL: {best_ll:.2f}\n'
        textstr += f'Initial LL: {log_likelihood_history[0]:.2f}\n'
        textstr += f'Improvement: {best_ll - log_likelihood_history[0]:.2f}'
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
               verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def plot_performance_metrics(self, y_true, y_pred, y_proba,
                                save_path=None):
        """
        Plot 9: Comprehensive performance metrics dashboard
        
        Parameters:
        -----------
        y_true : array
            True labels
        y_pred : array
            Predicted labels
        y_proba : array
            Prediction probabilities
        save_path : str or None
            Path to save figure
        """
        
        from sklearn.metrics import (accuracy_score, precision_score, 
                                     recall_score, f1_score, roc_curve, auc)
        
        fig = plt.figure(figsize=(16, 10), dpi=self.dpi)
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Per-class accuracy
        ax1 = fig.add_subplot(gs[0, 0])
        
        accuracies = []
        labels_list = [-1, 0, 1]
        for label in labels_list:
            mask = (y_true == label)
            if mask.sum() > 0:
                acc = (y_pred[mask] == label).mean()
                accuracies.append(acc)
            else:
                accuracies.append(0)
        
        bars = ax1.bar(['Fall', 'Neutral', 'Rise'], accuracies,
                      color=[self.label_colors[l] for l in labels_list],
                      alpha=0.7, edgecolor='black', linewidth=2)
        
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.1%}', ha='center', va='bottom', 
                    fontsize=11, fontweight='bold')
        
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_title('Per-Class Accuracy', fontsize=13, fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. Precision, Recall, F1
        ax2 = fig.add_subplot(gs[0, 1])
        
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        metrics = [precision, recall, f1]
        metric_names = ['Precision', 'Recall', 'F1-Score']
        
        bars = ax2.barh(metric_names, metrics, color=['skyblue', 'lightcoral', 'lightgreen'],
                       alpha=0.7, edgecolor='black', linewidth=2)
        
        for bar, metric in zip(bars, metrics):
            width = bar.get_width()
            ax2.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{metric:.3f}', ha='left', va='center',
                    fontsize=11, fontweight='bold')
        
        ax2.set_xlabel('Score', fontsize=12)
        ax2.set_title('Overall Metrics', fontsize=13, fontweight='bold')
        ax2.set_xlim([0, 1])
        ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. Confidence distribution
        ax3 = fig.add_subplot(gs[0, 2])
        
        confidence = np.max(y_proba, axis=1)
        
        ax3.hist(confidence, bins=30, color='steelblue', alpha=0.7,
                edgecolor='black', linewidth=1.5)
        ax3.axvline(confidence.mean(), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {confidence.mean():.3f}')
        ax3.axvline(0.7, color='green', linestyle='--',
                   linewidth=2, label='Threshold: 0.7')
        
        ax3.set_xlabel('Confidence', fontsize=12)
        ax3.set_ylabel('Frequency', fontsize=12)
        ax3.set_title('Prediction Confidence Distribution',
                     fontsize=13, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. Correct vs Incorrect by confidence
        ax4 = fig.add_subplot(gs[1, :])
        
        correct = (y_pred == y_true)
        confidence_bins = np.linspace(0, 1, 11)
        bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
        
        correct_rates = []
        counts = []
        
        for i in range(len(confidence_bins) - 1):
            mask = (confidence >= confidence_bins[i]) & (confidence < confidence_bins[i+1])
            if mask.sum() > 0:
                correct_rates.append(correct[mask].mean())
                counts.append(mask.sum())
            else:
                correct_rates.append(0)
                counts.append(0)
        
        # Bar plot
        bars = ax4.bar(bin_centers, correct_rates, width=0.08,
                      color='steelblue', alpha=0.7, edgecolor='black',
                      linewidth=1.5, label='Accuracy')
        
        # Overlay sample counts
        ax4_twin = ax4.twinx()
        ax4_twin.plot(bin_centers, counts, 'r-o', linewidth=2,
                     markersize=8, label='Sample Count')
        
        ax4.set_xlabel('Confidence Bin', fontsize=12)
        ax4.set_ylabel('Accuracy', fontsize=12)
        ax4_twin.set_ylabel('Sample Count', fontsize=12)
        ax4.set_title('Accuracy vs Confidence',
                     fontsize=13, fontweight='bold')
        ax4.set_ylim([0, 1])
        ax4.legend(loc='upper left', fontsize=10)
        ax4_twin.legend(loc='upper right', fontsize=10)
        ax4.grid(True, alpha=0.3, axis='y')
        
        # 5. Class balance
        ax5 = fig.add_subplot(gs[2, 0])
        
        true_counts = pd.Series(y_true).value_counts().sort_index()
        pred_counts = pd.Series(y_pred).value_counts().sort_index()
        
        x = np.arange(len(true_counts))
        width = 0.35
        
        ax5.bar(x - width/2, true_counts.values, width, 
               label='True', alpha=0.7, edgecolor='black', linewidth=1.5)
        ax5.bar(x + width/2, pred_counts.values, width,
               label='Predicted', alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax5.set_xlabel('Class', fontsize=12)
        ax5.set_ylabel('Count', fontsize=12)
        ax5.set_title('Class Distribution', fontsize=13, fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(['Fall', 'Neutral', 'Rise'])
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3, axis='y')
        
        # 6. Summary statistics
        ax6 = fig.add_subplot(gs[2, 1:])
        ax6.axis('off')
        
        # Calculate statistics
        overall_acc = accuracy_score(y_true, y_pred)
        high_conf_mask = (confidence >= 0.7)
        high_conf_acc = accuracy_score(y_true[high_conf_mask], 
                                       y_pred[high_conf_mask]) if high_conf_mask.sum() > 0 else 0
        
        summary_text = f"""
        PERFORMANCE SUMMARY
        {'='*50}
        
        Overall Accuracy:     {overall_acc:.2%}
        High Confidence Acc:  {high_conf_acc:.2%} ({high_conf_mask.sum()} samples)
        
        Weighted Precision:   {precision:.4f}
        Weighted Recall:      {recall:.4f}
        Weighted F1-Score:    {f1:.4f}
        
        Mean Confidence:      {confidence.mean():.4f}
        Median Confidence:    {np.median(confidence):.4f}
        Std Confidence:       {confidence.std():.4f}
        
        Total Samples:        {len(y_true)}
        High Confidence (>0.7): {high_conf_mask.sum()} ({high_conf_mask.mean():.1%})
        """
        
        ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes,
                fontsize=11, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
        
        plt.suptitle('Performance Metrics Dashboard', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.close()
    
    def create_complete_report(self, df, states, transition_matrix,
                              y_true, y_pred, y_proba,
                              hmm_models=None, feature_categories=None,
                              log_likelihood_history=None,
                              save_dir='./visualizations'):
        """
        Generate all visualizations at once
        
        Parameters:
        -----------
        df : pd.DataFrame
            Complete dataframe with price and features
        states : array
            HMM state sequence
        transition_matrix : array
            Transition probability matrix
        y_true : array
            True labels
        y_pred : array
            Predicted labels
        y_proba : array
            Prediction probabilities
        hmm_models : dict or None
            Dictionary of HMM models
        feature_categories : dict or None
            Dictionary of feature categories
        log_likelihood_history : list or None
            Training convergence history
        save_dir : str
            Directory to save all plots
        """
        
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        print("\n" + "="*60)
        print("Generating Complete Visualization Report")
        print("="*60)
        
        # 1. Regime Detection
        print("\n[1/9] Regime detection on price chart...")
        self.plot_regime_detection(
            df, states, 
            save_path=f"{save_dir}/01_regime_detection.png"
        )
        
        # 2. State Transitions
        print("[2/9] State transition heatmap...")
        self.plot_state_transitions(
            transition_matrix,
            save_path=f"{save_dir}/02_state_transitions.png"
        )
        
        # 3. Regime Characteristics
        print("[3/9] Regime characteristics...")
        self.plot_regime_characteristics(
            df, states,
            save_path=f"{save_dir}/03_regime_characteristics.png"
        )
        
        # 4. Predictions vs Actual
        print("[4/9] Predictions vs actual...")
        self.plot_predictions_vs_actual(
            df, y_true, y_pred, y_proba,
            save_path=f"{save_dir}/04_predictions_vs_actual.png"
        )
        
        # 5. Confusion Matrix
        print("[5/9] Confusion matrix...")
        self.plot_confusion_matrix(
            y_true, y_pred,
            save_path=f"{save_dir}/05_confusion_matrix.png"
        )
        
        # 6. Probability Evolution
        print("[6/9] Probability evolution...")
        self.plot_probability_evolution(
            df, y_proba,
            save_path=f"{save_dir}/06_probability_evolution.png"
        )
        
        # 7. Multi-model Regimes (if available)
        if hmm_models and feature_categories:
            print("[7/9] Multi-model regime comparison...")
            self.plot_multi_model_regimes(
                df, hmm_models, feature_categories,
                save_path=f"{save_dir}/07_multi_model_regimes.png"
            )
        else:
            print("[7/9] Skipping multi-model comparison (models not provided)")
        
        # 8. Training Convergence (if available)
        if log_likelihood_history:
            print("[8/9] Training convergence...")
            self.plot_training_convergence(
                log_likelihood_history,
                save_path=f"{save_dir}/08_training_convergence.png"
            )
        else:
            print("[8/9] Skipping training convergence (history not provided)")
        
        # 9. Performance Metrics
        print("[9/9] Performance metrics dashboard...")
        self.plot_performance_metrics(
            y_true, y_pred, y_proba,
            save_path=f"{save_dir}/09_performance_metrics.png"
        )
        
        print("\n" + "="*60)
        print("✓ Complete Report Generated!")
        print(f"✓ Saved to: {save_dir}")
        print("="*60)


# Example usage
if __name__ == "__main__":
    print("Visualization module for BTC HMM-LSTM")
    print("Import this module and use BTCVisualizer class")
    print("\nExample:")
    print("  from visualizations import BTCVisualizer")
    print("  viz = BTCVisualizer()")
    print("  viz.create_complete_report(...)")
