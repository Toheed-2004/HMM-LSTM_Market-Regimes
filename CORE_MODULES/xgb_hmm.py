"""
XGB-HMM Model for BTCUSDT
Adapted from original stock market implementation
"""

import numpy as np
import pickle
from hmmlearn import hmm
import xgboost as xgb


class GMMHMM:
    """
    Initialize HMM with Gaussian emissions
    """
    
    def __init__(self, n_states=3, n_iter=1000, random_state=42):
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        self.model = None
        
    def fit(self, X, lengths=None, verbose=False):
        """
        Fit Gaussian HMM
        
        Parameters:
        -----------
        X : array (n_samples, n_features)
            Observations
        lengths : list or None
            Lengths of sequences (for multiple sequences)
        verbose : bool
            Print fitting progress
            
        Returns:
        --------
        self
        """
        
        self.model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type='diag',  # Diagonal covariance (faster)
            n_iter=self.n_iter,
            random_state=self.random_state,
            verbose=verbose
        )
        
        if lengths is None:
            lengths = [len(X)]
        
        self.model.fit(X, lengths)
        
        return self
    
    def predict_states(self, X):
        """Predict most likely states (Viterbi)"""
        _, states = self.model.decode(X, algorithm='viterbi')
        return states
    
    def predict_proba(self, X):
        """Predict state probabilities (Forward-Backward)"""
        return self.model.predict_proba(X)
    
    def get_params(self):
        """Get model parameters"""
        return {
            'startprob': self.model.startprob_,
            'transmat': self.model.transmat_,
            'means': self.model.means_,
            'covars': self.model.covars_
        }


def forward_backward_reestimate(A, B, pi, lengths):
    """
    Re-estimate transition matrix A using Forward-Backward algorithm
    
    Parameters:
    -----------
    A : array (n_states, n_states)
        Transition probability matrix
    B : array (n_samples, n_states)
        Emission probabilities P(observation | state)
    pi : array (n_states,)
        Initial state probabilities
    lengths : list
        Sequence lengths
        
    Returns:
    --------
    A_new : array (n_states, n_states)
        Re-estimated transition matrix
    gamma : array (n_samples, n_states)
        State probabilities
    """
    
    n_states = B.shape[1]
    T_all = B.shape[0]
    
    # Initialize
    alpha_all = np.zeros((T_all, n_states))
    beta_all = np.zeros((T_all, n_states))
    di_gamma_all = np.zeros((T_all, n_states, n_states))
    gamma_all = np.zeros((T_all, n_states))
    scale_all = np.zeros(T_all)
    
    # Process each sequence
    start_idx = 0
    for length in lengths:
        end_idx = start_idx + length
        B_seq = B[start_idx:end_idx].copy()
        T = length
        
        alpha = np.zeros((T, n_states))
        beta = np.zeros((T, n_states))
        di_gamma = np.zeros((T, n_states, n_states))
        gamma = np.zeros((T, n_states))
        scale = np.zeros(T)
        
        # === FORWARD PASS ===
        # t=0
        for i in range(n_states):
            alpha[0, i] = pi[i] * B_seq[0, i]
        scale[0] = np.sum(alpha[0])
        alpha[0] = alpha[0] / scale[0] if scale[0] > 0 else alpha[0]
        
        # t=1,2,...,T-1
        for t in range(1, T):
            for i in range(n_states):
                alpha[t, i] = 0
                for j in range(n_states):
                    alpha[t, i] += alpha[t-1, j] * A[j, i]
                alpha[t, i] = alpha[t, i] * B_seq[t, i]
            
            scale[t] = np.sum(alpha[t])
            if scale[t] > 0:
                alpha[t] = alpha[t] / scale[t]
        
        # === BACKWARD PASS ===
        # t=T-1
        beta[T-1] = 1.0 / scale[T-1] if scale[T-1] > 0 else 1.0
        
        # t=T-2, T-3, ..., 0
        for t in range(T-2, -1, -1):
            for i in range(n_states):
                beta[t, i] = 0
                for j in range(n_states):
                    beta[t, i] += A[i, j] * B_seq[t+1, j] * beta[t+1, j]
                if scale[t] > 0:
                    beta[t, i] = beta[t, i] / scale[t]
        
        # === COMPUTE GAMMA AND XI ===
        # t=0,1,...,T-2
        for t in range(T-1):
            for i in range(n_states):
                gamma[t, i] = 0
                for j in range(n_states):
                    di_gamma[t, i, j] = (alpha[t, i] * A[i, j] * 
                                         B_seq[t+1, j] * beta[t+1, j])
                    gamma[t, i] += di_gamma[t, i, j]
            
            # Normalize
            gamma_sum = np.sum(gamma[t])
            if gamma_sum > 0:
                gamma[t] = gamma[t] / gamma_sum
                di_gamma[t] = di_gamma[t] / gamma_sum
        
        # t=T-1
        gamma[T-1] = alpha[T-1]
        
        # Store results
        alpha_all[start_idx:end_idx] = alpha
        beta_all[start_idx:end_idx] = beta
        di_gamma_all[start_idx:end_idx] = di_gamma
        gamma_all[start_idx:end_idx] = gamma
        scale_all[start_idx:end_idx] = scale
        
        start_idx = end_idx
    
    # === RE-ESTIMATE TRANSITION MATRIX ===
    A_new = np.zeros_like(A)
    for i in range(n_states):
        for j in range(n_states):
            numerator = np.sum(di_gamma_all[:, i, j])
            denominator = np.sum(gamma_all[:, i])
            if denominator > 0:
                A_new[i, j] = numerator / denominator
            else:
                A_new[i, j] = 1.0 / n_states
    
    # Normalize rows
    row_sums = A_new.sum(axis=1, keepdims=True)
    A_new = A_new / row_sums
    
    return A_new, gamma_all


def train_xgboost_emission(X, gamma, n_states, confidence_threshold=0.9):
    """
    Train XGBoost to model emission probabilities
    
    Parameters:
    -----------
    X : array (n_samples, n_features)
        Observations
    gamma : array (n_samples, n_states)
        State probabilities from HMM
    n_states : int
        Number of hidden states
    confidence_threshold : float
        Only train on samples where max(gamma) >= threshold
        
    Returns:
    --------
    model : xgboost.Booster
        Trained XGBoost model
    """
    
    # Convert gamma to hard labels
    y = np.argmax(gamma, axis=1)
    confidence = np.max(gamma, axis=1)
    
    # Filter to high-confidence samples
    mask = (confidence >= confidence_threshold)
    X_filtered = X[mask]
    y_filtered = y[mask]
    sample_weights = confidence[mask]
    
    print(f"[XGB] Training on {len(X_filtered)}/{len(X)} samples "
          f"(confidence >= {confidence_threshold})")
    
    # XGBoost parameters (optimized for crypto)
    params = {
        'objective': 'multi:softprob',
        'num_class': n_states,
        'learning_rate': 0.01,
        'max_depth': 10,
        'subsample': 0.886,
        'colsample_bytree': 0.886,
        'reg_alpha': 1.5,      # L1 regularization
        'reg_lambda': 0.5,     # L2 regularization
        'gamma': 0.5,          # Min loss reduction for split
        'min_child_weight': 3,
        'eval_metric': 'mlogloss',
        'tree_method': 'hist', # Faster for large datasets
        'random_state': 42,
        'n_jobs': -1
    }
    
    # Create DMatrix
    dtrain = xgb.DMatrix(X_filtered, label=y_filtered, weight=sample_weights)
    
    # Train
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        verbose_eval=False
    )
    
    # Evaluate on training data
    pred_proba = model.predict(dtrain)
    pred_labels = np.argmax(pred_proba, axis=1)
    accuracy = np.mean(pred_labels == y_filtered)
    print(f"[XGB] Training accuracy: {accuracy:.4f}")
    
    return model


def viterbi_predict(B, A, pi, lengths):
    """
    Viterbi algorithm to find most likely state sequence
    
    Parameters:
    -----------
    B : array (n_samples, n_states)
        Emission probabilities
    A : array (n_states, n_states)
        Transition probabilities
    pi : array (n_states,)
        Initial probabilities
    lengths : list
        Sequence lengths
        
    Returns:
    --------
    states : array (n_samples,)
        Most likely state sequence
    state_proba : array (n_samples, n_states)
        State probabilities
    log_likelihood : float
        Log probability of observations
    """
    
    n_states = len(pi)
    T_all = B.shape[0]
    
    states = np.zeros(T_all, dtype=int)
    state_proba = np.zeros((T_all, n_states))
    log_likelihood_total = 0
    
    start_idx = 0
    for length in lengths:
        end_idx = start_idx + length
        B_seq = B[start_idx:end_idx].copy()
        T = length
        
        # Viterbi variables
        delta = np.zeros((T, n_states))
        psi = np.zeros((T, n_states), dtype=int)
        
        # t=0
        delta[0] = np.log(pi + 1e-10) + np.log(B_seq[0] + 1e-10)
        
        # t=1,2,...,T-1
        for t in range(1, T):
            for j in range(n_states):
                temp = delta[t-1] + np.log(A[:, j] + 1e-10)
                psi[t, j] = np.argmax(temp)
                delta[t, j] = temp[psi[t, j]] + np.log(B_seq[t, j] + 1e-10)
        
        # Backtrack
        seq_states = np.zeros(T, dtype=int)
        seq_states[T-1] = np.argmax(delta[T-1])
        
        for t in range(T-2, -1, -1):
            seq_states[t] = psi[t+1, seq_states[t+1]]
        
        # Compute state probabilities (normalized emissions)
        for t in range(T):
            if t == 0:
                state_proba_t = B_seq[t] * pi
            else:
                state_proba_t = B_seq[t] * A[seq_states[t-1], :]
            
            state_proba_t = state_proba_t / (np.sum(state_proba_t) + 1e-10)
            state_proba[start_idx + t] = state_proba_t
        
        states[start_idx:end_idx] = seq_states
        
        # Compute log-likelihood
        log_likelihood = np.max(delta[T-1])
        log_likelihood_total += log_likelihood
        
        start_idx = end_idx
    
    return states, state_proba, log_likelihood_total


class XGBHMM:
    """
    XGB-HMM Model for BTCUSDT
    """
    
    def __init__(self, n_states=3, max_iter=100, min_delta=1e-4, 
                 confidence_threshold=0.9, verbose=True):
        """
        Parameters:
        -----------
        n_states : int
            Number of hidden states (default 3: bullish, bearish, neutral)
        max_iter : int
            Maximum iterations for EM algorithm
        min_delta : float
            Convergence threshold for log-likelihood
        confidence_threshold : float
            Minimum confidence for XGB training samples
        verbose : bool
            Print training progress
        """
        self.n_states = n_states
        self.max_iter = max_iter
        self.min_delta = min_delta
        self.confidence_threshold = confidence_threshold
        self.verbose = verbose
        
        # Model parameters
        self.A = None  # Transition matrix
        self.pi = None  # Initial probabilities
        self.xgb_model = None  # XGBoost emission model
        self.log_likelihood_history = []
        
    def fit(self, X, lengths=None):
        """
        Fit XGB-HMM model
        
        Parameters:
        -----------
        X : array (n_samples, n_features)
            Feature matrix
        lengths : list or None
            Sequence lengths (None = single sequence)
            
        Returns:
        --------
        self
        """
        
        if lengths is None:
            lengths = [len(X)]
        
        if self.verbose:
            print("="*60)
            print("Training XGB-HMM Model")
            print("="*60)
            print(f"Samples: {len(X)}")
            print(f"Features: {X.shape[1]}")
            print(f"Sequences: {len(lengths)}")
            print(f"States: {self.n_states}")
        
        # Step 1: Initialize with Gaussian HMM
        if self.verbose:
            print("\n[Step 1] Initializing with Gaussian HMM...")
        
        gmm_hmm = GMMHMM(n_states=self.n_states, random_state=42)
        gmm_hmm.fit(X, lengths, verbose=False)
        
        states = gmm_hmm.predict_states(X)
        gamma = gmm_hmm.predict_proba(X)
        params = gmm_hmm.get_params()
        
        self.A = params['transmat'].copy()
        self.pi = params['startprob'].copy()
        
        # Initial emission probabilities from gamma
        B = gamma / (self.pi + 1e-10)
        
        if self.verbose:
            print(f"Initial transition matrix:\n{self.A}")
            print(f"Initial state distribution: {self.pi}")
        
        # Step 2: Iterative refinement
        if self.verbose:
            print(f"\n[Step 2] Iterative refinement (max {self.max_iter} iterations)...")
        
        log_likelihood = -np.inf
        stop_counter = 0
        best_result = None
        
        for iteration in range(self.max_iter):
            # Re-estimate A and gamma
            self.A, gamma = forward_backward_reestimate(self.A, B, self.pi, lengths)
            
            # Update B from gamma
            B = gamma / (self.pi + 1e-10)
            
            # Compute log-likelihood
            _, _, new_log_likelihood = viterbi_predict(B, self.A, self.pi, lengths)
            
            self.log_likelihood_history.append(new_log_likelihood)
            
            # Check convergence
            improvement = new_log_likelihood - log_likelihood
            
            if self.verbose and (iteration % 10 == 0 or iteration < 5):
                print(f"Iter {iteration:3d}: log_likelihood = {new_log_likelihood:.2f}, "
                      f"improvement = {improvement:.4f}")
            
            # Store best result
            if best_result is None or new_log_likelihood > best_result['log_likelihood']:
                best_result = {
                    'A': self.A.copy(),
                    'pi': self.pi.copy(),
                    'gamma': gamma.copy(),
                    'log_likelihood': new_log_likelihood
                }
            
            # Check convergence
            if improvement <= self.min_delta:
                stop_counter += 1
                if stop_counter >= 3:
                    if self.verbose:
                        print(f"\nConverged at iteration {iteration}")
                    break
            else:
                stop_counter = 0
            
            log_likelihood = new_log_likelihood
        
        # Restore best parameters
        self.A = best_result['A']
        self.pi = best_result['pi']
        gamma_best = best_result['gamma']
        
        # Step 3: Train XGBoost on converged gamma
        if self.verbose:
            print(f"\n[Step 3] Training XGBoost emission model...")
        
        self.xgb_model = train_xgboost_emission(
            X, gamma_best, self.n_states, self.confidence_threshold
        )
        
        if self.verbose:
            print("\n" + "="*60)
            print("Training Complete!")
            print("="*60)
        
        return self
    
    def predict_proba(self, X, lengths=None):
        """
        Predict state probabilities
        
        Parameters:
        -----------
        X : array (n_samples, n_features)
            Feature matrix
        lengths : list or None
            Sequence lengths
            
        Returns:
        --------
        state_proba : array (n_samples, n_states)
            State probabilities for each time step
        """
        
        if self.xgb_model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        if lengths is None:
            lengths = [len(X)]
        
        # Get emission probabilities from XGBoost
        dtest = xgb.DMatrix(X)
        B = self.xgb_model.predict(dtest)
        
        # Run Viterbi to get state probabilities
        _, state_proba, _ = viterbi_predict(B, self.A, self.pi, lengths)
        
        return state_proba
    
    def predict_states(self, X, lengths=None):
        """
        Predict most likely states
        
        Parameters:
        -----------
        X : array (n_samples, n_features)
            Feature matrix
        lengths : list or None
            Sequence lengths
            
        Returns:
        --------
        states : array (n_samples,)
            Most likely state sequence
        """
        
        if self.xgb_model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        if lengths is None:
            lengths = [len(X)]
        
        # Get emission probabilities from XGBoost
        dtest = xgb.DMatrix(X)
        B = self.xgb_model.predict(dtest)
        
        # Run Viterbi
        states, _, _ = viterbi_predict(B, self.A, self.pi, lengths)
        
        return states
    
    def save(self, filepath):
        """Save model to file"""
        model_dict = {
            'A': self.A,
            'pi': self.pi,
            'n_states': self.n_states,
            'xgb_model': self.xgb_model,
            'log_likelihood_history': self.log_likelihood_history
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_dict, f)
        print(f"[INFO] Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from file"""
        with open(filepath, 'rb') as f:
            model_dict = pickle.load(f)
        
        self.A = model_dict['A']
        self.pi = model_dict['pi']
        self.n_states = model_dict['n_states']
        self.xgb_model = model_dict['xgb_model']
        self.log_likelihood_history = model_dict.get('log_likelihood_history', [])
        
        print(f"[INFO] Model loaded from {filepath}")
        return self


if __name__ == "__main__":
    # Test with synthetic data
    print("Testing XGB-HMM implementation...")
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 1000
    n_features = 50
    
    X = np.random.randn(n_samples, n_features)
    lengths = [250, 250, 250, 250]  # 4 sequences
    
    # Train model
    model = XGBHMM(n_states=3, max_iter=20, verbose=True)
    model.fit(X, lengths)
    
    # Predict
    state_proba = model.predict_proba(X, lengths)
    states = model.predict_states(X, lengths)
    
    print(f"\nPredicted states: {states[:20]}")
    print(f"State probabilities shape: {state_proba.shape}")
    
    # Save model
    model.save('/home/claude/btc_hmm_lstm/test_xgb_hmm_model.pkl')
