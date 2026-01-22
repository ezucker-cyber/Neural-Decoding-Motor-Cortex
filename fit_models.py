"""
Model fitting functions for neural decoding.
All models follow sklearn-like interface with .fit() and .predict() methods.
Includes 5-fold train/test split validation (80/20 splits repeated 5 times).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import ShuffleSplit


# ============================================================
# Linear Models
# ============================================================

def fit_ridge_regression(X_train, y_train, alpha=1.0):
    """
    Fits a multi-output Ridge regression model.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training targets
    alpha : float
        Regularization strength
        
    Returns
    -------
    model : Ridge
        Fitted Ridge model
    """
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model


# ============================================================
# SVM
# ============================================================

def fit_svm(X_train, y_train, C=1.0, kernel='linear', max_iter=5000):
    """
    Fits Support Vector Regression for multi-output prediction.
    Uses linear kernel for speed on high-dimensional data.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training targets
    C : float
        Regularization parameter
    kernel : str
        Kernel type ('linear' or 'rbf')
    max_iter : int
        Maximum iterations
        
    Returns
    -------
    model : MultiOutputRegressor
        Fitted SVM model
    """
    model = MultiOutputRegressor(
        SVR(C=C, kernel=kernel, max_iter=max_iter, cache_size=500)
    )
    model.fit(X_train, y_train)
    return model


# ============================================================
# Tree-based Models
# ============================================================

def fit_random_forest(X_train, y_train, n_estimators=100, max_depth=10, n_jobs=-1):
    """
    Fits Random Forest regressor.
    Trees are trained in parallel (n_jobs=-1 uses all CPU cores).
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training targets
    n_estimators : int
        Number of trees in forest
    max_depth : int
        Maximum depth of trees
    n_jobs : int
        Number of parallel jobs (-1 = all cores)
        
    Returns
    -------
    model : RandomForestRegressor
        Fitted Random Forest model
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=n_jobs,
        verbose=0
    )
    model.fit(X_train, y_train)
    return model


# ============================================================
# Neural Networks (PyTorch)
# ============================================================

class SimpleRNN(nn.Module):
    """PyTorch RNN model for neural decoding."""
    
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        """
        Forward pass through RNN.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch, seq_len, input_size)
            
        Returns
        -------
        out : torch.Tensor
            Output predictions of shape (batch, output_size)
        """
        out, _ = self.rnn(x)
        # Take the last time step
        out = self.fc(out[:, -1, :])
        return out


class RNNWrapper:
    """Wrapper to make PyTorch RNN compatible with sklearn interface."""
    
    def __init__(self, pytorch_model, history_bins, n_features):
        self.model = pytorch_model
        self.history_bins = history_bins
        self.n_features = n_features
        self.model.eval()
    
    def predict(self, X):
        """
        Predict using the RNN model.
        
        Parameters
        ----------
        X : np.ndarray
            Input features of shape (samples, history_bins * n_features)
            
        Returns
        -------
        predictions : np.ndarray
            Predictions of shape (samples, output_dim)
        """
        X_reshaped = X.reshape(-1, self.history_bins, self.n_features)
        X_tensor = torch.FloatTensor(X_reshaped)
        with torch.no_grad():
            predictions = self.model(X_tensor)
        return predictions.numpy()


def fit_RNN(X_train, y_train, history_bins=14, 
            hidden_units=50, epochs=30, batch_size=64, learning_rate=0.001, verbose=True):
    """
    Fits a Simple RNN using PyTorch for sequence prediction.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features (flattened history)
    y_train : np.ndarray
        Training targets
    history_bins : int
        Number of time bins in history
    hidden_units : int
        Number of hidden units in RNN
    epochs : int
        Number of training epochs
    batch_size : int
        Batch size for training
    learning_rate : float
        Learning rate for Adam optimizer
    verbose : bool
        Whether to print training progress
        
    Returns
    -------
    wrapper : RNNWrapper
        Wrapped PyTorch RNN with sklearn-like interface
    """
    n_features = X_train.shape[1] // history_bins
    
    # Reshape for RNN: (samples, timesteps, features)
    X_train_rnn = X_train.reshape(-1, history_bins, n_features)
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train_rnn)
    y_train_tensor = torch.FloatTensor(y_train)
    
    # Create data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = SimpleRNN(n_features, hidden_units, y_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f'    Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss/len(train_loader):.4f}')
    
    return RNNWrapper(model, history_bins, n_features)


# ============================================================
# 5-Fold Train/Test Split Validation
# ============================================================

def evaluate_model_with_splits(X, y, model_func, model_params, n_splits=5, 
                                test_size=0.2, target_names=('x_vel', 'y_vel')):
    """
    Evaluate a model using 5 different 80/20 train/test splits.
    
    Parameters
    ----------
    X : np.ndarray
        All features
    y : np.ndarray
        All targets
    model_func : callable
        Function to fit model (e.g., fit_ridge_regression)
    model_params : dict
        Parameters to pass to model_func
    n_splits : int
        Number of train/test splits (default 5)
    test_size : float
        Proportion of data for testing (default 0.2 for 80/20)
    target_names : tuple
        Names of target variables
        
    Returns
    -------
    results : dict
        Dictionary with 'r2_scores', 'predictions', 'fold_indices'
        - r2_scores: dict of {target_name: [5 R2 scores]}
        - predictions: list of (y_true, y_pred) for each fold
        - fold_indices: list of (train_idx, test_idx) for each fold
    """
    rs = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    
    r2_scores = {target: [] for target in target_names}
    predictions = []
    fold_indices = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(rs.split(X)):
        print(f"  Fold {fold_idx + 1}/{n_splits}...", end=' ')
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Fit model
        model = model_func(X_train, y_train, **model_params)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Calculate R2 for each target
        for i, target in enumerate(target_names):
            r2 = r2_score(y_test[:, i], y_pred[:, i])
            r2_scores[target].append(r2)
        
        predictions.append((y_test, y_pred))
        fold_indices.append((train_idx, test_idx))
        
        # Print fold results
        avg_r2 = np.mean([r2_scores[t][-1] for t in target_names])
        print(f"R² = {avg_r2:.4f}")
    
    return {
        'r2_scores': r2_scores,
        'predictions': predictions,
        'fold_indices': fold_indices
    }


# ============================================================
# Model Evaluation
# ============================================================

def evaluate_model(model, X_test, y_test, target_names=('x_vel', 'y_vel')):
    """
    Computes R2, MSE, and MAE for each target.
    
    Parameters
    ----------
    model : object
        Fitted model with .predict() method
    X_test : np.ndarray
        Test features
    y_test : np.ndarray
        Test targets
    target_names : tuple
        Names of target variables
        
    Returns
    -------
    metrics_df : pd.DataFrame
        Metrics for each target
    y_pred : np.ndarray
        Model predictions
    """
    import pandas as pd
    
    y_pred = model.predict(X_test)

    metrics = {}
    for i, name in enumerate(target_names):
        metrics[name] = {
            'R2': r2_score(y_test[:, i], y_pred[:, i]),
            'MSE': mean_squared_error(y_test[:, i], y_pred[:, i]),
            'MAE': mean_absolute_error(y_test[:, i], y_pred[:, i])
        }

    return pd.DataFrame(metrics), y_pred