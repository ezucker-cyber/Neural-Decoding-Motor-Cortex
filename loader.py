"""
Data loading and preprocessing utilities for neural decoding.
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def data_loader(data_path, history_bins=14):
    """
    Loads pickle data, builds spike history features,
    and returns a DataFrame with neural history + targets.
    
    Parameters
    ----------
    data_path : str
        Path to pickle file containing neural data
    history_bins : int
        Number of time bins to include in history
        
    Returns
    -------
    df : pd.DataFrame
        DataFrame with spike history features and velocity targets
    """
    with open(data_path, "rb") as f:
        data = pickle.load(f)

    X_raw, y_raw = data[0], data[1]

    X_hist = build_history_numpy(X_raw, history_bins)
    y_hist = y_raw[history_bins - 1:]

    neuron_cols = [f'N{i}' for i in range(X_raw.shape[1])]
    hist_cols = []
    for t in range(history_bins):
        hist_cols.extend([f'{n}_t-{t}' for n in neuron_cols])

    target_cols = ['x_vel', 'y_vel']

    df = pd.DataFrame(
        np.hstack([X_hist, y_hist]),
        columns=hist_cols + target_cols
    )

    return df


def build_history_numpy(X, history_bins=14):
    """
    Builds spike history matrix from raw spike counts.
    
    Parameters
    ----------
    X : np.ndarray
        (T, N) array of spike counts
    history_bins : int
        Number of time bins in history
        
    Returns
    -------
    X_hist : np.ndarray
        (T - history_bins + 1, N * history_bins) history matrix
    """
    T, N = X.shape
    X_hist = np.zeros((T - history_bins + 1, N * history_bins))

    for i in range(history_bins):
        X_hist[:, i * N:(i + 1) * N] = X[history_bins - 1 - i:T - i]

    return X_hist


def normalize_data(df, target_cols=('x_vel', 'y_vel')):
    """
    Z-scores neural features only (not targets).
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with features and targets
    target_cols : tuple
        Names of target columns
        
    Returns
    -------
    df_z : pd.DataFrame
        Normalized DataFrame
    scaler : StandardScaler
        Fitted scaler for features
    """
    X = df.drop(columns=list(target_cols)).values
    y = df[list(target_cols)].values

    scaler = StandardScaler()
    X_z = scaler.fit_transform(X)

    df_z = pd.DataFrame(X_z, columns=df.columns[:-len(target_cols)])
    for i, col in enumerate(target_cols):
        df_z[col] = y[:, i]

    return df_z, scaler


def split_data(df, target_cols=('x_vel', 'y_vel'), test_size=0.2, random_state=42):
    """
    Splits features and targets into train/test sets.
    
    Parameters
    ----------
    df : pd.DataFrame
        Normalized DataFrame
    target_cols : tuple
        Names of target columns
    test_size : float
        Fraction of data for testing
    random_state : int
        Random seed
        
    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        Train/test splits
    """
    X = df.drop(columns=list(target_cols)).values
    y = df[list(target_cols)].values

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )