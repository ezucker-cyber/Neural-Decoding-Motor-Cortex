"""
Hyperparameter sensitivity analysis for feedforward neural networks.
Creates heatmaps showing R² performance across different hidden units and dropout rates.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from loader import data_loader, normalize_data
from sklearn.metrics import r2_score


# ============================================================
# Feedforward Neural Network
# ============================================================

class FeedforwardNN(nn.Module):
    """Feedforward neural network with 2 hidden layers and dropout."""
    
    def __init__(self, input_size, hidden_units, output_size, dropout_rate):
        super(FeedforwardNN, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_units)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_units, hidden_units)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(hidden_units, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """Forward pass through the network."""
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x


def train_feedforward_nn(X_train, y_train, X_test, y_test, 
                         hidden_units, dropout_rate, epochs=10, 
                         batch_size=64, learning_rate=0.001):
    """
    Train a feedforward neural network and evaluate on test set.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training targets
    X_test : np.ndarray
        Test features
    y_test : np.ndarray
        Test targets
    hidden_units : int
        Number of units in each hidden layer
    dropout_rate : float
        Dropout probability (0.0 to 1.0)
    epochs : int
        Number of training epochs
    batch_size : int
        Batch size for training
    learning_rate : float
        Learning rate for optimizer
        
    Returns
    -------
    r2_score : float
        Average R² score across both outputs (x_vel, y_vel)
    """
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test)
    
    # Create data loader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    input_size = X_train.shape[1]
    output_size = y_train.shape[1]
    model = FeedforwardNN(input_size, hidden_units, output_size, dropout_rate)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    
    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).numpy()
    
    # Calculate R² for each output and average
    r2_x = r2_score(y_test[:, 0], y_pred[:, 0])
    r2_y = r2_score(y_test[:, 1], y_pred[:, 1])
    avg_r2 = (r2_x + r2_y) / 2
    
    return avg_r2


def hyperparameter_grid_search(X, y, train_minutes, 
                                hidden_units_range, dropout_range,
                                test_size=0.2, epochs=10, sampling_rate=100):
    """
    Perform grid search over hidden units and dropout rates.
    
    Parameters
    ----------
    X : np.ndarray
        All features
    y : np.ndarray
        All targets
    train_minutes : float
        Number of minutes of data to use for training
    hidden_units_range : list
        List of hidden unit values to test
    dropout_range : list
        List of dropout rates to test
    test_size : float
        Proportion of data for testing
    epochs : int
        Number of training epochs
    sampling_rate : int
        Samples per second (default 100 Hz)
        
    Returns
    -------
    results : np.ndarray
        2D array of R² scores (rows=hidden_units, cols=dropout)
    """
    # Calculate number of samples for desired training duration
    samples_per_minute = sampling_rate * 60
    total_train_samples = int(train_minutes * samples_per_minute)
    
    # Limit to available data
    total_train_samples = min(total_train_samples, int(len(X) * (1 - test_size)))
    
    # Split data: use first portion for train, last portion for test
    test_samples = int(len(X) * test_size)
    train_samples = min(total_train_samples, len(X) - test_samples)
    
    X_train = X[:train_samples]
    y_train = y[:train_samples]
    X_test = X[-test_samples:]
    y_test = y[-test_samples:]
    
    print(f"  Using {train_samples} training samples ({train_samples/samples_per_minute:.1f} min)")
    print(f"  Using {test_samples} test samples ({test_samples/samples_per_minute:.1f} min)")
    
    # Initialize results matrix
    results = np.zeros((len(hidden_units_range), len(dropout_range)))
    
    # Grid search
    total_combinations = len(hidden_units_range) * len(dropout_range)
    current = 0
    
    for i, hidden_units in enumerate(hidden_units_range):
        for j, dropout in enumerate(dropout_range):
            current += 1
            print(f"  [{current}/{total_combinations}] Hidden units: {hidden_units}, Dropout: {dropout:.1f}...", 
                  end=' ')
            
            r2 = train_feedforward_nn(
                X_train, y_train, X_test, y_test,
                hidden_units=hidden_units,
                dropout_rate=dropout,
                epochs=epochs
            )
            
            results[i, j] = r2
            print(f"R² = {r2:.4f}")
    
    return results


def plot_heatmap(results_1min, results_10min, hidden_units_range, dropout_range):
    """
    Create side-by-side heatmaps for 1 min and 10 min training data.
    
    Parameters
    ----------
    results_1min : np.ndarray
        R² scores for 1 minute training data
    results_10min : np.ndarray
        R² scores for 10 minutes training data
    hidden_units_range : list
        List of hidden unit values tested
    dropout_range : list
        List of dropout rates tested
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Set color range based on maximum R² - 0.2 to maximum R²
    max_r2_1min = np.max(results_1min)
    max_r2_10min = np.max(results_10min)
    
    vmin_1min = max_r2_1min - 0.2
    vmax_1min = max_r2_1min
    
    vmin_10min = max_r2_10min - 0.2
    vmax_10min = max_r2_10min
    
    # Plot 1 minute data
    sns.heatmap(results_1min, 
                ax=axes[0],
                xticklabels=[f'{d:.1f}' for d in dropout_range],
                yticklabels=hidden_units_range,
                cmap='viridis',
                vmin=vmin_1min,
                vmax=vmax_1min,
                annot=True,
                fmt='.3f',
                cbar_kws={'label': 'R²'})
    
    axes[0].set_xlabel('Dropout Rate', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Hidden Units', fontsize=12, fontweight='bold')
    axes[0].set_title('1 Minute Training Data\nMotor Cortex', 
                      fontsize=14, fontweight='bold')
    
    # Plot 10 minute data
    sns.heatmap(results_10min,
                ax=axes[1],
                xticklabels=[f'{d:.1f}' for d in dropout_range],
                yticklabels=hidden_units_range,
                cmap='viridis',
                vmin=vmin_10min,
                vmax=vmax_10min,
                annot=True,
                fmt='.3f',
                cbar_kws={'label': 'R²'})
    
    axes[1].set_xlabel('Dropout Rate', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Hidden Units', fontsize=12, fontweight='bold')
    axes[1].set_title('10 Minutes Training Data\nMotor Cortex', 
                      fontsize=14, fontweight='bold')
    
    plt.suptitle('Sensitivity of Neural Network to Hyperparameter Selection',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


# ============================================================
# Main Execution
# ============================================================

def main():
    """
    Main function to run hyperparameter sensitivity analysis.
    """
    # Path to data
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    data_path = os.path.join(BASE_DIR, "example_data_m1.pickle")
    
    # Load and prepare data
    print("Loading and preparing data...")
    df = data_loader(data_path, history_bins=14)
    df_z, scaler = normalize_data(df)
    
    # Get all data
    X = df_z.drop(columns=['x_vel', 'y_vel']).values
    y = df_z[['x_vel', 'y_vel']].values
    
    print(f"  Total samples: {X.shape[0]}")
    print(f"  Total duration: {X.shape[0] / 6000:.1f} minutes (at 100 Hz)")
    
    # Define hyperparameter ranges
    hidden_units_range = list(range(100, 1100, 100))  # 100, 200, ..., 1000
    dropout_range = [0.1, 0.2, 0.3, 0.4, 0.5]
    
    print("\nHyperparameter ranges:")
    print(f"  Hidden units: {hidden_units_range}")
    print(f"  Dropout rates: {dropout_range}")
    
    # Run grid search for 1 minute training data
    print("\n" + "="*60)
    print("Grid Search: 1 Minute Training Data")
    print("="*60)
    results_1min = hyperparameter_grid_search(
        X, y,
        train_minutes=1.0,
        hidden_units_range=hidden_units_range,
        dropout_range=dropout_range,
        epochs=10
    )
    
    # Run grid search for 10 minutes training data
    print("\n" + "="*60)
    print("Grid Search: 10 Minutes Training Data")
    print("="*60)
    results_10min = hyperparameter_grid_search(
        X, y,
        train_minutes=10.0,
        hidden_units_range=hidden_units_range,
        dropout_range=dropout_range,
        epochs=10
    )
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\n1 Minute Training Data:")
    print(f"  Maximum R²: {np.max(results_1min):.4f}")
    best_idx = np.unravel_index(np.argmax(results_1min), results_1min.shape)
    print(f"  Best hyperparameters: {hidden_units_range[best_idx[0]]} units, {dropout_range[best_idx[1]]:.1f} dropout")
    
    print(f"\n10 Minutes Training Data:")
    print(f"  Maximum R²: {np.max(results_10min):.4f}")
    best_idx = np.unravel_index(np.argmax(results_10min), results_10min.shape)
    print(f"  Best hyperparameters: {hidden_units_range[best_idx[0]]} units, {dropout_range[best_idx[1]]:.1f} dropout")
    
    # Create heatmap visualization
    print("\nGenerating heatmap...")
    plot_heatmap(results_1min, results_10min, hidden_units_range, dropout_range)
    
    print("\nDone!")
    
    return results_1min, results_10min


if __name__ == "__main__":
    results_1min, results_10min = main()