"""
Configuration file for neural decoding project.
Stores all parameters, paths, and settings in one central location.
"""

import os

# ============================================================
# Data Paths
# ============================================================

# Base directory for project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directory
DATA_DIR = os.path.join(BASE_DIR, "data")

# Path to motor cortex data
DATA_PATH = os.path.join(BASE_DIR, "example_data_m1.pickle")

# Output directory for results
OUTPUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Logs directory
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)


# ============================================================
# Data Processing Parameters
# ============================================================

# Number of time bins in history for neural activity
HISTORY_BINS = 14

# Test set size (proportion)
TEST_SIZE = 0.2

# Number of folds for cross-validation
N_SPLITS = 5

# Random seed for reproducibility
RANDOM_STATE = 42

# Sampling rate (Hz)
SAMPLING_RATE = 100


# ============================================================
# Model Hyperparameters
# ============================================================

# Ridge Regression
RIDGE_PARAMS = {
    'alpha': 100.0
}

# Support Vector Machine
SVM_PARAMS = {
    'C': 1.0,
    'kernel': 'linear',
    'max_iter': 5000
}

# Random Forest
RF_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'n_jobs': -1
}

# Recurrent Neural Network
RNN_PARAMS = {
    'hidden_units': 50,
    'epochs': 30,
    'batch_size': 64,
    'learning_rate': 0.001
}

# Feedforward Neural Network (for hyperparameter search)
FFNN_PARAMS = {
    'epochs': 10,
    'batch_size': 64,
    'learning_rate': 0.001
}


# ============================================================
# Hyperparameter Search Ranges
# ============================================================

# Hidden units to test (100, 200, ..., 1000)
HIDDEN_UNITS_RANGE = list(range(100, 1100, 100))

# Dropout rates to test
DROPOUT_RANGE = [0.1, 0.2, 0.3, 0.4, 0.5]

# Training data amounts (in minutes)
TRAIN_MINUTES_SHORT = 1.0   # Limited data
TRAIN_MINUTES_LONG = 10.0   # Abundant data


# ============================================================
# Analysis Parameters
# ============================================================

# Number of top features to analyze
TOP_N_FEATURES = 20

# Target variable names
TARGET_NAMES = ('x_vel', 'y_vel')

# Model names for analysis
MODEL_NAMES = ['Ridge', 'SVM', 'Random Forest', 'RNN']


# ============================================================
# Visualization Settings
# ============================================================

# Figure DPI for saved plots
FIG_DPI = 300

# Default figure size
FIG_SIZE = (10, 6)

# Color palette
COLOR_PALETTE = 'Set2'

# Save figures (True/False)
SAVE_FIGURES = True

# Figure format (png, pdf, svg)
FIG_FORMAT = 'png'


# ============================================================
# Execution Flags
# ============================================================

# Skip SVM training (can be slow)
SKIP_SVM = False

# Run feature importance analysis
RUN_FEATURE_ANALYSIS = True

# Run hyperparameter sensitivity analysis
RUN_HYPERPARAMETER_ANALYSIS = False

# Verbose output
VERBOSE = True