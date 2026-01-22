# Neural Decoding from Motor Cortex Activity

A comprehensive machine learning pipeline for decoding hand velocity from motor cortex neural recordings using multiple regression models.

## Table of Contents

- [Project Description](#project-description)
- [Folder Structure](#folder-structure)
- [Key Stages](#key-stages)
- [Data Description](#data-description)
- [Important Definitions](#important-definitions)
- [Installation](#installation)
- [Usage Instructions](#usage-instructions)
- [Models](#models)
- [References](#references)
- [License](#license)

---

## Project Description

### Main Objectives

This project aims to decode continuous hand movement kinematics (velocity in x and y directions) from neural spike activity recorded in the primary motor cortex (M1) of a non-human primate. The main objectives are:

1. **Compare Multiple Decoding Algorithms**: Evaluate linear (Ridge Regression, SVM), non-linear (Random Forest), and deep learning (RNN) approaches for neural decoding
2. **Assess Model Robustness**: Use 5-fold cross-validation to ensure reliable performance estimates
3. **Identify Important Features**: Determine which neurons and temporal windows contribute most to accurate predictions
4. **Analyze Hyperparameter Sensitivity**: Understand how neural network architecture affects decoding performance with varying amounts of training data

### Hypothesis

We hypothesize that:
- Modern machine learning models (Random Forest, RNN) will outperform traditional linear models (Ridge, SVM) due to their ability to capture non-linear relationships in neural data
- Recent neural activity (closer to current time) will be more predictive than distant past activity
- Different models may utilize different subsets of neurons, revealing complementary decoding strategies
- Limited training data (1 minute) will benefit from simpler models with less capacity, while abundant data (10 minutes) will allow complex models to excel

### Assumptions

1. **Stationarity**: Neural tuning properties remain relatively stable throughout the recording session
2. **Temporal Dependencies**: Neural activity history (past 140ms) contains relevant information for current movement
3. **Linear Velocity Relationship**: Hand velocity can be predicted as a continuous function of neural firing rates
4. **Sampling Rate**: Neural data is recorded at 100 Hz with consistent temporal binning

---

## Folder Structure

```
neural-decoding/
│
├── README.md                            # Project documentation (this file)
├── config.py                            # Configuration parameters and settings
├── logger.py                            # Logging setup for experiment tracking
├── fetch_data.py                        # Data validation and loading utilities
│
├── loader.py                            # Data preprocessing and feature engineering
├── fit_models.py                        # Model training and cross-validation
├── feature_importance.py                # Feature importance analysis
├── main.py                              # Main analysis pipeline
├── nn_hyperparameter_sensitivity.py    # Neural network hyperparameter search
│
├── data/                                # Data directory
│   └── example_data_m1.pickle          # Motor cortex neural recordings
│
├── results/                             # Output directory (auto-created)
│   ├── figures/                         # Saved visualizations
│   └── model_results/                   # Performance metrics
│
└── logs/                                # Experiment logs (auto-created)
    └── neural_decoding_YYYYMMDD_HHMMSS.log
```

### Module Descriptions

#### Core Modules

- **`config.py`**: Centralized configuration file containing all hyperparameters, file paths, and execution flags
- **`logger.py`**: Sets up logging infrastructure to track experiments, errors, and results
- **`fetch_data.py`**: Validates data integrity and provides dataset information

#### Data Processing

- **`loader.py`**: 
  - Loads pickle files containing neural recordings
  - Creates temporal features (history bins)
  - Normalizes data using z-score transformation
  - Splits data into train/test sets

#### Modeling

- **`fit_models.py`**:
  - Implements Ridge Regression, SVM, Random Forest, and RNN models
  - Provides `evaluate_model_with_splits()` for 5-fold cross-validation
  - Returns R² scores for each fold

- **`feature_importance.py`**:
  - Extracts feature importance from Ridge (coefficients), SVM (coefficients), and Random Forest (Gini importance)
  - Visualizes top 20 most important features per model
  - Identifies which neurons and time bins drive predictions

- **`nn_hyperparameter_sensitivity.py`**:
  - Trains feedforward neural networks with varying architectures
  - Tests hidden units (100-1000) and dropout rates (0.1-0.5)
  - Compares performance with limited (1 min) vs. abundant (10 min) training data

#### Main Pipeline

- **`main.py`**:
  - Orchestrates complete analysis workflow
  - Runs 5-fold cross-validation for all models
  - Generates comparative visualizations
  - Optionally performs feature importance analysis

---

## Key Stages

### Stage 1: Data Import
**Module**: `fetch_data.py`, `loader.py`

**Actions**:
- Load neural spike data and hand kinematics from pickle file
- Validate data structure and check for missing/invalid values
- Display dataset statistics (number of neurons, recording duration, etc.)

**Output**: Raw neural data and velocity data loaded into memory

---

### Stage 2: Data Processing
**Module**: `loader.py` → `data_loader()`, `normalize_data()`

**Actions**:
1. **Feature Engineering**:
   - Create temporal history features: for each time point, include current firing rates plus 13 previous time bins (140ms history at 100 Hz)
   - Flatten into feature vector: `[neuron_1_bin_-13, neuron_1_bin_-12, ..., neuron_1_bin_0, neuron_2_bin_-13, ...]`
   
2. **Normalization**:
   - Apply z-score normalization to all features: `(x - mean) / std`
   - Ensures features have zero mean and unit variance
   
3. **Target Variables**:
   - Extract x and y velocity as prediction targets

**Output**: Normalized DataFrame with features (neural activity) and targets (velocities)

---

### Stage 3: Model Training
**Module**: `fit_models.py` → `evaluate_model_with_splits()`

**Actions**:
1. **5-Fold Cross-Validation**:
   - Randomly split data into 80% train / 20% test (5 different splits)
   - Train each model on each training fold
   - Evaluate on corresponding test fold
   
2. **Model Fitting**:
   - **Ridge Regression**: Linear model with L2 regularization (alpha=100)
   - **SVM**: Linear kernel support vector regression (C=1.0)
   - **Random Forest**: 100 trees with max depth 10
   - **RNN**: Simple recurrent network with 50 hidden units, 30 epochs

3. **Performance Metrics**:
   - Calculate R² score for each output (x_vel, y_vel)
   - Store predictions and fold indices

**Output**: Dictionary with 5 R² scores per model per target variable

---

### Stage 4: Analysis
**Module**: `feature_importance.py`

**Actions**:
1. **Extract Importance Metrics**:
   - Ridge/SVM: Absolute coefficient values (larger = more influential)
   - Random Forest: Gini importance (higher = more useful for splitting)

2. **Rank Features**:
   - Sort all features by importance
   - Identify top 20 most predictive features

3. **Interpret Results**:
   - Parse feature names to identify neuron IDs and time bins
   - Determine which neurons are most informative
   - Assess temporal dependencies (recent vs. distant past)

**Output**: Feature importance rankings and interpretations

---

### Stage 5: Visualization
**Modules**: `main.py`, `feature_importance.py`, `nn_hyperparameter_sensitivity.py`

**Actions**:
1. **Cross-Validation Performance**:
   - Bar chart comparing mean R² across models with error bars
   - Scatter plots showing individual fold scores for each model
   - Combined plot with averaged R² across both targets

2. **Feature Importance**:
   - Horizontal bar charts showing top 20 features per model
   - Labeled with metric type (coefficient vs. Gini importance)

3. **Hyperparameter Sensitivity** (optional):
   - Heatmaps showing R² across different neural network architectures
   - Side-by-side comparison: 1 minute vs. 10 minutes training data

**Output**: Publication-quality figures saved to `results/figures/`

---

## Data Description

### Dataset

**Source**: Motor cortex (M1) recordings from a non-human primate performing a center-out reaching task

**Format**: Python pickle file (`example_data_m1.pickle`)

**Contents**:
- **Neural Data**: Spike counts from 164 neurons recorded at 100 Hz
- **Kinematic Data**: Hand velocity in x and y directions (cm/s)
- **Duration**: Approximately 4.2 minutes (25,286 time bins)

### Data Structure

The pickle file contains a dictionary with keys:
- `'neural'`: NumPy array of shape `(n_samples, n_neurons)` - firing rates per time bin
- `'vels'`: NumPy array of shape `(n_samples, 2)` - x and y velocity

### Accessing the Dataset

The dataset is included in this repository at `data/example_data_m1.pickle`. To use your own data, update the `DATA_PATH` variable in `config.py`.

### Data Preprocessing Details

1. **Binning**: Neural spikes are binned into 10ms windows (100 Hz sampling)
2. **History Window**: Each sample includes current bin plus 13 previous bins (140ms total)
3. **Feature Count**: 164 neurons × 14 time bins = 2,296 features per sample
4. **Normalization**: Z-score normalization applied to ensure stable training

---

## Important Definitions

### Key Parameters

#### Data Processing Parameters (config.py)

- **`HISTORY_BINS = 14`**: Number of temporal bins to include in history (140ms at 100 Hz)
- **`TEST_SIZE = 0.2`**: Proportion of data reserved for testing in each fold (80/20 split)
- **`N_SPLITS = 5`**: Number of cross-validation folds
- **`RANDOM_STATE = 42`**: Random seed for reproducibility

#### Model Hyperparameters (config.py)

**Ridge Regression**:
- `alpha = 100.0`: L2 regularization strength (higher = more regularization)

**Support Vector Machine**:
- `C = 1.0`: Regularization parameter (lower = more regularization)
- `kernel = 'linear'`: Linear decision boundary
- `max_iter = 5000`: Maximum optimization iterations

**Random Forest**:
- `n_estimators = 100`: Number of decision trees in ensemble
- `max_depth = 10`: Maximum tree depth (prevents overfitting)

**Recurrent Neural Network**:
- `hidden_units = 50`: Number of recurrent units
- `epochs = 30`: Training iterations over full dataset
- `batch_size = 64`: Samples per gradient update
- `learning_rate = 0.001`: Step size for optimization

### Performance Metrics

- **R² (R-squared)**: Coefficient of determination; proportion of variance explained (1.0 = perfect, 0.0 = no better than mean)
- **MSE (Mean Squared Error)**: Average squared difference between predictions and actual values
- **MAE (Mean Absolute Error)**: Average absolute difference between predictions and actual values

### Feature Importance Metrics

- **Coefficient Magnitude** (Ridge/SVM): Absolute value of linear weight; larger magnitude = stronger influence on prediction
- **Gini Importance** (Random Forest): Reduction in impurity (variance) when splitting on a feature; higher = more useful for partitioning data

---

## Installation

### Requirements

- Python 3.8 or higher
- Required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch
```

### Setup Steps

1. Clone this repository:
```bash
git clone https://github.com/yourusername/neural-decoding.git
cd neural-decoding
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify data is present:
```bash
python fetch_data.py
```

Expected output:
```
✓ Data file found
✓ Data validation passed
```

---

## Usage Instructions

### Quick Start

Run the complete analysis pipeline:

```bash
python main.py
```

This will:
1. Load and preprocess data
2. Run 5-fold cross-validation for all models
3. Generate performance comparison plots
4. Perform feature importance analysis

**Estimated time**: 15-20 minutes

---

### Detailed Commands

#### 1. Validate Data

Check that data file exists and is properly formatted:

```bash
python fetch_data.py
```

---

#### 2. Run Full Analysis (Recommended)

Execute complete pipeline with all models:

```python
from main import main

# Run everything
main()
```

**Options**:

```python
# Skip SVM (faster - SVM is slow on high-dimensional data)
main(skip_svm=True)

# Skip feature importance analysis
main(run_feature_analysis=False)

# Both
main(skip_svm=True, run_feature_analysis=False)
```

**Outputs**:
- 3 cross-validation performance plots
- 1 feature importance plot (if enabled)
- Console output with summary statistics
- Log file in `logs/`

---

#### 3. Hyperparameter Sensitivity Analysis

Analyze how neural network architecture affects performance:

```bash
python nn_hyperparameter_sensitivity.py
```

Or in Python:

```python
from nn_hyperparameter_sensitivity import main as hyperparam_analysis
results_1min, results_10min = hyperparam_analysis()
```

**Outputs**:
- 2 heatmaps (1 minute vs. 10 minutes training data)
- Best hyperparameters for each training regime

**Estimated time**: 30-60 minutes (trains 100 neural networks)

---

#### 4. Custom Analysis

Import modules for custom analysis:

```python
from loader import data_loader, normalize_data
from fit_models import fit_ridge_regression, evaluate_model_with_splits
from feature_importance import run_feature_importance_analysis

# Load data
df = data_loader('data/example_data_m1.pickle', history_bins=14)
df_z, scaler = normalize_data(df)

# Extract features and targets
X = df_z.drop(columns=['x_vel', 'y_vel']).values
y = df_z[['x_vel', 'y_vel']].values

# Train single model
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = fit_ridge_regression(X_train, y_train, alpha=100.0)

# Evaluate
from sklearn.metrics import r2_score
y_pred = model.predict(X_test)
r2_x = r2_score(y_test[:, 0], y_pred[:, 0])
r2_y = r2_score(y_test[:, 1], y_pred[:, 1])
print(f"R² scores - X: {r2_x:.4f}, Y: {r2_y:.4f}")
```

---

### Configuration

Edit `config.py` to customize:

- **Data paths**: `DATA_PATH`
- **Model hyperparameters**: `RIDGE_PARAMS`, `SVM_PARAMS`, `RF_PARAMS`, `RNN_PARAMS`
- **Cross-validation settings**: `N_SPLITS`, `TEST_SIZE`
- **Feature analysis**: `TOP_N_FEATURES`
- **Execution flags**: `SKIP_SVM`, `RUN_FEATURE_ANALYSIS`

---

## Models

### 1. Ridge Regression
- **Type**: Linear regression with L2 regularization
- **Advantages**: Fast, interpretable, good baseline performance
- **Use case**: When linear relationships dominate and interpretability is important

### 2. Support Vector Machine (SVM)
- **Type**: Linear kernel support vector regression
- **Advantages**: Robust to outliers, good generalization
- **Use case**: When you need robust predictions with linear decision boundaries

### 3. Random Forest
- **Type**: Ensemble of decision trees
- **Advantages**: Handles non-linearities, provides feature importance, resistant to overfitting
- **Use case**: When relationships may be non-linear or interactions between features matter

### 4. Recurrent Neural Network (RNN)
- **Type**: Simple RNN with temporal processing
- **Advantages**: Explicitly models temporal dependencies
- **Use case**: When temporal structure in neural sequences is critical

---

## References

### Primary Reference

Glaser, J. I., Benjamin, A. S., Farhoodi, R., & Kording, K. P. (2019). **The roles of supervised machine learning in systems neuroscience**. *Progress in Neurobiology*, 175, 126-137.

**Link**: https://pmc.ncbi.nlm.nih.gov/articles/PMC7470933

**DOI**: 10.1016/j.pneurobio.2019.01.008

This paper provides a comprehensive overview of machine learning applications in neuroscience, including neural decoding methodologies, model comparisons, and best practices for hyperparameter tuning.

### Additional References

- Churchland, M. M., et al. (2012). Neural population dynamics during reaching. *Nature*, 487(7405), 51-56.
- Pandarinath, C., et al. (2018). Inferring single-trial neural population dynamics using sequential auto-encoders. *Nature Methods*, 15(10), 805-815.
- Sussillo, D., et al. (2015). A neural network that finds a naturalistic solution for the production of muscle activity. *Nature Neuroscience*, 18(7), 1025-1033.

---

## License

This project is for educational purposes as part of a Data Science course.

---

## Contact

For questions or issues, please open an issue on GitHub or contact the project maintainer.

---

## Acknowledgments

- Neural recording data methodology based on standard motor cortex recording protocols
- Model implementations leverage scikit-learn and PyTorch libraries
- Analysis pipeline inspired by best practices from Glaser et al. (2019)
- Project structure follows data science best practices for reproducibility