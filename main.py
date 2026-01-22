"""
Main script for neural decoding analysis.
Trains models using 5 different 80/20 train/test splits and compares performance.
"""

import os
import numpy as np
import warnings

from loader import data_loader, normalize_data
from fit_models import (
    fit_ridge_regression,
    fit_svm,
    fit_random_forest,
    fit_RNN,
    evaluate_model_with_splits
)
from feature_importance import run_feature_importance_analysis
from plots import (
    plot_comparison_bar,
    plot_fold_scores,
    plot_combined_fold_scores
)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='Solver terminated early')


def main(skip_svm=False, run_feature_analysis=True):
    """
    Main function to run neural decoding with 5-fold train/test splits.
    
    Parameters
    ----------
    skip_svm : bool
        If True, skip SVM training (useful if it's too slow)
    run_feature_analysis : bool
        If True, run feature importance analysis after training
    """
    
    # Path to data
    data_path = "example_data_m1.pickle"

    # Load and prepare data
    print("Loading and preparing data...")
    df = data_loader(data_path, history_bins=14)
    df_z, scaler = normalize_data(df)
    
    # Get all data (we'll do our own splits)
    X = df_z.drop(columns=['x_vel', 'y_vel']).values
    y = df_z[['x_vel', 'y_vel']].values
    
    print(f"  Total samples: {X.shape[0]}")
    print(f"  Features: {X.shape[1]}")

    # Run 5-fold validation for each model
    print("\n" + "="*60)
    print("Running 5-Fold Train/Test Split Validation (80/20)")
    print("="*60)
    
    all_results = {}
    
    # Ridge Regression
    print("\nRidge Regression:")
    all_results['Ridge'] = evaluate_model_with_splits(
        X, y, 
        model_func=fit_ridge_regression,
        model_params={'alpha': 100.0}
    )
    
    # SVM (optional - can be slow)
    if not skip_svm:
        print("\nSVM (Linear) - This may take a while:")
        all_results['SVM'] = evaluate_model_with_splits(
            X, y,
            model_func=fit_svm,
            model_params={'C': 1.0, 'kernel': 'linear', 'max_iter': 5000}
        )
    else:
        print("\n[Skipping SVM - set skip_svm=False to include it]")
    
    # Random Forest
    print("\nRandom Forest:")
    all_results['Random Forest'] = evaluate_model_with_splits(
        X, y,
        model_func=fit_random_forest,
        model_params={'n_estimators': 100, 'max_depth': 10}
    )
    
    # RNN
    print("\nRNN (PyTorch):")
    # For RNN, we need a wrapper function since it needs history_bins
    def fit_rnn_wrapper(X_train, y_train, history_bins=14, hidden_units=50, epochs=30):
        return fit_RNN(X_train, y_train, history_bins=history_bins, 
                      hidden_units=hidden_units, epochs=epochs, verbose=False)
    
    all_results['RNN'] = evaluate_model_with_splits(
        X, y,
        model_func=fit_rnn_wrapper,
        model_params={'history_bins': 14, 'hidden_units': 50, 'epochs': 30}
    )

    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    for model_name, results in all_results.items():
        print(f"\n{model_name}:")
        for target in ['x_vel', 'y_vel']:
            scores = results['r2_scores'][target]
            mean_r2 = np.mean(scores)
            std_r2 = np.std(scores)
            min_r2 = np.min(scores)
            max_r2 = np.max(scores)
            print(f"  {target}: {mean_r2:.4f} ± {(max_r2-min_r2)/2:.4f} (range: [{min_r2:.4f}, {max_r2:.4f}])")
    
    # Create visualizations
    print("\nGenerating plots...")
    plot_comparison_bar(all_results)
    plot_fold_scores(all_results)
    plot_combined_fold_scores(all_results)
    
    # Feature importance analysis
    if run_feature_analysis:
        # Train final models on all data for feature importance
        print("\n" + "="*60)
        print("Training final models for feature importance analysis...")
        print("="*60)
        
        # Get feature names
        feature_names = df_z.drop(columns=['x_vel', 'y_vel']).columns.tolist()
        
        # Train models on 80% of data
        from sklearn.model_selection import train_test_split
        X_train_final, X_test_final, y_train_final, y_test_final = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        final_models = {}
        
        print("\n  Training Ridge...")
        final_models['Ridge'] = fit_ridge_regression(X_train_final, y_train_final, alpha=100.0)
        
        if not skip_svm:
            print("  Training SVM...")
            final_models['SVM'] = fit_svm(X_train_final, y_train_final, C=1.0, 
                                          kernel='linear', max_iter=5000)
        
        print("  Training Random Forest...")
        final_models['Random Forest'] = fit_random_forest(X_train_final, y_train_final, 
                                                          n_estimators=100, max_depth=10)
        
        # Run feature importance analysis
        importance_results = run_feature_importance_analysis(
            final_models, feature_names, top_n=20, history_bins=14
        )
    
    print("\nDone!")


if __name__ == "__main__":
    main()