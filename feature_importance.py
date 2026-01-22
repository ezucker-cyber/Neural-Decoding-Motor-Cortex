"""
Feature importance analysis for neural decoding models.
Analyzes and visualizes the most important features for Ridge, SVM, and Random Forest.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler


def get_ridge_importance(model, feature_names):
    """
    Extract feature importance from Ridge regression model.
    Uses absolute coefficient values averaged across outputs.
    
    Parameters
    ----------
    model : Ridge
        Fitted Ridge regression model
    feature_names : list
        Names of features
        
    Returns
    -------
    importance_df : pd.DataFrame
        DataFrame with features and their importance scores
    """
    # Get coefficients for both outputs (x_vel, y_vel)
    coefs = np.abs(model.coef_)  # Shape: (2, n_features)
    
    # Average importance across both outputs
    avg_importance = np.mean(coefs, axis=0)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': avg_importance
    })
    
    # Sort by importance
    importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    return importance_df


def get_svm_importance(model, feature_names):
    """
    Extract feature importance from linear SVM model.
    Uses absolute coefficient values averaged across outputs.
    
    Parameters
    ----------
    model : MultiOutputRegressor with SVR estimators
        Fitted SVM model
    feature_names : list
        Names of features
        
    Returns
    -------
    importance_df : pd.DataFrame
        DataFrame with features and their importance scores
    """
    # Extract coefficients from each SVR (one per output)
    coefs = []
    for estimator in model.estimators_:
        if hasattr(estimator, 'coef_'):
            coefs.append(np.abs(estimator.coef_[0]))
    
    coefs = np.array(coefs)  # Shape: (2, n_features)
    
    # Average importance across both outputs
    avg_importance = np.mean(coefs, axis=0)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': avg_importance
    })
    
    # Sort by importance
    importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    return importance_df


def get_rf_importance(model, feature_names):
    """
    Extract feature importance from Random Forest model.
    Uses built-in feature_importances_.
    
    Parameters
    ----------
    model : RandomForestRegressor
        Fitted Random Forest model
    feature_names : list
        Names of features
        
    Returns
    -------
    importance_df : pd.DataFrame
        DataFrame with features and their importance scores
    """
    # Get feature importances (already averaged across trees and outputs)
    importance = model.feature_importances_
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    })
    
    # Sort by importance
    importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    return importance_df


def parse_feature_name(feature_name):
    """
    Parse feature name to extract neuron and time bin information.
    
    Parameters
    ----------
    feature_name : str
        Feature name (e.g., 'N42_t-1' or 'neuron_5_bin_-3')
        
    Returns
    -------
    neuron_id : int
        Neuron index
    time_bin : int
        Time bin (negative = past)
    """
    try:
        parts = str(feature_name).split('_')
        
        # Handle format: N42_t-1
        if len(parts) == 2 and parts[0].startswith('N') and parts[1].startswith('t'):
            neuron_id = int(parts[0][1:])  # Remove 'N' prefix
            time_bin = int(parts[1][1:])    # Remove 't' prefix
            return neuron_id, time_bin
        
        # Handle format: neuron_42_bin_-1 (old format)
        elif len(parts) >= 4 and parts[0] == 'neuron' and parts[2] == 'bin':
            neuron_id = int(parts[1])
            time_bin = int(parts[3])
            return neuron_id, time_bin
            
    except (ValueError, IndexError) as e:
        pass
    
    return None, None


def analyze_feature_importance(models_dict, feature_names, top_n=20):
    """
    Analyze feature importance for Ridge, SVM, and Random Forest models.
    
    Parameters
    ----------
    models_dict : dict
        Dictionary of {model_name: fitted_model}
        Should contain 'Ridge', 'SVM', and 'Random Forest'
    feature_names : list
        Names of all features
    top_n : int
        Number of top features to analyze
        
    Returns
    -------
    importance_results : dict
        Dictionary of {model_name: importance_df}
    """
    importance_results = {}
    
    # Ridge Regression
    if 'Ridge' in models_dict:
        print("Analyzing Ridge Regression feature importance...")
        importance_results['Ridge'] = get_ridge_importance(
            models_dict['Ridge'], feature_names
        )
    
    # SVM
    if 'SVM' in models_dict:
        print("Analyzing SVM feature importance...")
        importance_results['SVM'] = get_svm_importance(
            models_dict['SVM'], feature_names
        )
    
    # Random Forest
    if 'Random Forest' in models_dict:
        print("Analyzing Random Forest feature importance...")
        importance_results['Random Forest'] = get_rf_importance(
            models_dict['Random Forest'], feature_names
        )
    
    return importance_results


def get_neuron_importance(importance_df):
    """
    Aggregate feature importance by neuron (averaging across all time bins).
    
    Parameters
    ----------
    importance_df : pd.DataFrame
        DataFrame with 'feature' and 'importance' columns
        
    Returns
    -------
    neuron_importance_df : pd.DataFrame
        DataFrame with neuron-level importance, sorted by importance
    """
    neuron_importance = {}
    
    for _, row in importance_df.iterrows():
        neuron_id, time_bin = parse_feature_name(row['feature'])
        if neuron_id is not None:
            if neuron_id not in neuron_importance:
                neuron_importance[neuron_id] = []
            neuron_importance[neuron_id].append(row['importance'])
    
    # Calculate average importance per neuron
    neuron_avg = {}
    for neuron_id, importances in neuron_importance.items():
        neuron_avg[f'N{neuron_id}'] = np.mean(importances)
    
    # Create DataFrame
    neuron_df = pd.DataFrame({
        'neuron': list(neuron_avg.keys()),
        'importance': list(neuron_avg.values())
    })
    
    # Sort by importance
    neuron_df = neuron_df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    return neuron_df


def plot_feature_importance(importance_results, top_n=20):
    """
    Create bar plots showing top N features for each model.
    
    Parameters
    ----------
    importance_results : dict
        Dictionary of {model_name: importance_df}
    top_n : int
        Number of top features to display
    """
    n_models = len(importance_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
    
    if n_models == 1:
        axes = [axes]
    
    # Metric labels for each model
    metric_labels = {
        'Ridge': 'Absolute Coefficient Value',
        'SVM': 'Absolute Coefficient Value',
        'Random Forest': 'Gini Importance'
    }
    
    for idx, (model_name, importance_df) in enumerate(importance_results.items()):
        ax = axes[idx]
        
        # Get top N features
        top_features = importance_df.head(top_n)
        
        # Create horizontal bar plot
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_features['importance'], alpha=0.8, color='steelblue')
        
        # Customize
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features['feature'], fontsize=9)
        ax.invert_yaxis()  # Top feature at top
        
        # Add metric type to xlabel
        metric_label = metric_labels.get(model_name, 'Importance')
        ax.set_xlabel(metric_label, fontsize=12, fontweight='bold')
        ax.set_title(f'{model_name}\nTop {top_n} Features', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_neuron_importance(importance_results, top_n=20):
    """
    Create bar plots showing top N neurons for each model (averaged across time bins).
    
    Parameters
    ----------
    importance_results : dict
        Dictionary of {model_name: importance_df}
    top_n : int
        Number of top neurons to display
    """
    n_models = len(importance_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
    
    if n_models == 1:
        axes = [axes]
    
    # Metric labels for each model
    metric_labels = {
        'Ridge': 'Avg Absolute Coefficient',
        'SVM': 'Avg Absolute Coefficient',
        'Random Forest': 'Avg Gini Importance'
    }
    
    for idx, (model_name, importance_df) in enumerate(importance_results.items()):
        ax = axes[idx]
        
        # Aggregate by neuron
        neuron_df = get_neuron_importance(importance_df)
        
        # Get top N neurons
        top_neurons = neuron_df.head(top_n)
        
        # Create horizontal bar plot
        y_pos = np.arange(len(top_neurons))
        ax.barh(y_pos, top_neurons['importance'], alpha=0.8, color='coral')
        
        # Customize
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_neurons['neuron'], fontsize=9)
        ax.invert_yaxis()  # Top neuron at top
        
        # Add metric type to xlabel
        metric_label = metric_labels.get(model_name, 'Importance')
        ax.set_xlabel(metric_label, fontsize=12, fontweight='bold')
        ax.set_title(f'{model_name}\nTop {top_n} Neurons (Averaged Across Time)', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    """
    Create bar plots showing top N features for each model.
    
    Parameters
    ----------
    importance_results : dict
        Dictionary of {model_name: importance_df}
    top_n : int
        Number of top features to display
    """
    n_models = len(importance_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
    
    if n_models == 1:
        axes = [axes]
    
    # Metric labels for each model
    metric_labels = {
        'Ridge': 'Absolute Coefficient Value',
        'SVM': 'Absolute Coefficient Value',
        'Random Forest': 'Gini Importance'
    }
    
    for idx, (model_name, importance_df) in enumerate(importance_results.items()):
        ax = axes[idx]
        
        # Get top N features
        top_features = importance_df.head(top_n)
        
        # Create horizontal bar plot
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_features['importance'], alpha=0.8, color='steelblue')
        
        # Customize
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features['feature'], fontsize=9)
        ax.invert_yaxis()  # Top feature at top
        
        # Add metric type to xlabel
        metric_label = metric_labels.get(model_name, 'Importance')
        ax.set_xlabel(metric_label, fontsize=12, fontweight='bold')
        ax.set_title(f'{model_name}\nTop {top_n} Features', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_importance_heatmap(importance_results, top_n=20):
    """
    Create heatmap comparing feature importance across models.
    
    Parameters
    ----------
    importance_results : dict
        Dictionary of {model_name: importance_df}
    top_n : int
        Number of top features to include
    """
    import seaborn as sns
    
    # Collect all unique top features across models
    all_top_features = set()
    for importance_df in importance_results.values():
        all_top_features.update(importance_df.head(top_n)['feature'].tolist())
    
    all_top_features = sorted(list(all_top_features))
    
    # Create matrix of importances
    importance_matrix = []
    model_names = list(importance_results.keys())
    
    for model_name in model_names:
        importance_df = importance_results[model_name]
        # Create dictionary for fast lookup
        importance_dict = dict(zip(importance_df['feature'], importance_df['importance']))
        
        # Get importance for each feature (0 if not in top features)
        row = [importance_dict.get(feat, 0) for feat in all_top_features]
        importance_matrix.append(row)
    
    importance_matrix = np.array(importance_matrix)
    
    # Normalize each row to make comparison easier
    importance_matrix_norm = importance_matrix / importance_matrix.max(axis=1, keepdims=True)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    
    sns.heatmap(importance_matrix_norm.T, 
                xticklabels=model_names,
                yticklabels=all_top_features,
                cmap='YlOrRd',
                cbar_kws={'label': 'Normalized Importance'},
                ax=ax)
    
    ax.set_title('Feature Importance Comparison Across Models\n(Normalized)', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Feature', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_temporal_importance(importance_results, history_bins=14):
    """
    Analyze which time bins are most important across all neurons.
    
    Parameters
    ----------
    importance_results : dict
        Dictionary of {model_name: importance_df}
    history_bins : int
        Number of time bins in history
    """
    fig, axes = plt.subplots(1, len(importance_results), figsize=(6*len(importance_results), 5))
    
    if len(importance_results) == 1:
        axes = [axes]
    
    for idx, (model_name, importance_df) in enumerate(importance_results.items()):
        ax = axes[idx]
        
        # Aggregate importance by time bin
        time_bin_importance = {}
        
        for _, row in importance_df.iterrows():
            neuron_id, time_bin = parse_feature_name(row['feature'])
            if time_bin is not None:
                if time_bin not in time_bin_importance:
                    time_bin_importance[time_bin] = []
                time_bin_importance[time_bin].append(row['importance'])
        
        # Calculate average importance per time bin
        bins = sorted(time_bin_importance.keys())
        avg_importance = [np.mean(time_bin_importance[b]) for b in bins]
        
        # Plot
        ax.bar(bins, avg_importance, alpha=0.8, color='coral')
        ax.set_xlabel('Time Bin (relative to current)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average Feature Importance', fontsize=12, fontweight='bold')
        ax.set_title(f'{model_name}\nTemporal Feature Importance', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.axvline(x=0, color='black', linestyle='--', linewidth=2, alpha=0.5, 
                  label='Current time')
        ax.legend()
    
    plt.tight_layout()
    plt.show()


def summarize_feature_importance(importance_results, top_n=20):
    """
    Print summary statistics about feature importance.
    
    Parameters
    ----------
    importance_results : dict
        Dictionary of {model_name: importance_df}
    top_n : int
        Number of top features to summarize
    """
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE SUMMARY")
    print("="*60)
    
    for model_name, importance_df in importance_results.items():
        print(f"\n{model_name}:")
        print(f"  Total features: {len(importance_df)}")
        
        top_features = importance_df.head(top_n)
        print(f"\n  Top {top_n} features:")
        for i, row in top_features.iterrows():
            print(f"    {i+1}. {row['feature']}: {row['importance']:.6f}")
        
        # Analyze temporal distribution
        time_bins = []
        for feat in top_features['feature']:
            _, time_bin = parse_feature_name(feat)
            if time_bin is not None:
                time_bins.append(time_bin)
        
        if time_bins:
            print(f"\n  Time bin distribution in top {top_n}:")
            print(f"    Most recent (closest to 0): {max(time_bins)}")
            print(f"    Furthest in past: {min(time_bins)}")
            print(f"    Average time bin: {np.mean(time_bins):.1f}")
        
        # Show top neurons (averaged across time)
        neuron_df = get_neuron_importance(importance_df)
        print(f"\n  Top 10 neurons (averaged across all time bins):")
        for i, row in neuron_df.head(10).iterrows():
            print(f"    {i+1}. {row['neuron']}: {row['importance']:.6f}")


def run_feature_importance_analysis(models_dict, feature_names, top_n=20, history_bins=14):
    """
    Complete feature importance analysis pipeline.
    
    Parameters
    ----------
    models_dict : dict
        Dictionary of {model_name: fitted_model}
    feature_names : list
        Names of all features
    top_n : int
        Number of top features to analyze
    history_bins : int
        Number of time bins in history
    """
    # Analyze importance
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    importance_results = analyze_feature_importance(models_dict, feature_names, top_n)
    
    # Print summary
    summarize_feature_importance(importance_results, top_n)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    print("\n1. Feature-level importance (neuron + time bin)...")
    plot_feature_importance(importance_results, top_n)
    
    print("\n2. Neuron-level importance (averaged across time)...")
    plot_neuron_importance(importance_results, top_n)
    
    return importance_results