"""
Visualization functions for neural decoding analysis.
Creates plots for model comparison and cross-validation results.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_fold_scores(all_results, target_names=('x_vel', 'y_vel')):
    """
    Create plots showing individual fold scores for each model.
    
    Parameters
    ----------
    all_results : dict
        Dictionary of {model_name: results_dict}
    target_names : tuple
        Names of target variables
    """
    # Model name abbreviations
    abbrev_map = {
        'Ridge': 'RR',
        'SVM': 'SVM',
        'Random Forest': 'RF',
        'RNN': 'RNN'
    }
    
    model_names = list(all_results.keys())
    model_abbrevs = [abbrev_map.get(name, name[:3].upper()) for name in model_names]
    
    # Create separate plots for each target
    fig, axes = plt.subplots(1, len(target_names), figsize=(12, 6))
    if len(target_names) == 1:
        axes = [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
    
    for target_idx, target in enumerate(target_names):
        ax = axes[target_idx]
        
        for model_idx, model_name in enumerate(model_names):
            results = all_results[model_name]
            fold_scores = results['r2_scores'][target]
            
            # Create x positions with slight jitter for visibility
            n_points = len(fold_scores)
            x_pos = np.ones(n_points) * model_idx
            jitter = np.random.normal(0, 0.05, n_points)
            x_pos_jittered = x_pos + jitter
            
            # Plot individual fold scores
            ax.scatter(x_pos_jittered, fold_scores, alpha=0.7, s=100, 
                      color=colors[model_idx], edgecolors='black', linewidth=0.5)
            
            # Add mean line
            mean_score = np.mean(fold_scores)
            ax.plot([model_idx - 0.35, model_idx + 0.35], [mean_score, mean_score], 
                   color='black', linewidth=3, alpha=0.9, zorder=10)
            
            # Add error bar (range: max - min)
            error_range = (np.max(fold_scores) - np.min(fold_scores)) / 2
            ax.errorbar(model_idx, mean_score, yerr=error_range, 
                       fmt='none', ecolor='black', capsize=12, 
                       linewidth=2.5, capthick=2.5, alpha=0.9, zorder=10)
        
        ax.set_xlabel('Model', fontsize=14, fontweight='bold')
        ax.set_ylabel('R² Score', fontsize=14, fontweight='bold')
        ax.set_title(f'{target} - 5-Fold Validation', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(model_names)))
        ax.set_xticklabels(model_abbrevs, fontsize=12)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.show()


def plot_combined_fold_scores(all_results, target_names=('x_vel', 'y_vel')):
    """
    Create single plot with averaged R² across targets, showing individual fold scores.
    
    Parameters
    ----------
    all_results : dict
        Dictionary of {model_name: results_dict}
    target_names : tuple
        Names of target variables
    """
    # Model name abbreviations
    abbrev_map = {
        'Ridge': 'RR',
        'SVM': 'SVM',
        'Random Forest': 'RF',
        'RNN': 'RNN'
    }
    
    model_names = list(all_results.keys())
    model_abbrevs = [abbrev_map.get(name, name[:3].upper()) for name in model_names]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
    
    for model_idx, model_name in enumerate(model_names):
        results = all_results[model_name]
        
        # Average R² across targets for each fold
        n_folds = len(results['r2_scores'][target_names[0]])
        avg_fold_scores = []
        for fold_idx in range(n_folds):
            fold_avg = np.mean([results['r2_scores'][target][fold_idx] 
                               for target in target_names])
            avg_fold_scores.append(fold_avg)
        
        # Create x positions with slight jitter for visibility
        x_pos = np.ones(n_folds) * model_idx
        jitter = np.random.normal(0, 0.05, n_folds)
        x_pos_jittered = x_pos + jitter
        
        # Plot individual fold scores
        ax.scatter(x_pos_jittered, avg_fold_scores, alpha=0.7, s=100, 
                  color=colors[model_idx], edgecolors='black', linewidth=0.5,
                  label=f'{model_abbrevs[model_idx]}')
        
        # Add mean line
        mean_score = np.mean(avg_fold_scores)
        ax.plot([model_idx - 0.35, model_idx + 0.35], [mean_score, mean_score], 
               color='black', linewidth=3, alpha=0.9, zorder=10)
        
        # Add error bar (range: max - min)
        error_range = (np.max(avg_fold_scores) - np.min(avg_fold_scores)) / 2
        ax.errorbar(model_idx, mean_score, yerr=error_range, 
                   fmt='none', ecolor='black', capsize=12, 
                   linewidth=2.5, capthick=2.5, alpha=0.9, zorder=10)
    
    ax.set_xlabel('Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('R² Score (Averaged)', fontsize=14, fontweight='bold')
    ax.set_title('5-Fold Validation: Individual Fold Scores', 
                fontsize=16, fontweight='bold')
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_abbrevs, fontsize=12)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim([0, 1.05])
    ax.legend(loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.show()


def plot_comparison_bar(all_results, target_names=('x_vel', 'y_vel')):
    """
    Create bar plot comparing models with error bars.
    
    Parameters
    ----------
    all_results : dict
        Dictionary of {model_name: results_dict}
    target_names : tuple
        Names of target variables
    """
    model_names = list(all_results.keys())
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(model_names))
    width = 0.35
    
    for i, target in enumerate(target_names):
        means = []
        errors = []
        
        for model_name in model_names:
            fold_scores = all_results[model_name]['r2_scores'][target]
            means.append(np.mean(fold_scores))
            # Error as (max - min) / 2
            errors.append((np.max(fold_scores) - np.min(fold_scores)) / 2)
        
        ax.bar(x + i*width, means, width, yerr=errors, 
               capsize=5, label=target, alpha=0.8)
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('R² Score', fontsize=12)
    ax.set_title('Model Comparison: Mean R² ± Range', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.show()