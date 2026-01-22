"""
Logging setup for neural decoding project.
Configures logging to both console and file for tracking experiments.
"""

import logging
import os
from datetime import datetime
from config import LOG_DIR


def setup_logger(name='neural_decoding', log_file=None, level=logging.INFO):
    """
    Set up logger that writes to both console and file.
    
    Parameters
    ----------
    name : str
        Name of the logger
    log_file : str, optional
        Path to log file. If None, creates timestamped log file
    level : int
        Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        
    Returns
    -------
    logger : logging.Logger
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear any existing handlers
    logger.handlers = []
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        '%(levelname)s - %(message)s'
    )
    
    # Console handler (simple format)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    # File handler (detailed format)
    if log_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(LOG_DIR, f'neural_decoding_{timestamp}.log')
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    logger.info(f"Logger initialized. Logging to: {log_file}")
    
    return logger


def log_model_results(logger, model_name, results):
    """
    Log model performance results in a structured format.
    
    Parameters
    ----------
    logger : logging.Logger
        Logger instance
    model_name : str
        Name of the model
    results : dict
        Dictionary with 'r2_scores' key containing results
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"{model_name} Results")
    logger.info(f"{'='*60}")
    
    if 'r2_scores' in results:
        for target, scores in results['r2_scores'].items():
            mean_score = sum(scores) / len(scores)
            min_score = min(scores)
            max_score = max(scores)
            logger.info(f"{target}:")
            logger.info(f"  Mean R²: {mean_score:.4f}")
            logger.info(f"  Range: [{min_score:.4f}, {max_score:.4f}]")
            logger.info(f"  Fold scores: {[f'{s:.4f}' for s in scores]}")


def log_hyperparameters(logger, params_dict):
    """
    Log hyperparameters for a model.
    
    Parameters
    ----------
    logger : logging.Logger
        Logger instance
    params_dict : dict
        Dictionary of hyperparameters
    """
    logger.info("Hyperparameters:")
    for param, value in params_dict.items():
        logger.info(f"  {param}: {value}")


def log_feature_importance(logger, importance_df, top_n=20):
    """
    Log top N important features.
    
    Parameters
    ----------
    logger : logging.Logger
        Logger instance
    importance_df : pd.DataFrame
        DataFrame with 'feature' and 'importance' columns
    top_n : int
        Number of top features to log
    """
    logger.info(f"\nTop {top_n} Important Features:")
    for i, row in importance_df.head(top_n).iterrows():
        logger.info(f"  {i+1}. {row['feature']}: {row['importance']:.6f}")


# Example usage
if __name__ == "__main__":
    # Create logger
    logger = setup_logger()
    
    # Test logging at different levels
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")