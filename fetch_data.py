"""
Data fetching and validation for neural decoding project.
Handles loading and basic validation of neural recording data.
"""

import os
import pickle
import numpy as np
import pandas as pd
from config import DATA_PATH, HISTORY_BINS
from logger import setup_logger

logger = setup_logger('fetch_data')


def fetch_neural_data(data_path=None):
    """
    Load neural recording data from pickle file.
    
    Parameters
    ----------
    data_path : str, optional
        Path to data file. If None, uses path from config.
        
    Returns
    -------
    data : dict or pd.DataFrame
        Loaded neural data
        
    Raises
    ------
    FileNotFoundError
        If data file does not exist
    ValueError
        If data format is invalid
    """
    if data_path is None:
        data_path = DATA_PATH
    
    logger.info(f"Fetching data from: {data_path}")
    
    # Check if file exists
    if not os.path.exists(data_path):
        logger.error(f"Data file not found: {data_path}")
        raise FileNotFoundError(
            f"Data file not found: {data_path}\n"
            f"Please ensure the data file is in the correct location or update config.py"
        )
    
    # Load pickle file
    try:
        with open(data_path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        logger.info("Data loaded successfully")
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise
    
    return data


def validate_data(data):
    """
    Validate that data has expected structure and content.
    
    Parameters
    ----------
    data : dict or any
        Neural recording data
        
    Returns
    -------
    is_valid : bool
        True if data is valid
    """
    logger.info("Validating data structure...")
    
    # Check if data is a dictionary
    if not isinstance(data, dict):
        logger.info(f"Data is type: {type(data)}")
        logger.info("Data appears to be a direct array/object, not a dictionary")
        logger.info("This is acceptable - loader.py will handle the conversion")
        return True
    
    required_keys = ['neural', 'vels']
    
    # Check for required keys
    for key in required_keys:
        if key not in data:
            logger.error(f"Missing required key: {key}")
            return False
    
    # Check data shapes
    neural_data = data['neural']
    velocity_data = data['vels']
    
    logger.info(f"Neural data shape: {neural_data.shape}")
    logger.info(f"Velocity data shape: {velocity_data.shape}")
    
    # Check that neural and velocity data have same number of time points
    if neural_data.shape[0] != velocity_data.shape[0]:
        logger.error("Neural and velocity data have different lengths")
        return False
    
    # Check for NaN or infinite values
    if np.any(np.isnan(neural_data)):
        logger.warning("Neural data contains NaN values")
    
    if np.any(np.isnan(velocity_data)):
        logger.warning("Velocity data contains NaN values")
    
    if np.any(np.isinf(neural_data)):
        logger.warning("Neural data contains infinite values")
    
    if np.any(np.isinf(velocity_data)):
        logger.warning("Velocity data contains infinite values")
    
    logger.info("Data validation complete")
    return True


def get_data_info(data):
    """
    Print summary information about the dataset.
    
    Parameters
    ----------
    data : dict or any
        Neural recording data
    """
    # Handle case where data is not a dictionary
    if not isinstance(data, dict):
        logger.info("Data structure is not a dictionary format")
        logger.info(f"Data type: {type(data)}")
        logger.info("Skipping detailed statistics - will be processed by loader.py")
        return
    
    neural_data = data['neural']
    velocity_data = data['vels']
    
    n_samples = neural_data.shape[0]
    n_neurons = neural_data.shape[1]
    
    # Assuming 100 Hz sampling rate
    duration_minutes = n_samples / (100 * 60)
    
    info = f"""
    {'='*60}
    DATASET INFORMATION
    {'='*60}
    Number of samples: {n_samples:,}
    Number of neurons: {n_neurons}
    Recording duration: {duration_minutes:.1f} minutes (at 100 Hz)
    Velocity dimensions: {velocity_data.shape[1]} (x and y)
    
    Neural activity statistics:
      Mean firing rate: {np.mean(neural_data):.2f} spikes/bin
      Std firing rate: {np.std(neural_data):.2f} spikes/bin
      Max firing rate: {np.max(neural_data):.2f} spikes/bin
    
    Velocity statistics:
      X velocity - Mean: {np.mean(velocity_data[:, 0]):.2f}, Std: {np.std(velocity_data[:, 0]):.2f}
      Y velocity - Mean: {np.mean(velocity_data[:, 1]):.2f}, Std: {np.std(velocity_data[:, 1]):.2f}
    {'='*60}
    """
    
    print(info)
    logger.info(info)


def check_data_availability():
    """
    Check if data file exists and is accessible.
    
    Returns
    -------
    available : bool
        True if data is available
    """
    if os.path.exists(DATA_PATH):
        logger.info(f"✓ Data file found: {DATA_PATH}")
        return True
    else:
        logger.error(f"✗ Data file not found: {DATA_PATH}")
        logger.info("\nPlease ensure the data file is available at the specified path.")
        logger.info("You can update the path in config.py (DATA_PATH variable)")
        return False


def main():
    """
    Main function to demonstrate data fetching and validation.
    """
    print("\n" + "="*60)
    print("DATA FETCHING AND VALIDATION")
    print("="*60)
    
    # Check availability
    if not check_data_availability():
        return
    
    # Fetch data
    try:
        data = fetch_neural_data()
    except Exception as e:
        logger.error(f"Failed to fetch data: {e}")
        return
    
    # Validate data
    if validate_data(data):
        logger.info("✓ Data validation passed")
    else:
        logger.error("✗ Data validation failed")
        return
    
    # Display data info
    get_data_info(data)
    
    logger.info("Data fetch complete!")


if __name__ == "__main__":
    main()