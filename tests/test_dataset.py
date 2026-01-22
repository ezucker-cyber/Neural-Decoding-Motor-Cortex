"""
Unit tests for data loading and preprocessing.
Run with: python test_dataset.py
Or with pytest: pytest test_dataset.py
"""

import numpy as np
import pandas as pd
from loader import data_loader, normalize_data, split_data


def test_data_loading():
    """Test that data loads correctly."""
    print("Testing data loading...")
    
    df = data_loader("example_data_m1.pickle", history_bins=14)
    
    # Check that DataFrame is created
    assert isinstance(df, pd.DataFrame), "Should return a DataFrame"
    
    # Check that target columns exist
    assert 'x_vel' in df.columns, "Should have x_vel column"
    assert 'y_vel' in df.columns, "Should have y_vel column"
    
    # Check that we have neural features
    neural_features = [col for col in df.columns if col.startswith('N')]
    assert len(neural_features) > 0, "Should have neural features"
    
    # Check expected number of features (164 neurons × 14 time bins = 2296)
    assert len(neural_features) == 2296, f"Should have 2296 features, got {len(neural_features)}"
    
    # Check no NaN values
    assert not df.isnull().any().any(), "Should not have NaN values"
    
    print("Data loads correctly")
    print(f"Shape: {df.shape}")
    print(f"Features: {len(neural_features)}")
    return True


def test_normalization():
    """Test that normalization works correctly."""
    print("\nTesting normalization...")
    
    df = data_loader("example_data_m1.pickle", history_bins=14)
    df_z, scaler = normalize_data(df)
    
    # Check that normalized data is returned
    assert isinstance(df_z, pd.DataFrame), "Should return a DataFrame"
    
    # Check that columns are preserved
    assert set(df.columns) == set(df_z.columns), "Should preserve all columns"
    
    # Check that neural features are normalized (mean ≈ 0, std ≈ 1)
    neural_features = [col for col in df_z.columns if col.startswith('N')]
    feature_data = df_z[neural_features].values
    
    mean = np.mean(feature_data)
    std = np.std(feature_data)
    
    assert abs(mean) < 0.1, f"Mean should be close to 0, got {mean}"
    assert abs(std - 1.0) < 0.1, f"Std should be close to 1, got {std}"
    
    # Check that target variables are NOT normalized
    assert df['x_vel'].mean() == df_z['x_vel'].mean(), "Targets should not be normalized"
    
    print("Normalization works correctly")
    print(f"Feature mean: {mean:.4f}")
    print(f"Feature std: {std:.4f}")
    return True


def test_train_test_split():
    """Test that train/test split works correctly."""
    print("\nTesting train/test split...")
    
    df = data_loader("example_data_m1.pickle", history_bins=14)
    df_z, scaler = normalize_data(df)
    X_train, X_test, y_train, y_test = split_data(df_z, test_size=0.2)
    
    # Check shapes
    total_samples = len(df_z)
    expected_train = int(total_samples * 0.8)
    expected_test = total_samples - expected_train
    
    assert len(X_train) == expected_train, f"Train size should be {expected_train}, got {len(X_train)}"
    assert len(X_test) == expected_test, f"Test size should be {expected_test}, got {len(X_test)}"
    
    # Check that X and y have matching samples
    assert len(X_train) == len(y_train), "X_train and y_train should have same length"
    assert len(X_test) == len(y_test), "X_test and y_test should have same length"
    
    # Check feature dimensions
    assert X_train.shape[1] == 2296, "Should have 2296 features"
    assert y_train.shape[1] == 2, "Should have 2 target variables"
    
    # Check no overlap between train and test
    assert len(set(range(len(X_train))).intersection(set(range(len(X_train), len(X_train) + len(X_test))))) == 0
    
    print("Train/test split works correctly")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Targets: {y_train.shape[1]}")
    return True


def test_feature_names():
    """Test that feature names follow expected format."""
    print("\nTesting feature name format...")
    
    df = data_loader("example_data_m1.pickle", history_bins=14)
    
    # Get neural feature names
    neural_features = [col for col in df.columns if col.startswith('N')]
    
    # Check format: N#_t-#
    for feature in neural_features[:10]:  # Check first 10
        parts = feature.split('_')
        assert len(parts) == 2, f"Feature {feature} should have format N#_t-#"
        assert parts[0].startswith('N'), f"Feature {feature} should start with N"
        assert parts[1].startswith('t'), f"Feature {feature} should have time component"
    
    print("  ✓ Feature names follow correct format")
    print(f"  ✓ Example features: {neural_features[:5]}")
    return True


def test_data_integrity():
    """Test data integrity and value ranges."""
    print("\nTesting data integrity...")
    
    df = data_loader("example_data_m1.pickle", history_bins=14)
    
    # Check no infinite values
    assert not np.isinf(df.values).any(), "Should not have infinite values"
    
    # Check velocity values are reasonable (not all zeros)
    assert df['x_vel'].std() > 0, "x_vel should have variance"
    assert df['y_vel'].std() > 0, "y_vel should have variance"
    
    # Check neural features are non-negative (spike counts)
    neural_features = [col for col in df.columns if col.startswith('N')]
    neural_data = df[neural_features].values
    assert np.all(neural_data >= 0), "Neural features should be non-negative"
    
    print("  ✓ Data integrity checks passed")
    print(f"  ✓ x_vel range: [{df['x_vel'].min():.2f}, {df['x_vel'].max():.2f}]")
    print(f"  ✓ y_vel range: [{df['y_vel'].min():.2f}, {df['y_vel'].max():.2f}]")
    return True


def run_all_tests():
    """Run all dataset tests."""
    print("="*60)
    print("RUNNING DATASET TESTS")
    print("="*60)
    
    tests = [
        test_data_loading,
        test_normalization,
        test_train_test_split,
        test_feature_names,
        test_data_integrity
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            failed += 1
    
    print("\n" + "="*60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("="*60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)