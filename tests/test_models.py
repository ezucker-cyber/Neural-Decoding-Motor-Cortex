"""
Unit tests for model training and prediction.
Run with: python test_models.py
Or with pytest: pytest test_models.py
"""

import numpy as np
from sklearn.model_selection import train_test_split

from loader import data_loader, normalize_data
from fit_models import (
    fit_ridge_regression,
    fit_svm,
    fit_random_forest,
    fit_RNN,
    evaluate_model
)


def load_test_data():
    """Load and prepare test data."""
    df = data_loader("example_data_m1.pickle", history_bins=14)
    df_z, scaler = normalize_data(df)
    X = df_z.drop(columns=['x_vel', 'y_vel']).values
    y = df_z[['x_vel', 'y_vel']].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


def test_ridge_regression():
    """Test Ridge Regression training and prediction."""
    print("Testing Ridge Regression...")
    
    X_train, X_test, y_train, y_test = load_test_data()
    
    # Train model
    model = fit_ridge_regression(X_train, y_train, alpha=100.0)
    
    # Check model has been fitted
    assert hasattr(model, 'coef_'), "Model should have coefficients"
    
    # Check coefficient shape
    assert model.coef_.shape == (2, X_train.shape[1]), "Coefficients shape should match (n_outputs, n_features)"
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Check prediction shape
    assert y_pred.shape == y_test.shape, "Predictions should match test set shape"
    
    # Check predictions are reasonable (not all zeros or NaN)
    assert not np.all(y_pred == 0), "Predictions should not all be zero"
    assert not np.isnan(y_pred).any(), "Predictions should not contain NaN"
    
    # Evaluate
    metrics, _ = evaluate_model(model, X_test, y_test)
    r2_x = metrics['x_vel']['R2']
    r2_y = metrics['y_vel']['R2']
    
    # Check R2 is reasonable (should be positive for a decent model)
    assert r2_x > 0.5, f"R2 for x_vel should be > 0.5, got {r2_x:.4f}"
    assert r2_y > 0.5, f"R2 for y_vel should be > 0.5, got {r2_y:.4f}"
    
    print(f"  ✓ Ridge R² - x_vel: {r2_x:.4f}, y_vel: {r2_y:.4f}")
    return True


def test_svm():
    """Test SVM training and prediction."""
    print("\nTesting SVM...")
    
    X_train, X_test, y_train, y_test = load_test_data()
    
    # Use smaller dataset for speed
    X_train_small = X_train[:1000]
    y_train_small = y_train[:1000]
    
    # Train model
    model = fit_svm(X_train_small, y_train_small, C=1.0, kernel='linear', max_iter=1000)
    
    # Check model structure
    assert hasattr(model, 'estimators_'), "SVM should have estimators"
    assert len(model.estimators_) == 2, "Should have 2 estimators (one per output)"
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Check prediction shape
    assert y_pred.shape == y_test.shape, "Predictions should match test set shape"
    
    # Check predictions are reasonable
    assert not np.all(y_pred == 0), "Predictions should not all be zero"
    assert not np.isnan(y_pred).any(), "Predictions should not contain NaN"
    
    print(f"  ✓ SVM trains and predicts successfully")
    return True


def test_random_forest():
    """Test Random Forest training and prediction."""
    print("\nTesting Random Forest...")
    
    X_train, X_test, y_train, y_test = load_test_data()
    
    # Train model
    model = fit_random_forest(X_train, y_train, n_estimators=50, max_depth=10)
    
    # Check model has trees
    assert hasattr(model, 'estimators_'), "Random Forest should have estimators"
    assert len(model.estimators_) == 50, "Should have 50 trees"
    
    # Check feature importances exist
    assert hasattr(model, 'feature_importances_'), "Should have feature importances"
    assert len(model.feature_importances_) == X_train.shape[1], "Should have importance for each feature"
    assert np.sum(model.feature_importances_) > 0, "Feature importances should sum to positive value"
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Check prediction shape
    assert y_pred.shape == y_test.shape, "Predictions should match test set shape"
    
    # Check predictions are reasonable
    assert not np.all(y_pred == 0), "Predictions should not all be zero"
    assert not np.isnan(y_pred).any(), "Predictions should not contain NaN"
    
    # Evaluate
    metrics, _ = evaluate_model(model, X_test, y_test)
    r2_x = metrics['x_vel']['R2']
    r2_y = metrics['y_vel']['R2']
    
    assert r2_x > 0.3, f"R2 for x_vel should be > 0.3, got {r2_x:.4f}"
    assert r2_y > 0.3, f"R2 for y_vel should be > 0.3, got {r2_y:.4f}"
    
    print(f"  ✓ Random Forest R² - x_vel: {r2_x:.4f}, y_vel: {r2_y:.4f}")
    return True


def test_rnn():
    """Test RNN training and prediction."""
    print("\nTesting RNN...")
    
    X_train, X_test, y_train, y_test = load_test_data()
    
    # Use smaller dataset and fewer epochs for speed
    X_train_small = X_train[:2000]
    y_train_small = y_train[:2000]
    
    # Train model
    model = fit_RNN(X_train_small, y_train_small, 
                   history_bins=14, hidden_units=25, epochs=5, verbose=False)
    
    # Check model wrapper exists
    assert hasattr(model, 'model'), "Should have wrapped PyTorch model"
    assert hasattr(model, 'predict'), "Should have predict method"
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Check prediction shape
    assert y_pred.shape == y_test.shape, "Predictions should match test set shape"
    
    # Check predictions are reasonable
    assert not np.all(y_pred == 0), "Predictions should not all be zero"
    assert not np.isnan(y_pred).any(), "Predictions should not contain NaN"
    
    print(f"  ✓ RNN trains and predicts successfully")
    return True


def test_model_reproducibility():
    """Test that models give consistent results with same random seed."""
    print("\nTesting model reproducibility...")
    
    X_train, X_test, y_train, y_test = load_test_data()
    
    # Train Ridge twice with same parameters
    model1 = fit_ridge_regression(X_train, y_train, alpha=100.0)
    model2 = fit_ridge_regression(X_train, y_train, alpha=100.0)
    
    # Predictions should be identical
    y_pred1 = model1.predict(X_test)
    y_pred2 = model2.predict(X_test)
    
    assert np.allclose(y_pred1, y_pred2), "Ridge should give reproducible results"
    
    print(f"  ✓ Models give reproducible results")
    return True


def test_model_performance_thresholds():
    """Test that models meet minimum performance thresholds."""
    print("\nTesting model performance thresholds...")
    
    X_train, X_test, y_train, y_test = load_test_data()
    
    # Ridge should achieve good performance
    ridge = fit_ridge_regression(X_train, y_train, alpha=100.0)
    metrics, _ = evaluate_model(ridge, X_test, y_test)
    
    r2_ridge = (metrics['x_vel']['R2'] + metrics['y_vel']['R2']) / 2
    assert r2_ridge > 0.6, f"Ridge average R² should be > 0.6, got {r2_ridge:.4f}"
    
    # Random Forest should achieve reasonable performance
    rf = fit_random_forest(X_train, y_train, n_estimators=50, max_depth=10)
    metrics, _ = evaluate_model(rf, X_test, y_test)
    
    r2_rf = (metrics['x_vel']['R2'] + metrics['y_vel']['R2']) / 2
    assert r2_rf > 0.4, f"Random Forest average R² should be > 0.4, got {r2_rf:.4f}"
    
    print(f"  ✓ Ridge avg R²: {r2_ridge:.4f}")
    print(f"  ✓ Random Forest avg R²: {r2_rf:.4f}")
    return True


def run_all_tests():
    """Run all model tests."""
    print("="*60)
    print("RUNNING MODEL TESTS")
    print("="*60)
    
    tests = [
        test_ridge_regression,
        test_random_forest,
        test_rnn,
        test_model_reproducibility,
        test_model_performance_thresholds,
        # test_svm,  # Commented out - can be slow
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