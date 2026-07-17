"""
examples/01_linear_ridge_lasso.py
====================================
Demonstrates LinearRegression, RidgeRegression, LassoRegression, and
ElasticNetRegression on a synthetic dataset, comparing learned weights
and final training loss across regularization strategies.

Run: python examples/01_linear_ridge_lasso.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from data.datasets import make_regression
from data.preprocessing import StandardScaler
from data.split import train_test_split
from models.linear import LinearRegression, RidgeRegression, LassoRegression, ElasticNetRegression


def main():
    X, y, true_coef = make_regression(n_samples=300, n_features=5, noise=2.0, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LinearRegression": LinearRegression(learning_rate=0.1, n_iterations=1000),
        "Ridge (alpha=1.0)": RidgeRegression(learning_rate=0.1, n_iterations=1000, alpha=1.0),
        "Lasso (alpha=0.1)": LassoRegression(learning_rate=0.1, n_iterations=1000, alpha=0.1),
        "ElasticNet (alpha=0.5, l1_ratio=0.5)": ElasticNetRegression(learning_rate=0.1, n_iterations=1000,
                                                                       alpha=0.5, l1_ratio=0.5),
    }

    print(f"True coefficients (unscaled space): {np.round(true_coef, 3)}\n")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        metrics = model.evaluate(X_test_scaled, y_test)
        print(f"{name}")
        print(f"  learned weights : {np.round(model.weights, 3)}")
        print(f"  final loss      : {model.loss_history[-1]:.4f}")
        print(f"  test R^2        : {metrics['r2']:.4f}")
        print(f"  test MSE        : {metrics['mse']:.4f}\n")


if __name__ == "__main__":
    main()
