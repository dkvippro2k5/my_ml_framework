"""
examples/03_ensemble_power.py
================================
Compares a single DecisionTree against RandomForest, AdaBoost, and
GradientBoostedTrees on the same classification dataset, illustrating
the accuracy gains that ensembling typically provides over one weak learner.

Run: python examples/03_ensemble_power.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.datasets import make_classification
from data.split import train_test_split
from models.trees.decision_tree import DecisionTree
from models.ensemble.random_forest import RandomForest
from models.ensemble.adaboost import AdaBoost
from models.ensemble.xgboost import GradientBoostedTrees


def main():
    X, y = make_classification(n_samples=400, n_features=4, n_classes=2, class_sep=1.5, random_state=21)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=21)

    models = {
        "Single Decision Tree (depth=3)": DecisionTree(task="classification", max_depth=3),
        "Random Forest (10 trees)": RandomForest(n_estimators=10, task="classification",
                                                    max_depth=4, random_state=21),
        "AdaBoost (30 stumps)": AdaBoost(n_estimators=30),
        "Gradient Boosted Trees (30 rounds)": GradientBoostedTrees(n_estimators=30, learning_rate=0.2,
                                                                      max_depth=2, task="classification"),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = model.evaluate(X_test, y_test)["accuracy"]
        print(f"{name:40s} -> test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
