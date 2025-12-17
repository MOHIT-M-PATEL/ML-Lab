import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine  # A popular UCI dataset
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score

def run_ensemble_demo():
    """
    Demonstrates Bagging and Boosting methods on the UCI Wine dataset.
    """
    
    # 1. Load the Dataset
    # We're using the Wine dataset from the UCI repository,
    # which is included in scikit-learn.
    try:
        data = load_wine()
        X = data.data
        y = data.target
        
        print("--- Dataset Information ---")
        print(f"Dataset: UCI Wine")
        print(f"Number of samples: {X.shape[0]}")
        print(f"Number of features: {X.shape[1]}")
        print(f"Number of classes: {len(np.unique(y))}\n")

    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # 2. Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print("--- Model Training ---")

    # 3. Baseline Model: Single Decision Tree
    # We create a "weak learner" by limiting its depth.
    # This is the building block for our ensemble methods.
    base_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
    
    base_tree.fit(X_train, y_train)
    y_pred_base = base_tree.predict(X_test)
    acc_base = accuracy_score(y_test, y_pred_base)
    
    print(f"1. Baseline (Single Decision Tree) Accuracy: {acc_base * 100:.2f}%")

    # 4. Bagging (Bootstrap Aggregating)
    # Trains multiple trees on different random subsets (with replacement)
    # of the data and uses majority voting for prediction.
    # This primarily helps to reduce variance (overfitting).
    
    bagging_model = BaggingClassifier(
        estimator=base_tree,  # Use our tree as the base (changed from base_estimator)
        n_estimators=100,         # Build 100 trees
        random_state=42,
        n_jobs=-1                 # Use all available CPU cores
    )
    
    bagging_model.fit(X_train, y_train)
    y_pred_bagging = bagging_model.predict(X_test)
    acc_bagging = accuracy_score(y_test, y_pred_bagging)
    
    print(f"2. Bagging Classifier Accuracy: {acc_bagging * 100:.2f}%")

    # 5. Boosting (Adaptive Boosting - AdaBoost)
    # Trains models sequentially. Each new model pays more attention
    # to the samples that were misclassified by the previous models.
    # This primarily helps to reduce bias.
    
    # For AdaBoost, it's common to use a very simple base learner,
    # like a "stump" (a tree with only 1 split).
    ada_base_learner = DecisionTreeClassifier(max_depth=1, random_state=42)

    boosting_model = AdaBoostClassifier(
        estimator=ada_base_learner, # (changed from base_estimator)
        n_estimators=100,         # Build 100 sequential models
        learning_rate=0.5,        # Controls the contribution of each model
        random_state=42
    )
    
    boosting_model.fit(X_train, y_train)
    y_pred_boosting = boosting_model.predict(X_test)
    acc_boosting = accuracy_score(y_test, y_pred_boosting)
    
    print(f"3. Boosting (AdaBoost) Classifier Accuracy: {acc_boosting * 100:.2f}%")

    # 6. Final Summary
    print("\n--- Final Comparison ---")
    print(f"Baseline Tree: {acc_base * 100:.2f}%")
    print(f"Bagging:       {acc_bagging * 100:.2f}%")
    print(f"Boosting:      {acc_boosting * 100:.2f}%")
    print("\nNote: Both Bagging and Boosting typically improve upon the")
    print("performance of a single weak learner.")

if __name__ == "__main__":
    run_ensemble_demo()

