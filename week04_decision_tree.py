"""
Week 04 – Evaluation and Decision Tree
Uses scikit-learn's built-in Wine dataset.

Run:
    pip install -r requirements.txt
    python week04_decision_tree.py
"""

from pathlib import Path
import json

import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42


def main():
    # 1. Load the built-in dataset.
    wine = load_wine()
    X, y = wine.data, wine.target
    class_names = list(wine.target_names)

    # 2. Keep a final test set untouched during model selection.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 3. Compare candidate tree depths using stratified folds from training data.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    depth_results = []
    for depth in (1, 3, 5):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        depth_results.append({
            "max_depth": depth,
            "fold_accuracy": [round(float(s), 4) for s in scores],
            "mean_accuracy": round(float(scores.mean()), 4),
            "std_accuracy": round(float(scores.std()), 4),
        })

    # 4. Compare a shallow and unrestricted tree on training/development folds.
    shallow = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
    unrestricted = DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE)
    shallow_scores = cross_val_score(shallow, X_train, y_train, cv=cv, scoring="accuracy")
    unrestricted_scores = cross_val_score(unrestricted, X_train, y_train, cv=cv, scoring="accuracy")

    # 5. Tune depth and minimum leaf size using training folds only.
    # The held-out test set is not passed to GridSearchCV.
    pipeline = Pipeline([
        ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE))
    ])
    parameter_grid = {
        "tree__max_depth": [1, 3, 5, None],
        "tree__min_samples_leaf": [1, 2, 4],
    }
    search = GridSearchCV(
        pipeline,
        param_grid=parameter_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    # 6. Evaluate the selected model once on the untouched test set.
    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    accuracy = accuracy_score(y_test, y_pred)

    # Find one incorrect prediction to explain.
    mistakes = np.flatnonzero(y_test != y_pred)
    if len(mistakes):
        i = int(mistakes[0])
        class_error = (
            f"One class error: actual class was '{class_names[y_test[i]]}', "
            f"but the model predicted '{class_names[y_pred[i]]}'."
        )
    else:
        class_error = "No incorrect predictions occurred on this test split."

    # 7. Separately calculate regression metrics on a small numeric example.
    actual = np.array([3.0, 5.0, 7.0, 9.0])
    predicted = np.array([2.5, 5.5, 6.0, 10.0])
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(actual, predicted)

    # Save outputs for submission.
    results = {
        "dataset": "Built-in scikit-learn Wine dataset",
        "split": {
            "strategy": "80/20 train-test split with stratification",
            "random_state": RANDOM_STATE,
            "training_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
        },
        "depth_comparison_cv_accuracy": depth_results,
        "shallow_tree_mean_cv_accuracy": round(float(shallow_scores.mean()), 4),
        "unrestricted_tree_mean_cv_accuracy": round(float(unrestricted_scores.mean()), 4),
        "grid_search": {
            "parameters": parameter_grid,
            "best_parameters": search.best_params_,
            "best_mean_cv_macro_f1": round(float(search.best_score_), 4),
        },
        "held_out_test": {
            "accuracy": round(float(accuracy), 4),
            "macro_f1": round(float(macro_f1), 4),
            "confusion_matrix": cm.tolist(),
            "class_names_order": class_names,
            "classification_report": report,
            "class_error_observation": class_error,
        },
        "regression_example": {
            "actual": actual.tolist(),
            "predicted": predicted.tolist(),
            "MAE": round(float(mae), 4),
            "MSE": round(float(mse), 4),
            "RMSE": round(float(rmse), 4),
            "R2": round(float(r2), 4),
        },
    }

    (OUTPUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    (OUTPUT_DIR / "confusion_matrix.txt").write_text(
        "Confusion matrix (rows = actual, columns = predicted)\n"
        f"Class order: {class_names}\n{cm}\n"
    )
    (OUTPUT_DIR / "selected_tree.txt").write_text(
        export_text(best_model.named_steps["tree"], feature_names=list(wine.feature_names))
    )

    print("\nWEEK 04 – EVALUATION AND DECISION TREE")
    print("Dataset: built-in scikit-learn Wine dataset")
    print("\nDepth comparison (5-fold stratified CV):")
    for item in depth_results:
        print(f"  depth={item['max_depth']}: mean accuracy={item['mean_accuracy']:.4f}")
    print("\nShallow tree mean CV accuracy:", round(float(shallow_scores.mean()), 4))
    print("Unrestricted tree mean CV accuracy:", round(float(unrestricted_scores.mean()), 4))
    print("\nBest grid-search parameters:", search.best_params_)
    print("Best development-fold macro F1:", round(float(search.best_score_), 4))
    print("\nHeld-out test accuracy:", round(float(accuracy), 4))
    print("Held-out test macro F1:", round(float(macro_f1), 4))
    print("\nConfusion matrix (rows=actual, columns=predicted):\n", cm)
    print("\nPer-class scores:\n", classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    ))
    print(class_error)
    print("\nRegression example:")
    print(f"  MAE={mae:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")
    print(f"\nSaved results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
