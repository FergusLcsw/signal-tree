"""Decision Tree classifier training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier, export_text


@dataclass
class TrainResult:
    model: DecisionTreeClassifier
    feature_names: list[str]
    train_metrics: dict
    test_metrics: dict
    cv_scores: list[float]
    feature_importances: dict[str, float]
    confusion: list[list[int]]
    tree_rules: str
    y_test: pd.Series
    y_pred: np.ndarray
    test_index: pd.DatetimeIndex


def train_decision_tree(
    X: pd.DataFrame,
    y: pd.Series,
    max_depth: int = 5,
    min_samples_leaf: int = 40,
    test_ratio: float = 0.25,
    random_state: int = 42,
) -> TrainResult:
    """
    Chronological train/test split + time-series CV on the train window.
    Decision trees do not need feature scaling.
    """
    split = int(len(X) * (1.0 - test_ratio))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
    )

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores: list[float] = []
    for train_idx, val_idx in tscv.split(X_train):
        fold = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=random_state,
        )
        fold.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        pred = fold.predict(X_train.iloc[val_idx])
        cv_scores.append(float(f1_score(y_train.iloc[val_idx], pred, average="macro")))

    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    labels = sorted(y.unique().tolist())
    train_metrics = {
        "accuracy": float(accuracy_score(y_train, train_pred)),
        "macro_f1": float(f1_score(y_train, train_pred, average="macro")),
        "n_samples": int(len(y_train)),
        "report": classification_report(y_train, train_pred, digits=3, zero_division=0),
    }
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "macro_f1": float(f1_score(y_test, test_pred, average="macro")),
        "n_samples": int(len(y_test)),
        "report": classification_report(y_test, test_pred, digits=3, zero_division=0),
    }

    importances = {
        name: float(score)
        for name, score in zip(X.columns, model.feature_importances_)
    }
    cm = confusion_matrix(y_test, test_pred, labels=labels).tolist()
    rules = export_text(model, feature_names=list(X.columns), max_depth=4)

    return TrainResult(
        model=model,
        feature_names=list(X.columns),
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        cv_scores=cv_scores,
        feature_importances=importances,
        confusion=cm,
        tree_rules=rules,
        y_test=y_test,
        y_pred=test_pred,
        test_index=X_test.index,
    )


def save_model(result: TrainResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": result.model,
            "feature_names": result.feature_names,
        },
        path,
    )
