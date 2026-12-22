from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import ImageSample
from .features import extract_color_texture_features, load_rgb_image


def build_feature_matrix(samples: List[ImageSample]) -> Tuple[np.ndarray, List[str]]:
    X = np.stack([extract_color_texture_features(load_rgb_image(s.path)) for s in samples], axis=0)
    y = [s.label for s in samples]
    return X, y


def train_knn_baseline(
    train_samples: List[ImageSample],
    n_neighbors: int = 3,
) -> Pipeline:
    """Train a standardized color+texture kNN baseline."""
    X_train, y_train = build_feature_matrix(train_samples)
    k = min(max(1, n_neighbors), len(train_samples))
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance")),
    ])
    model.fit(X_train, y_train)
    return model


def evaluate_knn_baseline(
    model: Pipeline,
    val_samples: List[ImageSample],
    classes: List[str],
) -> Dict[str, Any]:
    """Evaluate the kNN baseline and return accuracy, confusion matrix, and report."""
    X_val, y_val = build_feature_matrix(val_samples)
    preds = model.predict(X_val)
    acc = float(accuracy_score(y_val, preds))
    cm = confusion_matrix(y_val, preds, labels=classes).tolist()
    report = classification_report(y_val, preds, labels=classes, output_dict=True, zero_division=0)
    return {
        "model": "knn_color_texture",
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "num_val_samples": len(val_samples),
        "confusion_matrix": cm,
        "classification_report": report,
    }
