"""Model retrained each night by the console (demo of nightly retraining): the
Random Forest of the ML repository (same settings), retrained on the training
data of the deployed model (optional, SOC_SHADOW_BASE) and the days labelled so
far. Depending on SOC_MODE it replaces the deployed model (retrained) or runs
next to it without raising alerts (compare). It answers like the IDS API:
predict() and contributions() (TreeSHAP). In production, retraining goes
through the ML repository (challenger vs champion gate, then deployment)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .labels import day_labels


def random_forest(seed=42):
    """train.random_forest of params.yaml in mlops-project-2026."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1)),
    ])


def clean(X):
    return X.astype("float64").replace([np.inf, -np.inf], np.nan)


class LocalModel:
    """One retrained model, with the interface of the IDS API client."""

    def __init__(self, model, version):
        self.model = model
        self.version = version

    def proba(self, X):
        return self.model.predict_proba(clean(X))[:, list(self.model.classes_).index(1)]

    def predict(self, flows: pd.DataFrame, batch_size=None):
        p = self.proba(flows)
        return pd.DataFrame({"predicted_class": (p >= 0.5).astype(int), "attack_probability": p,
                             "model_version": self.version}, index=flows.index)

    def contributions(self, flows: pd.DataFrame, batch_size=None):
        """TreeSHAP of the attack probability, as /explain of the IDS API."""
        import shap  # only needed to explain

        X = self.model[:-1].transform(clean(flows))
        values = shap.TreeExplainer(self.model[-1])(X, check_additivity=False).values
        values = values[..., 1] if values.ndim == 3 else values
        return pd.DataFrame(values, index=flows.index, columns=list(flows.columns))


class Shadow:

    def __init__(self, base_dir=None, target="Label"):
        self.base_dir = Path(base_dir) if base_dir else None
        self.target = target
        self.current = None           # LocalModel trained last night
        self.versions = {}            # version -> LocalModel (to explain older days)
        self.trained_on = []
        self.retrains = 0

    @property
    def model(self):
        return self.current.model if self.current else None

    def reset(self):
        self.current, self.versions, self.trained_on, self.retrains = None, {}, [], 0

    def base(self, features):
        """Training data of the deployed model (UNSW: train.csv + val.csv)."""
        if self.base_dir is None:
            return None
        parts = [pd.read_csv(self.base_dir / f) for f in ("train.csv", "val.csv")
                 if (self.base_dir / f).exists()]
        if not parts:
            return None
        data = pd.concat(parts, ignore_index=True)
        return data[features], data[self.target].astype(int)

    def retrain(self, store, features):
        """Night: train on the base data and every labelled day."""
        days = store.labelled_days()
        frames, labels = [], []
        base = self.base(features)
        if base is not None:
            frames.append(base[0])
            labels.append(base[1])
        for day in days:
            window, y, _ = day_labels(store, day)
            frames.append(window[features])
            labels.append(pd.Series(y))
        if not frames:
            return
        X = clean(pd.concat(frames, ignore_index=True))
        y = pd.concat(labels, ignore_index=True)
        if y.nunique() < 2:
            return
        version = f"random_forest:retrained-{days[-1]}" if days else "random_forest:retrained"
        self.current = LocalModel(random_forest().fit(X, y), version)
        self.versions[version] = self.current
        self.trained_on = days
        self.retrains += 1

    def predict(self, X):
        """(class, attack probability) per flow, or None before the first night."""
        if self.current is None:
            return None
        p = self.current.proba(X)
        return (p >= 0.5).astype(int), p
