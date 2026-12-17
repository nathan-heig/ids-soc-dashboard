"""Model retrained each night by the console (demo of nightly retraining): the
Random Forest of the ML repository (same settings), or another model of the ML
repository (SOC_SHADOW_MODEL, e.g. semi_autoencoder), retrained on the training
data of the deployed model (optional, SOC_SHADOW_BASE) and the days labelled so
far. Depending on SOC_MODE it replaces the deployed model (retrained) or runs
next to it without raising alerts (compare). It answers like the IDS API:
predict() and contributions() (TreeSHAP for the forest, the method of the model
otherwise). In production, retraining goes through the ML repository
(challenger vs champion gate, then deployment)."""

import sys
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


# Attribution method of each model (explain() in src/models/<name>.py of the ML repository)
METHODS = {"random_forest": "TreeSHAP", "logistic_regression": "linear SHAP",
           "autoencoder": "Integrated Gradients", "semi_autoencoder": "Integrated Gradients"}


def ml_models(ml_dir):
    """The models package of the ML repository (src/models), and its params.yaml."""
    import yaml

    src = str(Path(ml_dir).resolve() / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import models

    return models, yaml.safe_load((Path(ml_dir) / "params.yaml").read_text())


class LocalModel:
    """One retrained model, with the interface of the IDS API client."""

    def __init__(self, model, version, name="random_forest", ml=None):
        self.model = model
        self.version = version
        self.name = name
        self.ml = ml                  # models package of the ML repository (None: the forest)
        self.method = METHODS.get(name, "SHAP")

    def proba(self, X):
        """Attack score in [0, 1], alert from 0.5: the probability of the forest; for a
        model with a threshold (autoencoders), error / (error + threshold)."""
        X = clean(X)
        if self.ml is None:
            return self.model.predict_proba(X)[:, list(self.model.classes_).index(1)]
        score = self.ml.attack_score(self.model, X)
        threshold = getattr(self.model, "threshold_", None)
        if threshold is None:
            return score
        return score / (score + threshold)

    def predict(self, flows: pd.DataFrame, batch_size=None):
        p = self.proba(flows)
        return pd.DataFrame({"predicted_class": (p >= 0.5).astype(int), "attack_probability": p,
                             "model_version": self.version}, index=flows.index)

    def contributions(self, flows: pd.DataFrame, batch_size=None):
        """TreeSHAP of the attack probability, as /explain of the IDS API."""
        if self.ml is not None:
            return self.ml.explain(self.name, self.model, clean(flows))
        import shap  # only needed to explain

        X = self.model[:-1].transform(clean(flows))
        values = shap.TreeExplainer(self.model[-1])(X, check_additivity=False).values
        values = values[..., 1] if values.ndim == 3 else values
        return pd.DataFrame(values, index=flows.index, columns=list(flows.columns))


class Shadow:

    def __init__(self, base_dir=None, target="Label", model="random_forest", ml_dir=None):
        self.base_dir = Path(base_dir) if base_dir else None
        self.target = target
        self.model_name = model
        self.ml_dir = ml_dir
        self.current = None           # LocalModel trained last night
        self.versions = {}            # version -> LocalModel (to explain older days)
        self.trained_on = []
        self.retrains = 0

    @property
    def model(self):
        return self.current.model if self.current else None

    @property
    def display_name(self):
        if self.model_name == "random_forest":
            return "Random Forest"
        return ml_models(self.ml_dir)[0].display_name(self.model_name)

    def build(self, seed=42):
        """Untrained model: the forest, or a model of the ML repository with its settings."""
        if self.model_name == "random_forest":
            return random_forest(seed), None
        models, params = ml_models(self.ml_dir)
        return models.build_model(self.model_name, params["train"], seed), models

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
        version = (f"{self.model_name}:retrained-{days[-1]}" if days
                   else f"{self.model_name}:retrained")
        model, ml = self.build()
        self.current = LocalModel(model.fit(X, y), version, self.model_name, ml)
        self.versions[version] = self.current
        self.trained_on = days
        self.retrains += 1

    def predict(self, X):
        """(class, attack probability) per flow, or None before the first night."""
        if self.current is None:
            return None
        p = self.current.proba(X)
        return (p >= 0.5).astype(int), p
