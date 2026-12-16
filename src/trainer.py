import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dataset import DatasetLoader

METRICS = ["Accuracy", "Precision", "Recall", "F1"]


class ModelTrainer:
    """Builds, tunes and evaluates SVM, Random Forest and KNN classifiers."""

    def __init__(self, seed=42):
        self.seed = seed

    def default_models(self):
        return {
            "SVM": Pipeline([("scaler", StandardScaler()),
                             ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                                         class_weight="balanced", random_state=self.seed))]),
            "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    random_state=self.seed, n_jobs=-1),
            "KNN": Pipeline([("scaler", StandardScaler()),
                             ("clf", KNeighborsClassifier(n_neighbors=5))]),
        }

    @staticmethod
    def param_grids():
        return {
            "SVM": {"clf__C": [1, 10, 100, 1000], "clf__gamma": ["scale", 0.01, 0.001]},
            "Random Forest": {"n_estimators": [300, 500], "max_depth": [None, 20]},
            "KNN": {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]},
        }

    def tune(self, X_train, y_train):
        """Grid search (3-fold CV, macro-F1) on the training data only."""
        best = {}
        for name, model in self.default_models().items():
            search = GridSearchCV(model, self.param_grids()[name], cv=3,
                                  scoring="f1_macro", n_jobs=-1)
            search.fit(X_train, y_train)
            best[name] = search.best_estimator_
            print(f"{name:14s} best params: {search.best_params_}  CV F1: {search.best_score_:.3f}")
        return best

    def compare_feature_sets(self, groups, y, train_idx, val_idx, combos):
        """Validation macro-F1 of each model for each combination of feature groups."""
        rows = {}
        for cname, names in combos.items():
            X = np.hstack([groups[n] for n in names])
            scores = {}
            for mname, model in self.default_models().items():
                model.fit(X[train_idx], y[train_idx])
                scores[mname] = f1_score(y[val_idx], model.predict(X[val_idx]), average="macro")
            scores["Mean"] = float(np.mean(list(scores.values())))
            rows[cname] = scores
        return pd.DataFrame(rows).T.round(4)

    @staticmethod
    def metrics(y_true, y_pred):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
        return {"Accuracy": accuracy_score(y_true, y_pred), "Precision": p, "Recall": r, "F1": f}

    @staticmethod
    def _with_seed(model, seed):
        keys = [k for k in model.get_params() if k.endswith("random_state")]
        return clone(model).set_params(**{k: seed for k in keys})

    def multi_run(self, X, y, templates, seeds=(1, 2, 3, 4, 5)):
        """Re-split with each seed, retrain, evaluate on that seed's test set."""
        rows = []
        for seed in seeds:
            tr, va, te = DatasetLoader.split_indices(y, seed)
            for name, template in templates.items():
                model = self._with_seed(template, seed).fit(X[tr], y[tr])
                row = self.metrics(y[te], model.predict(X[te]))
                row.update(Run=seed, Model=name)
                rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def summarize(runs):
        """Table of 'mean ± std' strings per model."""
        agg = runs.groupby("Model")[METRICS].agg(["mean", "std"])
        return pd.DataFrame({m: agg[m]["mean"].round(3).astype(str) + " ± " +
                                agg[m]["std"].round(3).astype(str) for m in METRICS})
