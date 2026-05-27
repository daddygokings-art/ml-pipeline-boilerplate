import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, List, Optional
from dataclasses import dataclass, field
import json


@dataclass
class MLConfig:
    test_size: float = 0.2
    random_state: int = 42
    model_type: str = "random_forest"
    model_params: Dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 100,
        "max_depth": 10,
        "n_jobs": -1,
    })
    target_col: str = "target"
    feature_cols: Optional[List[str]] = None
    scale_features: bool = True
    cv_folds: int = 5


class DataPreprocessor:
    def __init__(self, config: MLConfig):
        self.config = config
        self.scaler = None
        self._fitted = False

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.config.scale_features:
            self._fitted = True
            return X

        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
            X_scaled = X.copy()
            X_scaled[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
            self._fitted = True
            return X_scaled
        self._fitted = True
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Preprocessor not fitted yet")
        if not self.config.scale_features or self.scaler is None:
            return X
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            X_scaled = X.copy()
            X_scaled[numeric_cols] = self.scaler.transform(X[numeric_cols])
            return X_scaled
        return X


class ModelFactory:
    _models = {}

    @classmethod
    def register(cls, name: str):
        def decorator(model_cls):
            cls._models[name] = model_cls
            return model_cls
        return decorator

    @classmethod
    def create(cls, config: MLConfig):
        if config.model_type not in cls._models:
            raise ValueError(f"Unknown model '{config.model_type}'. Available: {list(cls._models.keys())}")
        return cls._models[config.model_type](**config.model_params)


@ModelFactory.register("random_forest")
class _RandomForest:
    def __init__(self, **params):
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(**params)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importances(self):
        return self.model.feature_importances_


@ModelFactory.register("logistic_regression")
class _LogisticRegression:
    def __init__(self, **params):
        from sklearn.linear_model import LogisticRegression
        params.setdefault("max_iter", 1000)
        self.model = LogisticRegression(**params)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importances(self):
        return np.abs(self.model.coef_[0])


@ModelFactory.register("gradient_boosting")
class _GradientBoosting:
    def __init__(self, **params):
        from sklearn.ensemble import GradientBoostingClassifier
        self.model = GradientBoostingClassifier(**params)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importances(self):
        return self.model.feature_importances_


@ModelFactory.register("svm")
class _SVM:
    def __init__(self, **params):
        from sklearn.svm import SVC
        params.setdefault("probability", True)
        self.model = SVC(**params)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importances(self):
        return np.zeros(self.model.coef_.shape[1]) if hasattr(self.model, "coef_") else None


class MLPipeline:
    def __init__(self, config: Optional[MLConfig] = None):
        self.config = config or MLConfig()
        self.preprocessor = DataPreprocessor(self.config)
        self.model = None
        self.metrics: Dict[str, float] = {}
        self._is_classification = True

    def _split_data(self, df: pd.DataFrame) -> Tuple:
        from sklearn.model_selection import train_test_split
        y = df[self.config.target_col]
        feature_cols = self.config.feature_cols or [c for c in df.columns if c != self.config.target_col]
        X = df[feature_cols]
        self.feature_names = feature_cols
        return train_test_split(X, y, test_size=self.config.test_size, random_state=self.config.random_state)

    def train(self, df: pd.DataFrame) -> "MLPipeline":
        X_train, X_test, y_train, y_test = self._split_data(df)

        X_train_scaled = self.preprocessor.fit_transform(X_train)
        X_test_scaled = self.preprocessor.transform(X_test)

        self.model = ModelFactory.create(self.config)
        self.model.fit(X_train_scaled, y_train)

        self._evaluate(X_test_scaled, y_test)
        return self

    def _evaluate(self, X_test: pd.DataFrame, y_test: pd.Series):
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
        y_pred = self.model.predict(X_test)
        self.metrics["accuracy"] = accuracy_score(y_test, y_pred)
        self.metrics["precision"] = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        self.metrics["recall"] = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        self.metrics["f1_score"] = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        try:
            y_proba = self.model.predict_proba(X_test)
            if y_proba.shape[1] == 2:
                self.metrics["roc_auc"] = roc_auc_score(y_test, y_proba[:, 1])
        except Exception:
            self.metrics["roc_auc"] = None
        self.metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            if importances is not None:
                feat_imp = sorted(zip(self.feature_names, importances), key=lambda x: x[1], reverse=True)
                self.metrics["feature_importances"] = {name: float(imp) for name, imp in feat_imp}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Pipeline not trained yet")
        return self.model.predict(self.preprocessor.transform(X))

    def cross_validate(self, df: pd.DataFrame) -> Dict[str, float]:
        from sklearn.model_selection import cross_val_score
        y = df[self.config.target_col]
        feature_cols = self.config.feature_cols or [c for c in df.columns if c != self.config.target_col]
        X = df[feature_cols]
        X_scaled = self.preprocessor.fit_transform(X)
        model = ModelFactory.create(self.config)
        scores = cross_val_score(model.model, X_scaled, y, cv=self.config.cv_folds, scoring="accuracy")
        return {
            "cv_mean": float(scores.mean()),
            "cv_std": float(scores.std()),
            "cv_scores": scores.tolist(),
        }

    def report(self) -> str:
        lines = ["=" * 50, "ML Pipeline Report", "=" * 50]
        lines.append(f"Model: {self.config.model_type}")
        lines.append(f"Test size: {self.config.test_size}")
        lines.append(f"Features: {len(self.feature_names)}")
        lines.append("-" * 50)
        for k, v in self.metrics.items():
            if k == "confusion_matrix":
                lines.append(f"\nConfusion Matrix:\n{np.array(v)}")
            elif k == "feature_importances":
                lines.append("\nTop 5 Feature Importances:")
                for name, imp in list(v.items())[:5]:
                    lines.append(f"  {name}: {imp:.4f}")
            else:
                lines.append(f"{k}: {v}")
        return "\n".join(lines)

    def save_model(self, path: str):
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"config": self.config, "model": self.model, "preprocessor": self.preprocessor, "metrics": self.metrics, "feature_names": self.feature_names}, f)

    @classmethod
    def load_model(cls, path: str) -> "MLPipeline":
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        pipeline = cls(data["config"])
        pipeline.model = data["model"]
        pipeline.preprocessor = data["preprocessor"]
        pipeline.metrics = data["metrics"]
        pipeline.feature_names = data["feature_names"]
        return pipeline


if __name__ == "__main__":
    from sklearn.datasets import load_iris

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target

    config = MLConfig(model_type="random_forest", target_col="target")
    pipeline = MLPipeline(config)
    pipeline.train(df)

    print(pipeline.report())
    print(pipeline.cross_validate(df))
