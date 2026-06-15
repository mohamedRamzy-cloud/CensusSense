

import pickle
import numpy as np
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


BEST_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.01,
    "num_leaves": 50,
    "max_depth": 7,
    "subsample": 0.9,
    "colsample_bytree": 0.6,
    "min_child_samples": 100,
    "reg_alpha": 0.01,
    "reg_lambda": 0.01,
    "random_state": 42,
    "verbose": -1,
}


def train(X_train, y_train, params: dict = BEST_PARAMS) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    print("✅ Model trained successfully.")
    return model


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)

    print("Classification Report:\n", report)
    print(f"ROC-AUC Score: {roc:.4f}")

    return {"report": report, "confusion_matrix": cm, "roc_auc": roc}


def save_model(model, path: str = "models/lgbm_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"✅ Model saved to {path}")


def load_model(path: str = "models/lgbm_model.pkl") -> lgb.LGBMClassifier:
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model
