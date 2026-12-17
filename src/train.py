"""Fit one model on an 80% split and save it for the demo."""
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from .config import MODELS_DIR, RANDOM_STATE
from .features import KEY, split_xy
from .models import get_models


def train_demo_model(df, model_name="Random Forest"):
    X, y, cols = split_xy(df)
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    pipe = get_models()[model_name]
    pipe.fit(X.loc[idx_tr], y.loc[idx_tr])

    proba = pipe.predict_proba(X.loc[idx_te])[:, 1]
    pred = (proba >= 0.5).astype(int)
    report = {
        "auc": roc_auc_score(y.loc[idx_te], proba),
        "confusion": confusion_matrix(y.loc[idx_te], pred),
        "text": classification_report(y.loc[idx_te], pred, target_names=["not at risk", "at risk"], digits=3),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": model_name, "pipeline": pipe, "columns": cols,
        "test_keys": df.loc[idx_te, KEY].reset_index(drop=True),
        "not_at_risk_medians": X.loc[idx_tr][y.loc[idx_tr] == 0].median(),
        "report": report,
    }
    joblib.dump(bundle, MODELS_DIR / "demo_model.joblib")
    return bundle
