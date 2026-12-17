"""The five classifiers, each wrapped as: scale -> SMOTE -> model.

SMOTE sits inside an imblearn Pipeline, so during cross-validation it is fitted
on the training folds only. The test fold is never oversampled.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .config import RANDOM_STATE


def _make(clf, seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("smote", SMOTE(random_state=seed)),
        ("clf", clf),
    ])


def get_models(seed=RANDOM_STATE):
    return {
        "Logistic Regression": _make(LogisticRegression(max_iter=2000, random_state=seed), seed),
        "Naive Bayes": _make(GaussianNB(), seed),
        # Linear SVM: an RBF SVC would need hours for 250 fits on ~25k rows.
        # ROC-AUC uses its decision_function score.
        "Linear SVM": _make(LinearSVC(C=1.0, max_iter=5000, random_state=seed), seed),
        "Random Forest": _make(RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                      n_jobs=1, random_state=seed), seed),
        "XGBoost": _make(XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08,
                                       subsample=0.9, colsample_bytree=0.8, eval_metric="logloss",
                                       n_jobs=1, random_state=seed), seed),
    }
