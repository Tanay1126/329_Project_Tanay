"""Stage 3: the five model pipelines and SMOTE placement."""
import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.models import get_models

EXPECTED = {"Logistic Regression", "Naive Bayes", "Linear SVM", "Random Forest", "XGBoost"}


def test_all_five_required_classifiers_exist():
    assert set(get_models()) == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_pipeline_order_is_scale_smote_classifier(name):
    pipe = get_models()[name]
    assert isinstance(pipe, Pipeline)
    assert [s for s, _ in pipe.steps] == ["scale", "smote", "clf"]
    assert isinstance(pipe.named_steps["smote"], SMOTE)


def test_seed_is_passed_to_smote_and_classifier():
    pipe = get_models(seed=7)["Random Forest"]
    assert pipe.named_steps["smote"].random_state == 7
    assert pipe.named_steps["clf"].random_state == 7


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_model_learns_a_toy_problem(name, toy_xy):
    X, y = toy_xy
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    pipe = get_models()[name].fit(Xtr, ytr)
    score = (pipe.decision_function(Xte) if name == "Linear SVM" else pipe.predict_proba(Xte)[:, 1])
    assert roc_auc_score(yte, score) > 0.75
    assert set(np.unique(pipe.predict(Xte))) <= {0, 1}


@pytest.fixture
def smote_calls(monkeypatch):
    """Record the size and class balance of every batch SMOTE resamples."""
    calls = []
    original = SMOTE.fit_resample

    def spy(self, X, y, **kw):
        Xr, yr = original(self, X, y, **kw)
        calls.append({"n_in": len(X), "n_out": len(Xr), "pos_in": int(np.sum(y)), "pos_out": int(np.sum(yr))})
        return Xr, yr

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    return calls


def test_smote_runs_on_training_folds_only(smote_calls, toy_xy):
    """In 10-fold CV, SMOTE must be fitted 10 times, each time on 9/10 of the data, never on a test fold."""
    X, y = toy_xy
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
    train_sizes = [len(tr) for tr, _ in cv.split(X, y)]
    test_sizes = {len(te) for _, te in cv.split(X, y)}
    cross_validate(get_models()["Logistic Regression"], X, y, cv=cv, scoring="f1", n_jobs=1)
    assert [c["n_in"] for c in smote_calls] == train_sizes
    assert not test_sizes & {c["n_in"] for c in smote_calls}


def test_smote_balances_the_training_data(smote_calls, toy_xy):
    X, y = toy_xy
    get_models()["Naive Bayes"].fit(X, y)
    (c,) = smote_calls
    assert c["pos_in"] < c["n_in"] / 2                  # imbalanced going in
    assert c["pos_out"] * 2 == c["n_out"]               # 50/50 coming out
    assert c["n_out"] > c["n_in"]                       # only synthetic minority rows added


def test_smote_is_skipped_at_prediction_time(smote_calls, toy_xy):
    X, y = toy_xy
    pipe = get_models()["Logistic Regression"].fit(X, y)
    smote_calls.clear()
    proba = pipe.predict_proba(X)
    assert smote_calls == []
    assert len(proba) == len(X)                         # one prediction per real student, none synthetic
