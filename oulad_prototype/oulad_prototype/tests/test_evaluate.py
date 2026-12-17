"""Stage 4: repeated stratified 10-fold CV and the mean/std summary."""
import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src.evaluate import METRICS, run_cv, summarize


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    monkeypatch.setattr(ev, "N_JOBS", 1)


def test_metrics_are_the_four_required():
    assert set(METRICS) == {"precision", "recall", "f1", "roc_auc"}


def test_run_cv_gives_trials_x_folds_rows(toy_xy):
    X, y = toy_xy
    scores = run_cv(X, y, n_trials=2, models=["Logistic Regression", "Naive Bayes"], log=lambda *_: None)
    assert len(scores) == 2 * 2 * 10
    assert set(scores.columns) == {"model", "trial", "fold", *METRICS}
    assert scores.groupby(["model", "trial"]).size().eq(10).all()
    assert scores[list(METRICS)].apply(lambda s: s.between(0, 1)).all().all()


def test_each_trial_uses_a_different_shuffle(toy_xy):
    X, y = toy_xy
    s = run_cv(X, y, n_trials=2, models=["Logistic Regression"], log=lambda *_: None)
    t0 = s[s.trial == 0]["f1"].to_numpy()
    t1 = s[s.trial == 1]["f1"].to_numpy()
    assert not np.allclose(t0, t1)


def test_run_cv_is_reproducible(toy_xy):
    X, y = toy_xy
    a = run_cv(X, y, 1, ["Naive Bayes"], log=lambda *_: None)
    b = run_cv(X, y, 1, ["Naive Bayes"], log=lambda *_: None)
    pd.testing.assert_frame_equal(a, b)


def test_summary_is_mean_and_std_of_trial_averages():
    rows = []
    for trial, base in enumerate([0.6, 0.8]):           # trial averages: 0.65 and 0.85
        for fold in range(10):
            v = base + (0.1 if fold % 2 else 0.0)
            rows.append({"model": "M", "trial": trial, "fold": fold, **{m: v for m in METRICS}})
    s = summarize(pd.DataFrame(rows))
    assert s.loc["M", "f1_mean"] == pytest.approx(0.75)
    assert s.loc["M", "f1_std"] == pytest.approx(np.std([0.65, 0.85], ddof=1))


def test_summary_sorted_by_roc_auc():
    rows = [{"model": m, "trial": t, "fold": 0, **{k: v for k in METRICS}}
            for m, v in [("weak", 0.6), ("strong", 0.9)] for t in range(2)]
    assert list(summarize(pd.DataFrame(rows)).index) == ["strong", "weak"]
