"""10-fold stratified CV, repeated over N independent shuffles (trials)."""
import time

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from .config import N_FOLDS, N_JOBS, RANDOM_STATE
from .models import get_models

METRICS = {"precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}


def run_cv(X, y, n_trials, models=None, log=print, progress=None):
    """progress(name, trial, n_trials) is called before each trial, e.g. to show a live counter."""
    models = models or list(get_models())
    rows = []
    for name in models:
        t0 = time.time()
        for trial in range(n_trials):
            if progress:
                progress(name, trial, n_trials)
            seed = RANDOM_STATE + trial
            pipe = get_models(seed)[name]
            cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            res = cross_validate(pipe, X, y, cv=cv, scoring=METRICS, n_jobs=N_JOBS)
            for fold in range(N_FOLDS):
                rows.append({"model": name, "trial": trial, "fold": fold,
                             **{m: res[f"test_{m}"][fold] for m in METRICS}})
        log(f"  {name:<20} {n_trials} trials x {N_FOLDS} folds in {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


def summarize(scores):
    """Mean and std over trials. Each trial's score is the mean of its 10 folds."""
    per_trial = scores.groupby(["model", "trial"])[list(METRICS)].mean()
    summary = per_trial.groupby("model").agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return summary.sort_values("roc_auc_mean", ascending=False)
