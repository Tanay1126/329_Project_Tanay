"""Run the full pipeline: features -> repeated 10-fold CV -> report -> demo model.

  python run.py                 # full run, 25 trials (slow: tens of minutes)
  python run.py --trials 2      # quick check
  python run.py --models "Naive Bayes" "Logistic Regression"
  python run.py --rebuild       # recompute features from the raw CSVs
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import config
from src.evaluate import run_cv, summarize
from src.features import build_features, split_xy
from src.load import load_all
from src.models import get_models
from src.report import format_summary, plot_feature_importance, plot_summary
from src.train import train_demo_model


def get_features(rebuild=False):
    if config.FEATURES_FILE.exists() and not rebuild:
        print(f"[1/4] Loading cached features from {config.FEATURES_FILE.relative_to(config.ROOT)}")
        return pd.read_parquet(config.FEATURES_FILE)
    print(f"[1/4] Building features from raw CSVs in {config.RAW_DIR} (about a minute)")
    t0 = time.time()
    df = build_features(load_all())
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.FEATURES_FILE, index=False)
    print(f"      done in {time.time() - t0:.0f}s")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=config.N_TRIALS)
    ap.add_argument("--models", nargs="*", default=None, help=f"subset of {list(get_models())}")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    df = get_features(args.rebuild)
    X, y, cols = split_xy(df)
    print(f"      {len(df):,} student-course rows, {len(cols)} features, "
          f"{y.mean():.1%} at risk (Fail/Withdrawn), cut-off = {config.CUTOFF_FRACTION:.0%} of course")

    print(f"[2/4] {config.N_FOLDS}-fold CV x {args.trials} trials, SMOTE on training folds only")
    # Overwrites one line per trial so long runs don't look frozen; the per-model summary line replaces it.
    show = lambda name, t, n: print(f"  {name:<20} trial {t + 1}/{n} ...", end="\r", flush=True)
    scores = run_cv(X, y, args.trials, args.models, progress=show)
    summary = summarize(scores)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    scores.to_csv(config.RESULTS_DIR / "cv_fold_scores.csv", index=False)
    summary.to_csv(config.RESULTS_DIR / "cv_summary.csv")
    table = format_summary(summary)
    (config.RESULTS_DIR / "cv_summary.txt").write_text(table + "\n", encoding="utf-8")
    plot_summary(summary, config.RESULTS_DIR / "cv_summary.png")
    print("[3/4] Results (mean ± std over trials)\n" + table)

    print("[4/4] Training the demo model (Random Forest, 80/20 split)")
    bundle = train_demo_model(df)
    rf = bundle["pipeline"].named_steps["clf"]
    plot_feature_importance(cols, np.asarray(rf.feature_importances_), config.RESULTS_DIR / "feature_importance.png")
    print(f"      held-out ROC-AUC {bundle['report']['auc']:.3f}; saved models/demo_model.joblib")
    print(f"      outputs in {config.RESULTS_DIR.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
