"""Acceptance tests on the real OULAD data and the recorded results.

These are skipped automatically when the data is not present.
  * features.parquet is built by `python run.py` (or `python run.py --rebuild`)
  * the raw-rebuild test needs the 7 CSVs in data/raw/ (or OULAD_DATA_DIR)
"""
import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import KEY, build_features, split_xy
from src.load import FILES, load_all
from src.models import get_models

pytestmark = pytest.mark.slow

needs_features = pytest.mark.skipif(not config.FEATURES_FILE.exists(), reason="run `python run.py` first")
needs_results = pytest.mark.skipif(not (config.RESULTS_DIR / "cv_summary.csv").exists(), reason="no results yet")
needs_raw = pytest.mark.skipif(not all((config.RAW_DIR / f).exists() for f in FILES.values()),
                               reason="raw OULAD CSVs not in data/raw/ (or OULAD_DATA_DIR)")


@pytest.fixture(scope="module")
def real():
    return pd.read_parquet(config.FEATURES_FILE)


@needs_features
def test_dataset_size_and_class_balance(real):
    X, y, cols = split_xy(real)
    assert X.shape == (24_601, 46)
    assert y.mean() == pytest.approx(0.375, abs=0.001)


@needs_features
def test_real_features_are_clean(real):
    X, _, _ = split_xy(real)
    assert not X.isna().any().any()
    assert not real.duplicated(KEY).any()
    assert real["cutoff_day"].between(117, 135).all()
    assert (real["vle_days_since_last"] >= 0).all()


@needs_features
def test_cutoff_respected_on_real_data(real):
    assert (real["vle_first_day"] <= real["cutoff_day"]).all()
    assert (real["asmt_n_submitted"] <= real["asmt_n_due"] + real["asmt_n_banked"]).all()


@needs_raw
@needs_features
def test_features_rebuild_identically_from_raw_csvs(real):
    rebuilt = build_features(load_all(config.RAW_DIR))
    a = rebuilt.sort_values(KEY).reset_index(drop=True)
    b = real.sort_values(KEY).reset_index(drop=True)
    np.testing.assert_allclose(split_xy(a)[0].to_numpy(), split_xy(b)[0].to_numpy())
    assert (a["at_risk"].to_numpy() == b["at_risk"].to_numpy()).all()


@needs_features
def test_random_forest_reproduces_heldout_auc(real, tmp_path, monkeypatch):
    """Retrain the demo Random Forest (80/20 split); the recorded held-out ROC-AUC was 0.898."""
    import src.train as train
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    b = train.train_demo_model(real)
    assert b["report"]["auc"] == pytest.approx(0.898, abs=0.01)


def _skip_if_quick_run():
    folds = pd.read_csv(config.RESULTS_DIR / "cv_fold_scores.csv")
    n = folds["trial"].nunique()
    if n < config.N_TRIALS:
        pytest.skip(f"quick run ({n} trial): `python run.py` for the full {config.N_TRIALS} trials")
    return folds


@needs_results
def test_recorded_cv_covers_25_trials_x_10_folds_x_5_models():
    folds = _skip_if_quick_run()
    assert set(folds["model"]) == set(get_models())
    assert folds.groupby("model").size().eq(25 * 10).all()


@needs_results
def test_recorded_results_meet_success_criteria():
    s = pd.read_csv(config.RESULTS_DIR / "cv_summary.csv", index_col="model")
    assert set(s.index) == set(get_models())
    assert (s["roc_auc_mean"] > 0.80).all()                # every model far above chance (0.5)
    assert (s["f1_mean"] > 0.375 * 2 / 1.375).all()        # beats "flag everyone" F1 (~0.545)
    assert s["f1_mean"].idxmax() == "Random Forest"
    assert set(s["roc_auc_mean"].nlargest(2).index) == {"Random Forest", "XGBoost"}


@needs_results
def test_recorded_results_are_stable_across_trials():
    _skip_if_quick_run()
    s = pd.read_csv(config.RESULTS_DIR / "cv_summary.csv", index_col="model")
    assert (s.filter(like="_std") < 0.01).all().all()      # stable across the 25 shuffles


def test_shipped_demo_model_loads():
    path = config.MODELS_DIR / "demo_model.joblib"
    if not path.exists():
        pytest.skip("no saved demo model")
    b = joblib.load(path)
    assert b["model_name"] == "Random Forest"
