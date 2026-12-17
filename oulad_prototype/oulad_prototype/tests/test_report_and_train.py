"""Stages 5 and 6: the results table and charts, and the saved demo model."""
import joblib
import numpy as np
import pandas as pd
import pytest

import src.train as train
from src.evaluate import METRICS, summarize
from src.features import KEY
from src.report import format_summary, plot_feature_importance, plot_summary


@pytest.fixture
def summary():
    rows = [{"model": m, "trial": t, "fold": f, **{k: base + 0.01 * t for k in METRICS}}
            for m, base in [("Logistic Regression", 0.7), ("Random Forest", 0.8)]
            for t in range(2) for f in range(10)]
    return summarize(pd.DataFrame(rows))


def test_summary_table_lists_every_model_and_metric(summary):
    lines = format_summary(summary).splitlines()
    assert len(lines) == 1 + len(summary)
    assert all(m in lines[0] for m in METRICS)
    assert lines[1].startswith("Random Forest") and "0.805 ± 0.007" in lines[1]


@pytest.mark.xfail(strict=True, reason="BUG-2: row cells are 19 characters wide, header cells 18")
def test_summary_table_columns_line_up(summary):
    lines = format_summary(summary).splitlines()
    assert len({len(line) for line in lines}) == 1


def test_charts_are_written(summary, tmp_path):
    plot_summary(summary, tmp_path / "summary.png")
    plot_feature_importance(["a", "b", "c"], np.array([0.2, 0.5, 0.3]), tmp_path / "fi.png", top=2)
    assert (tmp_path / "summary.png").stat().st_size > 0
    assert (tmp_path / "fi.png").stat().st_size > 0


@pytest.fixture
def toy_df(toy_xy):
    """toy_xy shaped like the features table: id columns, label, then numeric features."""
    X, y = toy_xy
    ids = pd.DataFrame({"code_module": "AAA", "code_presentation": "2014J", "id_student": range(len(X)),
                        "final_result": np.where(y == 1, "Fail", "Pass"), "at_risk": y,
                        "cutoff_day": 100, "module_presentation_length": 200})
    return pd.concat([ids, X], axis=1)


@pytest.fixture
def bundle(toy_df, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    return train.train_demo_model(toy_df)


def test_demo_model_is_saved_and_reloads(bundle, tmp_path):
    saved = joblib.load(tmp_path / "demo_model.joblib")
    assert saved["model_name"] == "Random Forest"
    assert saved["columns"] == [f"f{i}" for i in range(12)]


def test_demo_test_set_is_a_held_out_20_percent(bundle, toy_df):
    keys = bundle["test_keys"]
    assert list(keys.columns) == KEY
    assert len(keys) == 80                                   # 20% of 400
    assert bundle["report"]["confusion"].sum() == 80
    assert bundle["report"]["auc"] > 0.75


def test_demo_medians_come_from_passing_training_students(bundle, toy_df):
    test_ids = set(bundle["test_keys"]["id_student"])
    train_pass = toy_df[~toy_df["id_student"].isin(test_ids) & (toy_df["at_risk"] == 0)]
    pd.testing.assert_series_equal(bundle["not_at_risk_medians"],
                                   train_pass[bundle["columns"]].astype(float).median(), check_names=False)
