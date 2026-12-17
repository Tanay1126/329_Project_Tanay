"""Stage 2: feature engineering, the cut-off and the label.

Expected values are worked out by hand from the rows in conftest.py.
"""
import numpy as np
import pandas as pd
import pytest

from src.features import ID_COLS, KEY, build_features, feature_columns, split_xy
from tests.conftest import write_tables
from src.load import load_all


# ---------- cut-off and which students are in scope ----------

def test_cutoff_is_half_the_course_length(features):
    assert features.loc[1, "cutoff_day"] == 100   # AAA: 200 days
    assert features.loc[6, "cutoff_day"] == 120   # GGG: 240 days


def test_students_gone_before_cutoff_are_dropped(features):
    assert 3 not in features.index                 # unregistered day 50 <= 100
    assert 4 in features.index                     # unregistered day 150 > 100
    assert sorted(features.index) == [1, 2, 4, 5, 6]


def test_one_row_per_student_per_course(features):
    df = features.reset_index()
    assert not df.duplicated(KEY).any()


# ---------- label ----------

def test_label_fail_and_withdrawn_are_at_risk(features):
    assert features["at_risk"].to_dict() == {1: 0, 2: 1, 4: 1, 5: 0, 6: 0}


def test_label_and_ids_are_not_features(features):
    cols = feature_columns(features.reset_index())
    for leaky in ID_COLS + ["date_unregistration", "final_result"]:
        assert leaky not in cols


# ---------- VLE engagement ----------

def test_clicks_after_cutoff_are_ignored(features):
    r = features.loc[1]
    assert r["vle_total_clicks"] == 60           # 10 + 20 + 30, not the 1000 on day 150
    assert r["vle_active_days"] == 3
    assert r["vle_clicks_per_active_day"] == 20


def test_click_on_the_cutoff_day_is_kept(features):
    assert features.loc[5, "vle_total_clicks"] == 7
    assert features.loc[5, "vle_days_since_last"] == 0


def test_vle_timing_features(features):
    r = features.loc[1]
    assert r["vle_pre_start_clicks"] == 10       # day -5
    assert r["vle_recent_clicks"] == 30          # only day 90 is within 28 days of day 100
    assert r["vle_first_day"] == -5
    assert r["vle_days_since_last"] == 10        # 100 - 90


def test_clicks_by_activity_type(features):
    r = features.loc[1]
    assert (r["vle_clicks_forumng"], r["vle_clicks_oucontent"], r["vle_clicks_quiz"]) == (20, 10, 30)
    assert r["vle_clicks_homepage"] == 0


def test_no_activity_is_filled_as_zero_activity(features):
    r = features.loc[4]
    assert r["vle_total_clicks"] == 0 and r["vle_active_days"] == 0
    assert r["vle_days_since_last"] == 130       # cut-off + 30 for "never active"
    assert r["vle_first_day"] == 100             # cut-off for "never active"


# ---------- assessments ----------

def test_assessment_features_for_engaged_student(features):
    r = features.loc[1]
    assert r["asmt_n_due"] == 2                  # TMA day 30 and CMA day 80; TMA day 150 and the exam are later
    assert r["asmt_n_submitted"] == 2
    assert r["asmt_n_missed"] == 0
    assert r["asmt_submit_rate"] == 1.0
    assert r["asmt_mean_score"] == 70
    assert r["asmt_min_score"] == 60
    assert r["asmt_weighted_score"] == pytest.approx((80 * 20 + 60 * 10) / 30)
    assert r["asmt_mean_days_late"] == 1         # (2 + 0) / 2
    assert r["asmt_n_fail"] == 0


def test_assessment_features_for_struggling_student(features):
    r = features.loc[2]
    assert (r["asmt_n_submitted"], r["asmt_n_missed"], r["asmt_submit_rate"]) == (1, 1, 0.5)
    assert r["asmt_mean_score"] == 30 and r["asmt_n_fail"] == 1
    assert r["asmt_mean_days_late"] == 10


def test_submission_after_cutoff_is_not_counted(features):
    r = features.loc[5]
    assert r["asmt_n_submitted"] == 0 and r["asmt_n_missed"] == 2
    assert r["asmt_mean_score"] == 0             # nothing submitted -> 0


def test_exam_is_never_used(raw_tables, tmp_path):
    """Changing the exam score must not change any feature."""
    base = build_features(load_all(write_tables(raw_tables, tmp_path / "a")))
    t = {k: v.copy() for k, v in raw_tables.items()}
    sa = t["studentAssessment.csv"]
    sa.loc[sa["id_assessment"] == 104, ["score", "date_submitted"]] = [0, 50]   # exam moved before cut-off
    changed = build_features(load_all(write_tables(t, tmp_path / "b")))
    pd.testing.assert_frame_equal(split_xy(base)[0], split_xy(changed)[0])


def test_no_future_data_leaks_into_features(raw_tables, tmp_path):
    """Leakage check: rewrite everything dated after the cut-off; features must not move."""
    base = build_features(load_all(write_tables(raw_tables, tmp_path / "a")))
    t = {k: v.copy() for k, v in raw_tables.items()}
    sv = t["studentVle.csv"]
    sv.loc[sv["date"] > 100, "sum_click"] *= 50
    extra = pd.DataFrame([("AAA", "2014J", 2, 1, 180, 500), ("AAA", "2014J", 4, 2, 170, 300)],
                         columns=sv.columns)
    t["studentVle.csv"] = pd.concat([sv, extra], ignore_index=True)
    sa = t["studentAssessment.csv"]
    sa.loc[sa["date_submitted"] > 100, "score"] = 0
    changed = build_features(load_all(write_tables(t, tmp_path / "b")))
    pd.testing.assert_frame_equal(split_xy(base)[0], split_xy(changed)[0])


# ---------- demographics ----------

def test_demographic_encoding(features):
    assert features.loc[1, "gender_m"] == 1 and features.loc[2, "gender_m"] == 0
    assert features.loc[4, "disability_y"] == 1
    assert features.loc[2, "highest_education"] == 0 and features.loc[5, "highest_education"] == 4
    assert features.loc[2, "age_band"] == 2 and features.loc[5, "age_band"] == 1
    assert features.loc[1, "region_East_Anglian_Region"] == 1


def test_imd_band_typo_and_missing_values(features):
    assert features.loc[2, "imd_band"] == 1      # raw label "10-20" (missing the %)
    assert features.loc[4, "imd_missing"] == 1
    assert not np.isnan(features.loc[4, "imd_band"])


# ---------- the matrix handed to the models ----------

def test_feature_matrix_is_numeric_and_complete(features):
    X, y, cols = split_xy(features.reset_index())
    assert X.shape == (5, len(cols))
    assert X.dtypes.eq(float).all()
    assert not X.isna().any().any()
    assert set(y.unique()) <= {0, 1}


# ---------- known bugs (see README "Known bugs and limitations") ----------

@pytest.mark.xfail(strict=True, reason="BUG-1: weight-0 assessments give asmt_weighted_score = 0 "
                                       "(all of module GGG before the cut-off)")
def test_weighted_score_when_all_weights_are_zero(features):
    r = features.loc[6]
    assert r["asmt_mean_score"] == 90
    assert r["asmt_weighted_score"] == 90        # currently 0: 0/0 -> NaN -> filled with 0
