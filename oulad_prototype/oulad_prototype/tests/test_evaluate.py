"""Shared fixtures.

The synthetic OULAD fixture is a handful of hand-written rows in the same
7-table layout as the Kaggle CSVs. Every expected number in the feature tests
can be worked out by hand from the rows below, so a failing test points at one
exact rule (cut-off, label, fill value...).

Course AAA 2014J: length 200 -> cut-off day 100
Course GGG 2014J: length 240 -> cut-off day 120 (only a weight-0 assessment before the cut-off)

Students (all in AAA 2014J unless noted)
  1  Pass         engaged; 2 assessments before the cut-off, 1 after; clicks after the cut-off
  2  Fail         barely engaged; 1 late assessment; missed the other
  3  Withdrawn    unregistered on day 50 (before the cut-off)  -> must be dropped
  4  Withdrawn    unregistered on day 150 (after the cut-off)  -> kept, at risk, no activity
  5  Distinction  submitted only after the cut-off; one click exactly on the cut-off day
  6  Pass         GGG 2014J, one weight-0 CMA scored 90
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.load import load_all  # noqa: E402

A, P = "AAA", "2014J"
G = "GGG"


def _tables():
    courses = pd.DataFrame({
        "code_module": [A, G], "code_presentation": [P, P],
        "module_presentation_length": [200, 240],
    })
    demo = dict(gender="F", region="Scotland", highest_education="A Level or Equivalent",
                imd_band="50-60%", age_band="0-35", num_of_prev_attempts=0, studied_credits=60,
                disability="N")
    info = pd.DataFrame([
        {**demo, "code_module": A, "code_presentation": P, "id_student": 1, "final_result": "Pass",
         "gender": "M", "region": "East Anglian Region"},
        {**demo, "code_module": A, "code_presentation": P, "id_student": 2, "final_result": "Fail",
         "imd_band": "10-20", "highest_education": "No Formal quals", "age_band": "55<="},
        {**demo, "code_module": A, "code_presentation": P, "id_student": 3, "final_result": "Withdrawn"},
        {**demo, "code_module": A, "code_presentation": P, "id_student": 4, "final_result": "Withdrawn",
         "imd_band": np.nan, "disability": "Y"},
        {**demo, "code_module": A, "code_presentation": P, "id_student": 5, "final_result": "Distinction",
         "highest_education": "Post Graduate Qualification", "age_band": "35-55"},
        {**demo, "code_module": G, "code_presentation": P, "id_student": 6, "final_result": "Pass"},
    ])
    registration = pd.DataFrame({
        "code_module": [A, A, A, A, A, G], "code_presentation": [P] * 6,
        "id_student": [1, 2, 3, 4, 5, 6],
        "date_registration": [-20, -10, -5, np.nan, -30, -15],
        "date_unregistration": [np.nan, np.nan, 50, 150, np.nan, np.nan],
    })
    assessments = pd.DataFrame({
        "code_module": [A, A, A, A, G, G], "code_presentation": [P] * 6,
        "id_assessment": [101, 102, 103, 104, 201, 202],
        "assessment_type": ["TMA", "CMA", "TMA", "Exam", "CMA", "Exam"],
        "date": [30, 80, 150, np.nan, 50, np.nan],
        "weight": [20, 10, 30, 100, 0, 100],
    })
    student_assessment = pd.DataFrame([
        # student 1: on time (2 days late) 80, on time 60, after the cut-off 100, exam 90
        (101, 1, 32, 0, 80), (102, 1, 80, 0, 60), (103, 1, 150, 0, 100), (104, 1, 230, 0, 90),
        # student 2: 10 days late, failed (<40)
        (101, 2, 40, 0, 30),
        # student 3 (dropped anyway)
        (101, 3, 30, 0, 50),
        # student 5: submits A1 on day 120, after the cut-off -> not visible at prediction time
        (101, 5, 120, 0, 95),
        # student 6: GGG weight-0 CMA
        (201, 6, 50, 0, 90),
    ], columns=["id_assessment", "id_student", "date_submitted", "is_banked", "score"])
    vle = pd.DataFrame({
        "id_site": [1, 2, 3, 4, 5],
        "code_module": [A, A, A, A, G], "code_presentation": [P] * 5,
        "activity_type": ["oucontent", "forumng", "quiz", "homepage", "resource"],
        "week_from": [np.nan] * 5, "week_to": [np.nan] * 5,
    })
    student_vle = pd.DataFrame([
        (A, P, 1, 1, -5, 10),    # before the course starts
        (A, P, 1, 2, 10, 20),    # forum
        (A, P, 1, 3, 90, 30),    # quiz, inside the last 28 days
        (A, P, 1, 1, 150, 1000), # after the cut-off -> ignored
        (A, P, 2, 1, 5, 5),
        (A, P, 3, 1, 5, 99),
        (A, P, 5, 4, 100, 7),    # exactly on the cut-off day -> kept
        (G, P, 6, 5, 20, 40),
    ], columns=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"])
    return {
        "courses.csv": courses, "studentInfo.csv": info, "studentRegistration.csv": registration,
        "assessments.csv": assessments, "studentAssessment.csv": student_assessment,
        "vle.csv": vle, "studentVle.csv": student_vle,
    }


def write_tables(tables, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(folder / name, index=False)
    return folder


@pytest.fixture
def raw_tables():
    """The synthetic tables as DataFrames (edit them in a test, then write_tables)."""
    return _tables()


@pytest.fixture
def raw_dir(tmp_path, raw_tables):
    return write_tables(raw_tables, tmp_path / "raw")


@pytest.fixture
def raw_data(raw_dir):
    """The synthetic data loaded through src.load.load_all, exactly as run.py loads the real CSVs."""
    return load_all(raw_dir)


@pytest.fixture
def features(raw_data):
    from src.features import build_features
    return build_features(raw_data).set_index("id_student")


@pytest.fixture
def toy_xy():
    """A small imbalanced classification problem (30% positive) for model and CV tests."""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=400, n_features=12, n_informative=6, weights=[0.7, 0.3],
                               class_sep=1.2, random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]), pd.Series(y)
