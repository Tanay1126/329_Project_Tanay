"""Load the OULAD CSVs that the prototype needs."""
import pandas as pd
from .config import RAW_DIR

FILES = {
    "courses": "courses.csv",
    "info": "studentInfo.csv",
    "registration": "studentRegistration.csv",
    "assessments": "assessments.csv",
    "student_assessment": "studentAssessment.csv",
    "vle": "vle.csv",
    "student_vle": "studentVle.csv",
}


def load_all(raw_dir=RAW_DIR):
    missing = [f for f in FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing OULAD files in {raw_dir}: {missing}. "
            "Unzip the Kaggle archive into data/raw/ (or set OULAD_DATA_DIR)."
        )
    data = {}
    for key, fname in FILES.items():
        if key == "student_vle":
            # ~450 MB, so only read the columns we use with compact dtypes.
            data[key] = pd.read_csv(
                raw_dir / fname,
                usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
                dtype={"code_module": "category", "code_presentation": "category",
                       "id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"},
            )
        else:
            data[key] = pd.read_csv(raw_dir / fname)
    return data
