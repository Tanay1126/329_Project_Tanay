"""Central settings for the OULAD at-risk prototype."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.environ.get("OULAD_DATA_DIR", ROOT / "data" / "raw"))
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
FEATURES_FILE = PROCESSED_DIR / "features.parquet"

# Cut-off: halfway point of each course presentation.
# Only data dated on or before (module_presentation_length * CUTOFF_FRACTION) is used.
CUTOFF_FRACTION = 0.5

# Label: 1 = at risk (Fail or Withdrawn), 0 = Pass or Distinction.
AT_RISK_RESULTS = {"Fail", "Withdrawn"}

# Evaluation: 10-fold CV repeated over N_TRIALS independent shuffles.
N_FOLDS = 10
N_TRIALS = 25
RANDOM_STATE = 329
N_JOBS = -1

# VLE activity types kept as separate click features (forum = "forumng").
VLE_ACTIVITY_TYPES = ["forumng", "oucontent", "resource", "quiz", "homepage", "subpage", "url"]
