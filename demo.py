"""Feature demo: predict whether one student is at risk at the course halfway point.

Input:  a student from the held-out 20% test set (pick one, or let the demo choose)
Output: the student's features, the model's risk probability, the real outcome,
        and which features push the prediction toward "at risk".

  python demo.py                                  # random test student
  python demo.py --student 28400 --module AAA --presentation 2013J
  python demo.py --report                         # how the model does on the whole test set
"""
import argparse

import joblib
import pandas as pd

from src import config
from src.features import KEY, split_xy

SHOW = ["asmt_mean_score", "asmt_weighted_score", "asmt_n_submitted", "asmt_n_missed", "asmt_mean_days_late",
        "vle_total_clicks", "vle_active_days", "vle_recent_clicks", "vle_days_since_last", "vle_clicks_forumng",
        "num_of_prev_attempts", "studied_credits", "highest_education", "imd_band"]


def load():
    path = config.MODELS_DIR / "demo_model.joblib"
    if not path.exists():
        raise SystemExit("No demo model yet. Run `python run.py --trials 1` first.")
    return joblib.load(path), pd.read_parquet(config.FEATURES_FILE)


def pick(df, keys, args):
    test = df.merge(keys, on=KEY)
    if args.student:
        row = test[(test.id_student == args.student)
                   & ((test.code_module == args.module) if args.module else True)
                   & ((test.code_presentation == args.presentation) if args.presentation else True)]
        if row.empty:
            raise SystemExit("That student isn't in the held-out test set. Try `python demo.py` for a random one.")
        return row.iloc[[0]]
    return test.sample(1, random_state=args.seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=int)
    ap.add_argument("--module")
    ap.add_argument("--presentation")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    bundle, df = load()
    if args.report:
        r = bundle["report"]
        print(f"{bundle['model_name']} on the held-out 20% test set (never seen in training)\n")
        print(r["text"])
        tn, fp, fn, tp = r["confusion"].ravel()
        print(f"ROC-AUC {r['auc']:.3f}")
        print(f"Caught {tp} of {tp + fn} at-risk students; missed {fn}; {fp} false alarms.")
        return

    row = pick(df, bundle["test_keys"], args)
    X, y, _ = split_xy(row)
    X = X[bundle["columns"]]
    p = bundle["pipeline"].predict_proba(X)[0, 1]
    r = row.iloc[0]

    print("=" * 64)
    print(f" Student {r.id_student} | course {r.code_module} {r.code_presentation} | "
          f"cut-off day {r.cutoff_day} of {r.module_presentation_length}")
    print("=" * 64)
    print(" INPUT (only data up to the cut-off)")
    med = bundle["not_at_risk_medians"]
    print(f"   {'feature':<26}{'student':>10}{'typical passing':>18}")
    for c in SHOW:
        print(f"   {c:<26}{X.iloc[0][c]:>10.1f}{med[c]:>18.1f}")
    print("-" * 64)
    print(" OUTPUT")
    label = "AT RISK" if p >= 0.5 else "not at risk"
    print(f"   Predicted: {label}  (risk probability {p:.0%}, model: {bundle['model_name']})")
    print(f"   Actual final result: {r.final_result} -> {'at risk' if r.at_risk else 'not at risk'}")
    print(f"   {'CORRECT' if (p >= 0.5) == bool(r.at_risk) else 'WRONG'}")
    print("=" * 64)


if __name__ == "__main__":
    main()
