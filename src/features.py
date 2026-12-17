"""Turn raw OULAD tables into one feature vector per student per course presentation.

Leakage rules (the important tradeoffs, see README):
  * Every feature only uses data dated on or before the cut-off day
    (halfway point of that presentation).
  * Students who unregistered on or before the cut-off are dropped: their
    outcome ("Withdrawn") is already known at prediction time.
  * The final exam is never used (it happens after the cut-off anyway).
"""
import numpy as np
import pandas as pd

from .config import AT_RISK_RESULTS, CUTOFF_FRACTION, VLE_ACTIVITY_TYPES

KEY = ["code_module", "code_presentation", "id_student"]

ORDINALS = {
    "highest_education": {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
                          "HE Qualification": 3, "Post Graduate Qualification": 4},
    "age_band": {"0-35": 0, "35-55": 1, "55<=": 2},
    # imd_band: deprivation decile, 0 = most deprived. One label is missing its "%" in the raw data.
    "imd_band": {"0-10%": 0, "10-20": 1, "10-20%": 1, "20-30%": 2, "30-40%": 3, "40-50%": 4,
                 "50-60%": 5, "60-70%": 6, "70-80%": 7, "80-90%": 8, "90-100%": 9},
}


def _cutoffs(courses):
    c = courses.copy()
    c["cutoff_day"] = (c["module_presentation_length"] * CUTOFF_FRACTION).round().astype(int)
    return c[["code_module", "code_presentation", "module_presentation_length", "cutoff_day"]]


def _base_table(d, cut):
    info = d["info"].merge(d["registration"], on=KEY, how="left").merge(cut, on=KEY[:2], how="left")
    # Drop students already gone by the cut-off.
    gone = info["date_unregistration"].notna() & (info["date_unregistration"] <= info["cutoff_day"])
    info = info[~gone].copy()

    info["at_risk"] = info["final_result"].isin(AT_RISK_RESULTS).astype(int)
    info["gender_m"] = (info["gender"] == "M").astype(int)
    info["disability_y"] = (info["disability"] == "Y").astype(int)
    for col, mapping in ORDINALS.items():
        info[col] = info[col].map(mapping)
    info["imd_missing"] = info["imd_band"].isna().astype(int)
    info["imd_band"] = info["imd_band"].fillna(info["imd_band"].median())
    info["date_registration"] = info["date_registration"].fillna(0)
    region = pd.get_dummies(info["region"], prefix="region", dtype=int)
    region.columns = [c.replace(" ", "_") for c in region.columns]
    info = pd.concat([info, region], axis=1)
    return info


def _vle_features(d, cut):
    sv = d["student_vle"]
    sv = sv.merge(cut[["code_module", "code_presentation", "cutoff_day"]], on=KEY[:2], how="left")
    sv = sv[sv["date"] <= sv["cutoff_day"]]
    sv = sv.merge(d["vle"][["id_site", "activity_type"]], on="id_site", how="left")

    g = sv.groupby(KEY, observed=True)
    out = pd.DataFrame({
        "vle_total_clicks": g["sum_click"].sum(),
        "vle_active_days": g["date"].nunique(),
        "vle_first_day": g["date"].min(),
        "vle_last_day": g["date"].max(),
        "vle_pre_start_clicks": sv[sv["date"] < 0].groupby(KEY, observed=True)["sum_click"].sum(),
    })
    # Recent engagement: last 28 days before the cut-off (captures students fading away).
    recent = sv[sv["date"] > sv["cutoff_day"] - 28]
    out["vle_recent_clicks"] = recent.groupby(KEY, observed=True)["sum_click"].sum()

    by_type = (sv[sv["activity_type"].isin(VLE_ACTIVITY_TYPES)]
               .pivot_table(index=KEY, columns="activity_type", values="sum_click",
                            aggfunc="sum", observed=True))
    by_type.columns = [f"vle_clicks_{c}" for c in by_type.columns]
    out = out.join(by_type, how="left")
    return out.reset_index()


def _assessment_features(d, cut):
    a = d["assessments"].merge(cut, on=KEY[:2], how="left")
    a = a[(a["assessment_type"] != "Exam") & a["date"].notna() & (a["date"] <= a["cutoff_day"])]
    n_due = a.groupby(KEY[:2]).size().rename("asmt_n_due").reset_index()

    sa = d["student_assessment"].merge(a, on="id_assessment", how="inner")
    sa = sa[sa["date_submitted"] <= sa["cutoff_day"]].copy()
    sa["days_late"] = (sa["date_submitted"] - sa["date"]).clip(lower=0)
    sa["weighted"] = sa["score"] * sa["weight"]

    g = sa.groupby(KEY)
    out = pd.DataFrame({
        "asmt_n_submitted": g.size(),
        "asmt_mean_score": g["score"].mean(),
        "asmt_min_score": g["score"].min(),
        # All weights 0 (e.g. only weight-0 CMAs before the cut-off): fall back to the plain mean.
        "asmt_weighted_score": (g["weighted"].sum() / g["weight"].sum().replace(0, np.nan)).fillna(g["score"].mean()),
        "asmt_mean_days_late": g["days_late"].mean(),
        "asmt_n_fail": g["score"].apply(lambda s: (s < 40).sum()),
        "asmt_n_banked": g["is_banked"].sum(),
    }).reset_index()
    return out, n_due


def build_features(d):
    cut = _cutoffs(d["courses"])
    base = _base_table(d, cut)
    vle = _vle_features(d, cut)
    asmt, n_due = _assessment_features(d, cut)

    df = base.merge(vle, on=KEY, how="left").merge(asmt, on=KEY, how="left").merge(n_due, on=KEY[:2], how="left")

    # No activity row = no activity: fill counts with 0.
    count_cols = [c for c in df.columns if c.startswith("vle_") and c not in ("vle_first_day", "vle_last_day")]
    count_cols += ["asmt_n_submitted", "asmt_n_fail", "asmt_n_banked", "asmt_n_due"]
    df[count_cols] = df[count_cols].fillna(0)
    df["asmt_n_missed"] = (df["asmt_n_due"] - df["asmt_n_submitted"]).clip(lower=0)
    df["asmt_submit_rate"] = np.where(df["asmt_n_due"] > 0, df["asmt_n_submitted"] / df["asmt_n_due"].replace(0, 1), 1.0)
    # Score 0 for students with nothing submitted (they are the main at-risk signal).
    for c in ["asmt_mean_score", "asmt_min_score", "asmt_weighted_score"]:
        df[c] = df[c].fillna(0)
    df["asmt_mean_days_late"] = df["asmt_mean_days_late"].fillna(0)
    df["vle_days_since_last"] = (df["cutoff_day"] - df["vle_last_day"]).fillna(df["cutoff_day"] + 30)
    df["vle_first_day"] = df["vle_first_day"].fillna(df["cutoff_day"])
    df["vle_clicks_per_active_day"] = df["vle_total_clicks"] / df["vle_active_days"].replace(0, np.nan)
    df["vle_clicks_per_active_day"] = df["vle_clicks_per_active_day"].fillna(0)
    df = df.drop(columns=["vle_last_day"])
    return df


ID_COLS = KEY + ["final_result", "at_risk", "cutoff_day", "module_presentation_length"]
DROP_RAW = ["gender", "region", "disability", "date_unregistration"]


def feature_columns(df):
    return [c for c in df.columns if c not in ID_COLS + DROP_RAW]


def split_xy(df):
    cols = feature_columns(df)
    return df[cols].astype(float), df["at_risk"].astype(int), cols
