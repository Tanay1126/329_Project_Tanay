# Predicting at-risk students at the course halfway point (OULAD)

COSC 329 project, 1-person option, by Tanay Desai.

Given everything a student has done in an Open University course up to the
**halfway point** (clicks on course material, forum activity, assessment
scores, demographics), predict whether they will end up **at risk**: Fail or
Withdrawn. Five classifiers are compared with 10-fold cross-validation repeated
over 25 random shuffles, with SMOTE applied to training folds only.

## How to run

Tested with Python 3.14. Run every command from the repository root (the folder with `run.py`).

```bash
pip install -r requirements.txt
# download the OULAD zip from Kaggle (link in report.md) and put its 7 CSVs in data/raw/
python run.py --trials 1     # quick check, under a minute
python run.py                # full run: 25 trials x 10 folds x 5 models, about 15 minutes
python run.py --rebuild      # rebuild data/processed/features.parquet from the raw CSVs
python demo.py               # predict one random held-out student
python demo.py --student 28400 --module AAA --presentation 2013J
python demo.py --report      # demo model on the whole held-out test set
python -m pytest             # all tests; add -m "not slow" to skip the real-data ones
```

`run.py` shows a live `trial n/25` counter while each model is cross-validated, so a long run never looks frozen.
Random Forest is the slowest step (about 7 minutes of the full run).

On Windows, if `python` prints "Python was not found", turn off the `python.exe` and `python3.exe`
App execution aliases (Settings > Apps > Advanced app settings) or use `py` instead of `python`.

## Project layout

```
run.py              full pipeline: features -> CV -> results -> demo model
demo.py             single-student prediction and held-out report
report.md           project report
src/                pipeline code (one file per stage, see below)
tests/              pytest suite (synthetic fixture + checks on the real data)
notebooks/          exploratory data analysis
data/raw/           the 7 OULAD CSVs (not in git)
data/processed/     cached features.parquet (not in git)
models/             saved demo model (not in git)
results/            tables, charts and the test log
```

## Pipeline

| Stage | File | What it does |
|---|---|---|
| 1. Load | `src/load.py` | Reads the 7 CSVs (studentVle is 450 MB, so only needed columns, compact types) |
| 2. Features | `src/features.py` | Applies the cut-off and builds one row per student per course |
| 3. Models | `src/models.py` | Each model is a pipeline: scale, then SMOTE, then classifier |
| 4. Evaluate | `src/evaluate.py` | Stratified 10-fold CV, repeated for 25 shuffles; precision, recall, F1, ROC-AUC |
| 5. Report | `src/report.py` | Mean ± std table and charts in `results/` |
| 6. Demo | `src/train.py`, `demo.py` | Random Forest trained on 80%, used to explain single predictions on the other 20% |

Settings (cut-off fraction, number of trials, seeds) live in `src/config.py`.

## Data used

| File | Used for |
|---|---|
| `courses.csv` | Course length, so the cut-off = length / 2 for each presentation |
| `studentInfo.csv` | Demographics and the label (`final_result`) |
| `studentRegistration.csv` | Registration date; drop students who left before the cut-off |
| `assessments.csv` + `studentAssessment.csv` | Scores, submissions, lateness for assessments due before the cut-off |
| `studentVle.csv` + `vle.csv` | Clicks per day and per activity type (forum = `forumng`) |

## Features (46) and tradeoffs

**Label.** `at_risk = 1` if final result is Fail or Withdrawn, else 0.

**Cut-off.** Day `module_presentation_length / 2` (about day 120 to 135). Only
rows dated on or before it are used. This simulates a midterm check.

**Engagement (VLE).** total clicks, active days, clicks per active day, clicks
before the course starts, clicks in the last 28 days before the cut-off, days
since last activity, first active day, and clicks on forum, content, resource,
quiz, homepage, subpage and url pages.

**Assessments.** number due, submitted, missed, submission rate, mean / min /
weight-averaged score, number of scores under 40, mean days late, banked count.
The final exam is never used.

**Demographics.** gender, region (one-hot), education, IMD deprivation band,
age band (ordinal), disability, previous attempts, studied credits, registration date.

**Tradeoffs to discuss**

- *Early withdrawals are dropped.* Students who unregistered before the cut-off
  are removed, because their label is already known; keeping them inflates scores.
  The cost is that the model only predicts for students still enrolled at midterm.
- *Aggregated, not weekly.* Totals and a recent-window count are simple and
  robust; weekly sequences would capture trends better but add many sparse columns.
- *Missing means zero.* No VLE or assessment row is treated as no activity
  (score 0). That is the strongest at-risk signal, but it mixes "did not submit"
  with "scored 0".
- *Absolute cut-off per course.* Using half of each course's length keeps courses
  comparable, but courses have different assessment schedules, so the number of
  assessments seen by the cut-off varies (captured by `asmt_n_due`).
- *Linear SVM instead of RBF.* 250 fits of an RBF SVM on ~25k rows takes hours;
  LinearSVC is much faster and its ROC-AUC uses the decision score.
- *Demographics.* Useful but weak predictors, and they raise fairness questions
  if a model like this were used to target students.

## Evaluation

- `StratifiedKFold(10, shuffle=True)` with a different seed for each of 25 trials.
- SMOTE is a pipeline step, so it is fitted on the 9 training folds and never
  touches the test fold.
- For each trial the 10 fold scores are averaged; the table reports the mean
  and standard deviation of those 25 trial averages.

## Results

Full run: 24,601 student-course rows, 46 features, 37.5% at risk, 25 trials x 10 folds.

```
Model                         precision             recall                 f1            roc_auc
Random Forest             0.812 ± 0.002      0.741 ± 0.001      0.775 ± 0.001      0.902 ± 0.000
XGBoost                   0.827 ± 0.002      0.723 ± 0.002      0.772 ± 0.001      0.901 ± 0.000
Logistic Regression       0.766 ± 0.001      0.754 ± 0.001      0.760 ± 0.001      0.891 ± 0.000
Linear SVM                0.776 ± 0.001      0.742 ± 0.001      0.759 ± 0.001      0.890 ± 0.000
Naive Bayes               0.653 ± 0.001      0.761 ± 0.001      0.703 ± 0.001      0.837 ± 0.000
```

The standard deviations are tiny because each one is taken over 25 trial averages of 10 folds; the spread across single folds is larger and is in `cv_fold_scores.csv`.
Tree ensembles do best; Naive Bayes is weakest because many features are correlated counts (its independence assumption breaks). Precision is higher than recall for every model except Naive Bayes, so most missed students are ones who still look engaged at midterm.

Outputs: `results/cv_summary.txt`, `results/cv_summary.csv`,
`results/cv_fold_scores.csv` (every fold), `results/cv_summary.png`,
`results/feature_importance.png`, `results/test_results.txt`.

The table above was recorded before the weighted-score fix (see "Bugs fixed"). A 1-trial check after the fix
gives nearly the same tree-model scores and slightly better linear ones (Logistic Regression ROC-AUC 0.895,
Naive Bayes 0.843); rerun `python run.py` to refresh it.

## What works and what doesn't (for the demo)

- Works: full pipeline, all 5 models, repeated CV, SMOTE on training only, single-student demo.
- Limits: students who withdrew before midterm are out of scope; about 1 in 4
  at-risk students still look fine at midterm and are missed (see `demo.py --report`);
  no hyperparameter tuning yet.

## Tests

`python -m pytest` runs 58 tests: a small hand-written fixture checks every feature rule
(cut-off, label, fill values, no future-data leakage), plus checks on the models, SMOTE placement,
cross-validation, report output and, when the data is present, the real features and recorded results.
After a `--trials 1` run, the 2 tests that need all 25 trials are skipped. The last log is in
`results/test_results.txt`.

## Bugs fixed

- Weighted assessment score was 0 when every assessment before the cut-off had weight 0; it now falls back to the mean score.
- The summary table's header and rows now line up.
- `requirements.txt` pins versions so the saved demo model always loads.
