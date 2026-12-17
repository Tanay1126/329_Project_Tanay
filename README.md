# Predicting at-risk students at the course halfway point (OULAD)

COSC 329 project, 1-person option, by Tanay Desai.

Given everything a student has done in an Open University course up to the
**halfway point** (clicks on course material, forum activity, assessment
scores, demographics), predict whether they will end up **at risk**: Fail or
Withdrawn. Five classifiers are compared with 10-fold cross-validation repeated
over 25 random shuffles, with SMOTE applied to training folds only.

The full write-up (method, results, test cases and discussion) is in [report.md](report.md).

## Data

The [Open University Learning Analytics Dataset (OULAD)](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad)
is public and anonymised. It is **not included in this repository**: download the zip from Kaggle and
put its 7 CSVs in `data/raw/` (or point the `OULAD_DATA_DIR` environment variable at them).
`.gitignore` keeps the raw CSVs, the processed features and the saved model out of git; only
aggregate scores and charts are committed in `results/`.

## How to run

Requires **Python 3.12 or newer** (the pinned numpy and xgboost versions need it; tested with 3.14).
Run every command from the repository root (the folder with `run.py`).

**Without downloading anything**, the results of the last full run are already in `results/`
(tables, charts and `test_results.txt`, the log of the last test run: 58 of 58 passed).

**To reproduce them:**

1. Install the packages: `pip install -r requirements.txt`
2. Create the folder `data/raw/` (it is not in git), download the OULAD zip from Kaggle (link above),
   and extract the 7 CSVs directly into `data/raw/`, not into a subfolder.
3. Run the commands below. `python run.py` must run once before `demo.py`, because it builds the
   features and saves the demo model.

Without the data, `python -m pytest` still works: 52 tests pass and the 6 that need the real data or
the saved model are skipped, each with a message saying what to run first.

```bash
pip install -r requirements.txt
python run.py --trials 1     # quick check, under a minute
python run.py                # full run: 25 trials x 10 folds x 5 models, about 15 minutes
python run.py --rebuild      # rebuild data/processed/features.parquet from the raw CSVs
python demo.py               # predict one random held-out student
python demo.py --student 544091 --module DDD --presentation 2013B
python demo.py --report      # demo model on the whole held-out test set
python -m pytest             # all tests; add -m "not slow" to skip the real-data ones
```

`run.py` shows a live `trial n/25` counter while each model is cross-validated, so a long run never looks frozen.
Random Forest is the slowest step (about 7 minutes of the full run).

## NOTE:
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


## Pipeline: planned features and where they live

| Stage / feature | Code | Tests | Status |
|---|---|---|---|
| 1. Load the 7 OULAD tables | `src/load.py` | `tests/test_load.py` | Done |
| 2. Halfway cut-off, label and 46 features | `src/features.py` | `tests/test_features.py`, `tests/test_real_data.py` | Done |
| 3. Five classifiers (scale -> SMOTE -> model) | `src/models.py` | `tests/test_models.py` | Done |
| 4. Repeated stratified 10-fold CV, 4 metrics | `src/evaluate.py` | `tests/test_evaluate.py` | Done |
| 5. Results table and charts | `src/report.py` | `tests/test_report_and_train.py` | Done |
| 6. Demo model and single-student prediction | `src/train.py`, `demo.py` | `tests/test_report_and_train.py`, `tests/test_real_data.py` | Done |
| Run everything end to end | `run.py` | all of the above | Done |
| Settings (cut-off, trials, seeds, VLE types) | `src/config.py` | | Done |
| Exploratory analysis | `notebooks/01_eda.ipynb` | | Done |
| Hyperparameter tuning | | | Not done (future work) |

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

**Cut-off.** Day `module_presentation_length / 2` (day 117 to 134). Only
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
XGBoost                   0.828 ± 0.002      0.723 ± 0.002      0.772 ± 0.001      0.901 ± 0.000
Logistic Regression       0.771 ± 0.001      0.763 ± 0.001      0.767 ± 0.001      0.895 ± 0.000
Linear SVM                0.783 ± 0.001      0.751 ± 0.001      0.766 ± 0.001      0.895 ± 0.000
Naive Bayes               0.689 ± 0.001      0.753 ± 0.001      0.720 ± 0.001      0.843 ± 0.000
```

The standard deviations are tiny because each one is taken over 25 trial averages of 10 folds; the spread across single folds is larger and is in `cv_fold_scores.csv`.
Tree ensembles do best; Naive Bayes is weakest because many features are correlated counts (its independence assumption breaks). Precision is higher than recall for every model except Naive Bayes, so most missed students are ones who still look engaged at midterm.

Outputs: `results/cv_summary.txt`, `results/cv_summary.csv`,
`results/cv_fold_scores.csv` (every fold), `results/cv_summary.png`,
`results/feature_importance.png`, `results/test_results.txt`.

## Tests

`python -m pytest` runs 58 tests. Testing criteria:

- **Unit tests on a synthetic fixture** (`tests/conftest.py`): a handful of hand-written rows in the
  OULAD layout where every expected value can be worked out by hand. Each feature rule (cut-off, label,
  fill values, exam excluded, no future data) must give exactly the expected number.
- **Pipeline tests:** all 5 models fit and score ROC-AUC > 0.75 on a toy problem; SMOTE runs on the
  9 training folds only and never at prediction time; CV gives 10 folds per trial, different shuffles
  per trial, and identical results for the same seed.
- **Real-data acceptance tests** (marked `slow`, skipped when the data is missing): 24,601 rows and
  46 features with no missing values; rebuilding from the raw CSVs gives identical features; the demo
  Random Forest reaches held-out ROC-AUC 0.898 ± 0.01; every model has ROC-AUC > 0.80 and F1 above the
  "flag everyone" baseline (0.545); Random Forest has the best F1; standard deviation over the 25 trials < 0.01.

After a `--trials 1` run, the 2 tests that need all 25 trials are skipped. The latest log is
`results/test_results.txt`, and every test case is listed with its result in report.md section 5.

## Project and bug status

**Working:** the full pipeline, all 5 models, repeated CV with SMOTE on training folds only, results
table and charts, and the single-student demo (`demo.py`).

**Bugs found and fixed**

| ID | Where | Bug | Fix | Test |
|---|---|---|---|---|
| BUG-1 | `src/features.py`, `_assessment_features` | Weighted score was 0 when every assessment before the cut-off had weight 0 (0 / 0 filled with 0) | Falls back to the student's mean score | `test_weighted_score_when_all_weights_are_zero` |
| BUG-2 | `src/report.py`, `format_summary` | Header cells were 18 characters wide, row cells 19, so the table columns drifted | Header and rows share one width | `test_summary_table_columns_line_up` |
| BUG-3 | `requirements.txt` | Versions not pinned, so the saved demo model could fail to load with another scikit-learn | Versions pinned | `test_shipped_demo_model_loads` |
| BUG-4 | `tests/` | Every test file held the next file's contents and `conftest.py` was empty, so pytest crashed on collection | Contents moved back | whole suite runs |
| BUG-5 | `run.py` | `cv_summary.txt` was written in the Windows default encoding, garbling `±` | Written as UTF-8 | |

**Known issues (not fixed)**

- `src/evaluate.py`, `run_cv`: folds are split by row, not by student. 1,845 students appear in more
  than one course presentation (3,741 rows, 15%), so the same student can be in a training fold and a
  test fold. Fix: `StratifiedGroupKFold` grouped on `id_student`.
- `src/features.py`: "missing means zero" treats a student with no assessment row as scoring 0, which
  mixes "did not submit" with "scored 0".
- `demo.py --student` without `--module`/`--presentation` picks the first matching enrolment if the student
  took more than one course.
- Students who withdrew before the halfway point are out of scope by design.

## AI Usage

- Claude: Used for refactoring, Used for bug testing and making a test suite, Ensure program doesnt malfunction or fail. Agentic coding was utilized to underline, highlight and understand parts of code that could be improved or edited. Also used to make code and documentation look cleaner and more efficient.
- CoPilot: Was used for code identification, certain sections were generated but only for reference not full usage.

