# Predicting at-risk students at the course halfway point

COSC 329 project report - 1-person option - Tanay Desai

Repository: https://github.com/Tanay1126/329_Project_Tanay

Data: [OULAD on Kaggle](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad)
(public and anonymised; not included in the repository)

## 1. Project overview

Online courses lose many students, and by the time a final grade arrives it is too late to help them.
This project asks: **using only what is known at the halfway point of a course, can we predict which
students will end up failing or withdrawing?** A model like this could let instructors contact
struggling students while there is still time to act.

The data is the Open University Learning Analytics Dataset (OULAD): 32,593 student enrolments across
7 modules and 22 course presentations, with demographics, assessment submissions and scores, and
daily click counts on the online learning environment (VLE). The label is the student's final result:
`at_risk = 1` for Fail or Withdrawn, `0` for Pass or Distinction.

## 2. Steps in the project

Each step is one file in `src/`; `python run.py` runs steps 1 to 6 in order.

1. **Load the data** (`src/load.py`). Read the 7 OULAD CSV files. The click table (`studentVle.csv`)
   has 10.6 million rows and is about 450 MB, so only the needed columns are read, with compact types.
2. **Set the halfway cut-off** (`src/features.py`). For each course presentation, the cut-off day is
   half the course length (day 117 to 135). Any row dated after the cut-off is ignored, so the model
   only sees what an instructor would know at midterm.
3. **Remove students already gone.** Students who unregistered on or before the cut-off are dropped:
   their outcome ("Withdrawn") is already known, and keeping them would make the task artificially
   easy. This leaves **24,601 enrolments, 37.5% of them at risk**.
4. **Build 46 features per enrolment** (`src/features.py`):
   - 14 engagement features from VLE clicks: total clicks, active days, clicks per active day, clicks
     before the course starts, clicks in the last 28 days before the cut-off, days since last activity,
     first active day, and clicks on 7 activity types (forum, content, resource, quiz, homepage,
     subpage, url).
   - 10 assessment features for assessments due before the cut-off: number due, submitted and missed,
     submission rate, mean, minimum and weight-averaged score, number of scores under 40, mean days
     late, number banked. The final exam is never used.
   - 22 demographic features: gender, region (one-hot), highest education, deprivation (IMD) band,
     age band, disability, previous attempts, studied credits, registration date.
   - "No activity row" means no activity: counts and scores are filled with 0.
5. **Build five classifiers** (`src/models.py`): Logistic Regression, Gaussian Naive Bayes, Linear SVM,
   Random Forest (200 trees) and XGBoost (300 trees, depth 5). Each one is a pipeline of
   *standardise -> SMOTE -> classifier*.
6. **Train and evaluate** (`src/evaluate.py`, `src/report.py`). Stratified 10-fold cross-validation,
   repeated 25 times with a different shuffle each time (250 train/test splits per model). Each model
   reports precision, recall, F1 and ROC-AUC for the at-risk class; results are the mean ± standard
   deviation over the 25 trials, saved with charts in `results/`.
7. **Demo** (`src/train.py`, `demo.py`). A Random Forest is trained on 80% of the data and saved.
   `demo.py` picks a student from the unseen 20%, shows their features next to a typical passing
   student, and prints the predicted risk and the real outcome.

### How training works

- **Class imbalance.** Only 37.5% of students are at risk, so SMOTE creates synthetic at-risk examples
  until the training data is 50/50. SMOTE is a step inside the pipeline, so in every CV split it is
  fitted on the 9 training folds only; the test fold always contains real students only.
- **Scaling.** Features are standardised (fitted on training folds only), which the linear models and
  SMOTE's nearest-neighbour search need.
- **Settings.** Model settings are fixed sensible defaults (no tuning, see section 7). An RBF SVM was
  replaced with a Linear SVM because 250 RBF fits on 24,601 rows would take hours.
- **Reproducibility.** Every random step uses a seed (329 + trial number), and package versions are
  pinned in `requirements.txt`.

## 3. Results

Cross-validation, 25 trials x 10 folds, mean ± standard deviation over the 25 trial averages:

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.812 ± 0.002 | 0.741 ± 0.001 | **0.775 ± 0.001** | **0.902 ± 0.000** |
| XGBoost | **0.828 ± 0.002** | 0.723 ± 0.002 | 0.772 ± 0.001 | 0.901 ± 0.000 |
| Logistic Regression | 0.771 ± 0.001 | **0.763 ± 0.001** | 0.767 ± 0.001 | 0.895 ± 0.000 |
| Linear SVM | 0.783 ± 0.001 | 0.751 ± 0.001 | 0.766 ± 0.001 | 0.895 ± 0.000 |
| Naive Bayes | 0.689 ± 0.001 | 0.753 ± 0.001 | 0.720 ± 0.001 | 0.843 ± 0.000 |

![CV summary](results/cv_summary.png)

The demo Random Forest, trained on 80% and tested on 4,921 students it never saw:

| | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| At risk | 0.818 | 0.744 | 0.779 | 0.842 | 0.898 |

It caught 1,372 of the 1,843 at-risk students, missed 471, and raised 306 false alarms.

The most important features (Random Forest impurity importance) were assessment submission rate, weighted
assessment score, missed assessments, recent VLE clicks and days since last activity: what a student has
*done* recently matters far more than who they are.

![Feature importance](results/feature_importance.png)

### Example demo output

`python demo.py --seed 1` picks a held-out student and prints:

```
 Student 544091 | course DDD 2013B | cut-off day 120 of 240
 INPUT (only data up to the cut-off)
   feature                      student   typical passing
   asmt_mean_score                 85.0              80.7
   asmt_n_submitted                 8.0               3.0
   asmt_n_missed                    0.0               0.0
   vle_total_clicks              1854.0             791.0
   vle_recent_clicks              441.0             124.0
   vle_days_since_last              0.0               2.0
   ...
 OUTPUT
   Predicted: not at risk  (risk probability 8%, model: Random Forest)
   Actual final result: Pass -> not at risk
   CORRECT
```

## 4. Testing criteria

`python -m pytest` runs 58 tests (log in `results/test_results.txt`). Three kinds of criteria are used:

1. **Exact unit checks** on a synthetic fixture (`tests/conftest.py`): six hand-written students in two
   courses, chosen to hit each rule (a click exactly on the cut-off day, a submission after it, a
   student who withdrew before it, a course whose only assessment has weight 0, ...). Every expected
   value is worked out by hand, so a failure points at one rule.
2. **Behaviour checks** on the pipeline: SMOTE placement, fold counts, reproducibility, output files.
3. **Model acceptance criteria** on the real data: every model ROC-AUC > 0.80 (chance is 0.5); every
   model F1 above the "flag everyone as at risk" baseline of 0.545; Random Forest best on F1; standard
   deviation across the 25 trials below 0.01; demo model held-out ROC-AUC 0.898 ± 0.01.

## 5. Test cases and results

| Stage | File | Test case | Result |
|---|---|---|---|
| 1. Load | `test_load.py` | All seven tables load | pass |
| 1. Load | `test_load.py` | Student vle uses compact types | pass |
| 1. Load | `test_load.py` | Missing files give a helpful error | pass |
| 2. Features | `test_features.py` | Cutoff is half the course length | pass |
| 2. Features | `test_features.py` | Students gone before cutoff are dropped | pass |
| 2. Features | `test_features.py` | One row per student per course | pass |
| 2. Features | `test_features.py` | Label fail and withdrawn are at risk | pass |
| 2. Features | `test_features.py` | Label and ids are not features | pass |
| 2. Features | `test_features.py` | Clicks after cutoff are ignored | pass |
| 2. Features | `test_features.py` | Click on the cutoff day is kept | pass |
| 2. Features | `test_features.py` | Vle timing features | pass |
| 2. Features | `test_features.py` | Clicks by activity type | pass |
| 2. Features | `test_features.py` | No activity is filled as zero activity | pass |
| 2. Features | `test_features.py` | Assessment features for engaged student | pass |
| 2. Features | `test_features.py` | Assessment features for struggling student | pass |
| 2. Features | `test_features.py` | Submission after cutoff is not counted | pass |
| 2. Features | `test_features.py` | Exam is never used | pass |
| 2. Features | `test_features.py` | No future data leaks into features | pass |
| 2. Features | `test_features.py` | Demographic encoding | pass |
| 2. Features | `test_features.py` | Imd band typo and missing values | pass |
| 2. Features | `test_features.py` | Feature matrix is numeric and complete | pass |
| 2. Features | `test_features.py` | Weighted score when all weights are zero | pass |
| 3. Models | `test_models.py` | All five required classifiers exist | pass |
| 3. Models | `test_models.py` | Pipeline order is scale smote classifier (Linear SVM) | pass |
| 3. Models | `test_models.py` | Pipeline order is scale smote classifier (Logistic Regression) | pass |
| 3. Models | `test_models.py` | Pipeline order is scale smote classifier (Naive Bayes) | pass |
| 3. Models | `test_models.py` | Pipeline order is scale smote classifier (Random Forest) | pass |
| 3. Models | `test_models.py` | Pipeline order is scale smote classifier (XGBoost) | pass |
| 3. Models | `test_models.py` | Seed is passed to smote and classifier | pass |
| 3. Models | `test_models.py` | Each model learns a toy problem (Linear SVM) | pass |
| 3. Models | `test_models.py` | Each model learns a toy problem (Logistic Regression) | pass |
| 3. Models | `test_models.py` | Each model learns a toy problem (Naive Bayes) | pass |
| 3. Models | `test_models.py` | Each model learns a toy problem (Random Forest) | pass |
| 3. Models | `test_models.py` | Each model learns a toy problem (XGBoost) | pass |
| 3. Models | `test_models.py` | Smote runs on training folds only | pass |
| 3. Models | `test_models.py` | Smote balances the training data | pass |
| 3. Models | `test_models.py` | Smote is skipped at prediction time | pass |
| 4. Evaluate | `test_evaluate.py` | Metrics are the four required | pass |
| 4. Evaluate | `test_evaluate.py` | Run cv gives trials x folds rows | pass |
| 4. Evaluate | `test_evaluate.py` | Each trial uses a different shuffle | pass |
| 4. Evaluate | `test_evaluate.py` | Run cv is reproducible | pass |
| 4. Evaluate | `test_evaluate.py` | Summary is mean and std of trial averages | pass |
| 4. Evaluate | `test_evaluate.py` | Summary sorted by roc auc | pass |
| 5-6. Report and demo | `test_report_and_train.py` | Summary table lists every model and metric | pass |
| 5-6. Report and demo | `test_report_and_train.py` | Summary table columns line up | pass |
| 5-6. Report and demo | `test_report_and_train.py` | Charts are written | pass |
| 5-6. Report and demo | `test_report_and_train.py` | Demo model is saved and reloads | pass |
| 5-6. Report and demo | `test_report_and_train.py` | Demo test set is a held out 20 percent | pass |
| 5-6. Report and demo | `test_report_and_train.py` | Demo medians come from passing training students | pass |
| Real data (acceptance) | `test_real_data.py` | Dataset size and class balance | pass |
| Real data (acceptance) | `test_real_data.py` | Real features are clean | pass |
| Real data (acceptance) | `test_real_data.py` | Cutoff respected on real data | pass |
| Real data (acceptance) | `test_real_data.py` | Features rebuild identically from raw csvs | pass |
| Real data (acceptance) | `test_real_data.py` | Random forest reproduces heldout auc | pass |
| Real data (acceptance) | `test_real_data.py` | Recorded cv covers 25 trials x 10 folds x 5 models | pass |
| Real data (acceptance) | `test_real_data.py` | Recorded results meet success criteria | pass |
| Real data (acceptance) | `test_real_data.py` | Recorded results are stable across trials | pass |
| Real data (acceptance) | `test_real_data.py` | Shipped demo model loads | pass |

**58 of 58 test cases pass** (`python -m pytest`, full output in `results/test_results.txt`).

## 6. Discussion

**Were the results expected?** Mostly. Tree ensembles (Random Forest, XGBoost) were expected to do
best because the signal is in thresholds and interactions, such as "missed an assessment *and*
stopped clicking in the last month", which trees represent directly and linear models cannot. They
did, but only by 0.007 ROC-AUC over Logistic Regression (0.902 vs 0.895). That small gap says most of the signal
is close to linear: more submissions and more recent clicks mean lower risk, almost monotonically.

**Naive Bayes was clearly weakest**, which is also expected from the course material: it assumes
features are independent given the class, but here many features are strongly correlated counts (total
clicks, active days, clicks per activity type). It effectively counts the same evidence several times,
becomes over-confident, and flags too many students: by far the lowest precision (0.689) and the only
model whose recall is higher than its precision.

**Precision is higher than recall for every model except Naive Bayes.** The missed students are mostly
ones who still look engaged at midterm: they submitted on time and kept clicking, then failed the exam
or dropped out later. Nothing in the first half of the course separates them from passing students, so
better models alone will not find them; it needs later data or different information.

**Something unusual:** the standard deviations are tiny (at most 0.002). This is not a mistake: each
one is taken over 25 averages of 10 folds on 24,601 rows, so it measures how much the *shuffle*
matters, which is very little. Individual folds vary much more: Random Forest F1 ranges from 0.749 to
0.803 across the 250 folds (all folds are in `results/cv_fold_scores.csv`).
Also, fixing BUG-1 (weighted score 0 for weight-0 assessments) changed the linear models more than
the trees: a tree can isolate the affected module with a split, while a linear model reads a score of
0 as "failing" for every student in it.

**Effect of the design choices.** Dropping students who had already withdrawn makes the task harder
but honest; keeping them would raise every score while predicting something already known. SMOTE
trades precision for recall; without it the models lean toward predicting "not at risk".

## 7. Ideas for improvement

- **Parameter settings:** tune tree depth, number of trees and learning rate with nested
  cross-validation; so far all models use fixed defaults.
- **Decision threshold:** for early warning, missing an at-risk student costs more than a false alarm.
  Lowering the 0.5 threshold, or choosing it from the precision-recall curve, would raise recall.
- **Experimental setup:** split folds by student (`StratifiedGroupKFold`), since 15% of rows belong to
  students who took more than one course (see Known issues). Also train on earlier presentations and
  test on later ones (e.g. 2013 -> 2014) to check the model holds up over time, and compare cut-offs
  at 25%, 50% and 75% of the course.
- **Features:** weekly activity sequences instead of totals, trends (clicks rising or falling), and
  module-relative features (a student's clicks compared with their course's average).
- **Different technique:** a sequence model (e.g. an LSTM over weekly clicks) or a survival model that
  predicts *when* a student is likely to withdraw, not just whether.
- **Fairness:** compare error rates across gender, age, disability and deprivation band before any
  real use, since demographics are inputs.

## 8. Bug status

Bugs found and fixed:

| ID | Where | Bug | Fix |
|---|---|---|---|
| BUG-1 | `src/features.py` | Weighted score was 0 when every assessment before the cut-off had weight 0 | Falls back to the mean score |
| BUG-2 | `src/report.py` | Summary table header and rows had different widths, so columns drifted | One shared width |
| BUG-3 | `requirements.txt` | Unpinned versions, so the saved model could fail to load | Versions pinned |
| BUG-4 | `tests/` | Test files had shifted contents and an empty `conftest.py`, so pytest crashed | Contents restored |
| BUG-5 | `run.py` | `cv_summary.txt` was written in the Windows default encoding | Written as UTF-8 |

Known issues (not fixed):

- `src/evaluate.py`: CV folds split by row, not by student, so the 1,845 students with more than one
  enrolment can appear in both a training and a test fold. The effect is likely small but it is a mild
  leak.
- `src/features.py`: no assessment row is treated as a score of 0, which mixes "did not submit" with
  "scored 0".
- `demo.py`: `--student` without `--module`/`--presentation` picks the first matching enrolment.

## 9. Privacy

OULAD is a public, anonymised dataset with random student identifiers. The raw CSV files, the processed
features and the saved model are excluded from the repository by `.gitignore`; only aggregate scores
and charts are committed.
