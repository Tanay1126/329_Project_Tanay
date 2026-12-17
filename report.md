# Predicting at-risk students at the course halfway point

COSC 329 project report - 1-person option - Tanay Desai

Repository: https://github.com/Tanay1126/329_Project_Tanay

Data: [OULAD on Kaggle](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad)

## 1. Project overview

The Open University Learning Analytics Dataset (OULAD) contains 32,593 student enrolments across 22 course
presentations. The goal is to predict, at the halfway point of a course, whether a student will have a
final result of Fail or Withdrawn.

The project uses data available before the halfway cut-off:

- Student demographics
- VLE activity
- Submitted assessments and scores
- Assessment submission dates

After removing students who withdrew before the cut-off, 24,601 students remain. Students labelled
`at_risk = 1` are those who ultimately failed or withdrew; the remaining 62.5% passed or received a
Distinction.

## 2. Method

For each student, the project creates a 46-feature input:

- 14 VLE engagement features
- 10 assessment features
- 22 demographic features

Five classifiers are compared:

- Random Forest
- XGBoost
- Logistic Regression
- Linear Support Vector Machine
- Gaussian Naive Bayes

Evaluation uses stratified 10-fold cross-validation repeated 25 times, giving 250 folds per model.
SMOTE balances the training data inside each fold. The models are evaluated with precision, recall, F1,
and ROC-AUC.

![CV summary](results/cv_summary.png)

## 3. Results

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.812 | 0.741 | **0.775** | **0.902** |
| XGBoost | **0.827** | 0.723 | 0.772 | 0.901 |
| Logistic Regression | 0.766 | 0.754 | 0.760 | 0.891 |
| Linear SVM | 0.776 | 0.742 | 0.759 | 0.890 |
| Naive Bayes | 0.653 | **0.761** | 0.703 | 0.837 |

Random Forest performed best overall. XGBoost was close, while Naive Bayes had high recall but many false
positives.

These are the 25-trial results recorded before the weighted-score fix (BUG-1 below). A 1-trial check after
the fix gives almost the same tree-model scores (Random Forest F1 0.776, ROC-AUC 0.901; XGBoost ROC-AUC
0.902) and slightly better linear models (Logistic Regression ROC-AUC 0.895, Naive Bayes 0.843). A full
`python run.py` will refresh this table.

A Random Forest demo model was trained on 80% of the data and tested on 4,921 unseen students:

- Accuracy: 0.842
- ROC-AUC: 0.898
- Precision: 0.818
- Recall: 0.744

The most important features were assessment submission rate, recent VLE activity, missed assessments,
and assessment scores.

![Feature importance](results/feature_importance.png)

## 4. Testing

The test suite contains 58 tests: 56 pass. The other 2 check the full 25-trial results and are
skipped after a quick `--trials 1` run.

Tests verify data loading, halfway cut-offs, demographic encoding, feature completeness, prevention of
future-data leakage, model pipelines, reproducibility, cross-validation, real-data results, and demo
training. A small synthetic fixture reproduces key course, assessment, and VLE scenarios.

The test log is in `results/test_results.txt`.

## 5. Discussion

The tree-based models performed slightly better than the linear models. This is likely because they can
represent interactions and thresholds in assessment and engagement behaviour.

Recall is lower than precision for all models except Naive Bayes. Some at-risk students remain engaged
at the halfway point and do not show clear warning signs until later, so the available features cannot
identify every failure or withdrawal.

The results are stable across the 25 repeated cross-validation runs. Standard deviations for the
summarised metrics are between 0.000 and 0.002.

## 6. Limitations and future work

- Tune model settings using nested cross-validation.
- Adjust the classification threshold if higher recall is more important.
- Test across course presentations and course types instead of mixing all 22 presentations.
- Evaluate earlier or later cut-off points.
- Compare model performance for demographic groups and audit fairness before real use.
- Add weekly activity trends and per-student explanations.

## 7. Bugs fixed

- `src/features.py`: when every assessment before the cut-off has weight 0, the weighted score was 0; it
  now falls back to the student's mean score. This mainly helped the linear models.
- `src/report.py`: header and row cells of the summary table now share one width, so columns line up.
- `requirements.txt`: package versions are pinned, so the saved demo model loads with the same
  scikit-learn version it was trained with.

## 8. Privacy

OULAD is a public, anonymised dataset with random student identifiers. The project does not use any
additional personal data, and the raw CSV files are not included in the submission.
