# Titanic Survival Prediction

A machine learning project to predict passenger survival on the Titanic using the [Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic). Achieved **0.7990** accuracy on the public leaderboard.

---

## Project Overview

This notebook walks through the full ML workflow — from raw data exploration to a tuned model and Kaggle submission — using Python, pandas, and scikit-learn.

---

## Dataset

| File | Description |
|------|-------------|
| `titanic/train.csv` | 891 passengers with survival labels |
| `titanic/test.csv` | 418 passengers for prediction |

**Target variable:** `Survived` (0 = did not survive, 1 = survived)

---

## Workflow

### 1. Exploratory Data Analysis
- Inspected data shape, dtypes, and value distributions with `.head()`, `.info()`, `.describe()`
- Identified missing values: **177 nulls in Age**, 2 in Embarked, 1 in Fare (test set)
- Explored class distributions using `value_counts()` and seaborn visualisations

### 2. Data Cleaning & Preprocessing
- Dropped non-informative columns: `Name`, `Ticket`, `Cabin`, `PassengerId`
- Encoded `Sex` as binary (male → 1, female → 0)
- Encoded `Embarked` as ordinal (S → 0, C → 1, Q → 2)
- Filled missing `Age` values with **median**
- Filled missing `Embarked` values with median
- Filled 1 missing `Fare` value in test set with median

### 3. Modelling
All models were built using **scikit-learn Pipelines** with `StandardScaler` to prevent data leakage.

| Model | Validation Accuracy |
|-------|-------------------|
| Logistic Regression | ~80% |
| Decision Tree (GridSearchCV tuned) | ~79.9% |
| **Random Forest (GridSearchCV tuned)** | **~80.4%** |

### 4. Hyperparameter Tuning
Used `GridSearchCV` with 5-fold cross-validation on both Decision Tree and Random Forest.

**Random Forest search space:**
```python
params = {
    'randomforestclassifier__n_estimators': [100, 200, 300],
    'randomforestclassifier__max_depth': [4, 5, 6, 8],
    'randomforestclassifier__min_samples_leaf': [1, 2, 4],
    'randomforestclassifier__max_features': ['sqrt', 'log2']
}
```

### 5. Submission
Generated `submission.csv` from the best Random Forest estimator and submitted to Kaggle.

**Public leaderboard score: 0.7990**

---

## Tech Stack

- Python 3.14
- pandas
- numpy
- seaborn
- scikit-learn

---

## Results

| Metric | Value |
|--------|-------|
| Best model | Random Forest |
| Kaggle public score | **0.7990** |
| CV folds | 5 |

---

## Possible Improvements

- Extract `Title` from passenger `Name` (Mr, Mrs, Miss, Master) — strong survival predictor
- Engineer `FamilySize` = `SibSp` + `Parch` + 1
- Create `IsAlone` flag for solo travellers
- One-hot encode `Embarked` instead of ordinal
- Tune with `RandomizedSearchCV` over a wider search space

---

## File Structure

```
├── titanic/
│   ├── train.csv
│   └── test.csv
├── Titanic-Copy1.ipynb
├── submission.csv
└── README.md
```

