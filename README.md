# Medical Insurance Cost Prediction (Regression)

## Overview
This project predicts **medical insurance charges** (`charges`) using customer and health-related features such as **age**, **BMI**, **smoking status**, and **region**.  
It covers an end-to-end machine learning workflow: **data inspection**, **EDA**, **preprocessing pipelines**, **model comparison with cross-validation**, and **error analysis**.

---

## Dataset
**File:** `insurance.csv`

**Features:**
- `age` (numeric)
- `sex` (categorical)
- `bmi` (numeric)
- `children` (numeric)
- `smoker` (categorical)
- `region` (categorical)

**Target:**
- `charges` (numeric)

---

## Workflow
- Data inspection & cleaning (removed duplicates)
- Exploratory Data Analysis (EDA) to understand target distribution and outliers
- Preprocessing with scikit-learn:
  - Missing value handling (imputation)
  - Scaling for numeric features
  - One-Hot Encoding for categorical features
  - Implemented with `ColumnTransformer` + `Pipeline` (leakage-free)
- Trained & compared multiple models using **5-Fold Cross-Validation**
- Selected the best model and performed **residual/error analysis**

---

## Model Comparison (5-Fold CV + Test)
| Model | CV_R2_mean | CV_R2_std | Test_R2 | Test_MAE | Test_RMSE |
|---|---:|---:|---:|---:|---:|
| SVR RBF (log target) | 0.8113 | 0.0404 | 0.8510 | 2595.77 | 5232.56 |
| Random Forest (log target) | 0.8061 | 0.0257 | 0.8364 | 2897.43 | 5482.48 |
| Linear / Ridge (no log) | ~0.739 | ~0.044 | ~0.806 | ~4180 | ~5960 |
| Baseline (Dummy) | ~0.00 | ~0.00 | ~0.00 | ~9862 | ~13612 |

**Final Model:** **SVR (RBF)** using a log-transformed target inside the estimator.

---

## Error Analysis (Final Model: SVR)
- Errors were significantly higher for **smokers**:
  - Non-smokers MAE ≈ **1,990**
  - Smokers MAE ≈ **6,045**
- The model tends to **underpredict** extreme high-cost cases (tail/outliers), especially among smokers.

