# HR Employee Attrition Prediction

A machine learning project that predicts whether an employee is likely to leave an organization, using the IBM HR Analytics Employee Attrition dataset. Multiple classification algorithms are trained and benchmarked, with **Gradient Boosting** achieving the best test accuracy of **89.3%**.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Models & Results](#models--results)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Insights](#key-insights)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

Employee attrition (voluntary turnover) is costly for organizations. This project applies the full data-science workflow — exploratory data analysis, cleaning, feature engineering, preprocessing, and model benchmarking — to identify employees at risk of leaving. The goal is to give HR teams a data-driven tool for early intervention and retention planning.

## Features

- Exploratory Data Analysis (EDA) with distribution and outlier visualizations
- Missing-value and duplicate checks on the raw data
- IQR-based outlier removal on continuous features
- Categorical encoding (`LabelEncoder` + one-hot encoding)
- Feature scaling with `StandardScaler`
- Training and comparison of **five** classification models
- Reproducible results with a fixed `random_state`

## Dataset

The project uses the **IBM HR Analytics Employee Attrition & Performance** dataset.

| Property | Value |
| --- | --- |
| Rows | 1,470 |
| Columns | 35 |
| Target | `Attrition` (`Yes` / `No`) |
| Numerical features | 26 |
| Categorical features | 9 |
| Missing values | 0 |

**File:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`

Feature groups include demographics (Age, Gender, MaritalStatus), compensation (MonthlyIncome, StockOptionLevel), job information (JobRole, JobLevel, OverTime), satisfaction scores, and tenure (YearsAtCompany, YearsInCurrentRole, etc.).

## Project Workflow

1. **Load data** — read the CSV with pandas.
2. **Inspect data** — `head()`, `info()`, `describe()`, shape, dtypes.
3. **Quality checks** — missing values and duplicate detection.
4. **Outlier handling** — visualize with box plots, remove outliers using the IQR method.
5. **Preprocessing**
   - Encode the target with `LabelEncoder`.
   - One-hot encode categorical features (`drop_first=True`).
   - 80/20 train-test split (`random_state=42`).
   - Standardize features with `StandardScaler`.
6. **Model training** — Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, K-Nearest Neighbors, and AdaBoost.
7. **Evaluation** — compare models using accuracy.

## Models & Results

| Model | Test Accuracy |
| --- | --- |
| Logistic Regression | 74.7% |
| Decision Tree | 74.7% |
| **Gradient Boosting** | **89.3%** |
| K-Nearest Neighbors | 83.1% |
| AdaBoost | 85.4% |

> Gradient Boosting (`n_estimators=100`, `max_depth=5`, `random_state=42`) is the best-performing model.

## Tech Stack

- **Language:** Python 3
- **Data:** pandas, NumPy
- **Machine Learning:** scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/HR-Employee-Attrition-Prediction.git
   cd HR-Employee-Attrition-Prediction
   ```

2. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Launch Jupyter and open the notebook:

```bash
jupyter notebook HR-Employee-Attrition-Prediction.ipynb
```

Run the cells top to bottom to reproduce the analysis and results. Make sure `WA_Fn-UseC_-HR-Employee-Attrition.csv` stays in the same directory as the notebook.

## Project Structure

```
HR-Employee-Attrition-Prediction/
├── HR-Employee-Attrition-Prediction.ipynb   # Analysis, training & evaluation
├── WA_Fn-UseC_-HR-Employee-Attrition.csv    # Dataset
├── requirements.txt                         # Python dependencies
├── .gitignore                               # Ignored files/artifacts
└── README.md                                # Project documentation
```

## Key Insights

- **OverTime** and **StockOptionLevel** are among the strongest signals of attrition.
- Employees with lower tenure (`YearsAtCompany`, `YearsInCurrentRole`) show higher turnover risk.
- Ensemble methods (Gradient Boosting, AdaBoost) clearly outperform single weak learners (Decision Tree).

## Future Improvements

- Evaluate with Precision, Recall, F1-score and ROC-AUC (accuracy alone is misleading on imbalanced data).
- Address class imbalance using SMOTE or class weights.
- Add hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`).
- Build a reusable training pipeline (`sklearn.pipeline.Pipeline`) and persist the model.
- Deploy the final model with a simple web interface (Flask/Streamlit).
- Add feature-importance and SHAP explanations for interpretability.

