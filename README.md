# Home Credit Default Risk — Leak-Free Binary Classification Pipeline

A machine learning project that predicts whether a loan applicant is likely to experience payment difficulties (`TARGET = 1`) or repay their loan on time (`TARGET = 0`).

The project uses the Home Credit Default Risk dataset.

## Team

| Member | Roll No. | Main Responsibility |
|---|---|---|
| Member 1 | 23F-0606 | Data Cleaning and Exploratory Data Analysis |
| Member 2 | 23F-0554 | Feature Engineering, Model Development and Evaluation |

## Project Progress

The complete project consists of five phases:

1. **Phase 1 — Data Cleaning:** Missing-value analysis, anomaly handling, encoding corrections and data splitting.
2. **Phase 2 — Exploratory Data Analysis:** Target distribution, feature analysis, visualizations and statistical testing.
3. **Phase 3 — Feature Engineering:** Domain-based feature creation, encoding and class imbalance handling.
4. **Phase 4 — Binary Classification Modeling:** Training and comparison of classification models.
5. **Phase 5 — Model Evaluation and Explainability:** Model evaluation, threshold optimization and interpretation.

### Current Repository Contribution

This repository snapshot represents the Setup, Phase 1 and Phase 2 contribution. The notebook currently contains these sections only. Later phases are maintained separately for subsequent contributions.

## Repository Structure

```text
home-credit-default-risk/
│
├── notebooks/
│   └── Home_Credit_Default_Risk_Project_Updated.ipynb
│
├── figures/
│   ├── p1_*.png
│   └── p2_*.png
│
├── reports/
├── slides/
├── src/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <repo-url>
cd home-credit-default-risk

python -m venv venv

# Windows
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset

The original dataset files are not included in this repository because of their large size.

Download the Home Credit Default Risk dataset and place the required CSV files in the appropriate local data directory.

The `.gitignore` file excludes raw and processed datasets from Git tracking.

## Current Pipeline

### Phase 1 — Data Cleaning

- Missing-value analysis and classification.
- Identification of structural and informative missing values.
- Anomaly detection and correction.
- Handling of special placeholder values.
- Prevention of data leakage during train, validation and test splitting.
- Missing-value remediation.

### Phase 2 — Exploratory Data Analysis

- Target class distribution and imbalance analysis.
- Continuous and categorical feature exploration.
- Distribution visualizations.
- Correlation and multicollinearity analysis.
- Statistical testing to investigate relationships with loan default.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Jupyter Notebook
