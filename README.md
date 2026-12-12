# Home Credit Default Risk — Machine Learning and Binary Classification

A comprehensive machine learning project that analyzes applicant financial and demographic information to predict the likelihood of loan repayment difficulties using the Home Credit Default Risk dataset.

The project implements an end-to-end machine learning workflow, including data cleaning, exploratory data analysis, feature engineering, classification model development, model evaluation, threshold optimization, and explainability.

---

## Team Members

| Member | Roll Number | Responsibilities |
|---|---|---|
| Member 1 | 23F-0606 | Data Cleaning and Exploratory Data Analysis |
| Member 2 | 23F-0554 | Feature Engineering, Model Development and Evaluation |

---

## 1. Project Overview

Many individuals have limited or insufficient credit histories, making it difficult for financial institutions to assess their creditworthiness accurately.

The objective of this project is to develop machine learning models that predict whether a loan applicant is likely to experience payment difficulties.

Using the Home Credit Default Risk dataset, the project investigates applicant characteristics, identifies meaningful predictive patterns, develops engineered features, and evaluates multiple classification algorithms.

The target variable is:

- `0` — No payment difficulties.
- `1` — Payment difficulties.

The project emphasizes reliable preprocessing, prevention of data leakage, appropriate handling of class imbalance, model performance comparison, and interpretable predictions.

---

## 2. Dataset Description

**Dataset:** Home Credit Default Risk

**Source:** [Kaggle — Home Credit Default Risk Competition](https://www.kaggle.com/competitions/home-credit-default-risk/data)

The primary datasets used in this project are:

| Dataset | Rows | Columns |
|---|---:|---:|
| `application_train.csv` | 307,511 | 122 |
| `application_test.csv` | 48,744 | 121 |

The training dataset contains the target variable `TARGET`, while the test dataset does not.

### Dataset Features

The dataset contains information related to:

- Applicant demographic characteristics.
- Income and employment information.
- Credit amount and loan annuity.
- Housing and family circumstances.
- External credit information.
- Previous financial and application-related indicators.

Raw and processed datasets are excluded from version control because of their size.

---

## 3. Project Methodology

The project follows five major phases.

### Phase 1 — Data Cleaning and Preprocessing

This phase focuses on understanding the dataset and improving data quality before performing analysis and model development.

**Key activities:**

- Loading and inspecting the training and testing datasets.
- Examining dataset dimensions, column names, and data types.
- Identifying missing values and analyzing missing-value patterns.
- Removing columns with excessive missing values based on the selected threshold.
- Creating missing-value indicator features.
- Handling special values and anomalies in employment-related variables.
- Converting selected day-based variables into interpretable year-based representations.
- Applying transformations to highly skewed numerical variables.
- Investigating numerical outliers using statistical methods and visualizations.
- Preparing stratified training, validation, and testing datasets.

**Visualizations:**

- Missing values analysis.
- Numerical outlier boxplots.
- Log-transformed income distributions.

### Phase 2 — Exploratory Data Analysis and Statistical Testing

This phase explores the characteristics of applicants and investigates the relationship between applicant features and loan repayment difficulties.

**Key activities:**

- Analyzing the distribution of the target variable.
- Investigating class imbalance.
- Exploring continuous and categorical variables.
- Comparing default rates across categorical groups.
- Examining age and occupation-related default patterns.
- Analyzing numerical distributions using Kernel Density Estimation (KDE).
- Investigating correlations among numerical features.
- Identifying potential multicollinearity.
- Applying statistical tests, including chi-square tests for categorical associations.
- Interpreting patterns and relationships between applicant characteristics and default risk.

**Visualizations:**

- Target class distribution.
- Categorical default-rate comparisons.
- Occupation and age-related default-rate analysis.
- KDE distributions of continuous variables.
- Correlation heatmap.

### Phase 3 — Feature Engineering, Encoding and Class Imbalance

This phase develops additional predictive features from the existing applicant information and prepares the data for machine learning algorithms.

**Key activities:**

- Creating domain-specific financial and demographic features.
- Developing ratios between credit amount, income, annuity, and other relevant variables.
- Extracting useful information from external credit scores.
- Creating aggregated and interaction-based features.
- Encoding categorical variables.
- Handling missing values through appropriate imputation strategies.
- Applying feature scaling where required.
- Building reusable preprocessing pipelines.
- Investigating and addressing target class imbalance.
- Evaluating engineered features using statistical and visual analysis.

**Examples of engineered features:**

| Feature | Description |
|---|---|
| `CREDIT_INCOME_RATIO` | Credit amount relative to applicant income |
| `ANNUITY_INCOME_RATIO` | Loan annuity relative to income |
| `CREDIT_TERM_RATE` | Relationship between credit amount and repayment annuity |
| `GOODS_CREDIT_RATIO` | Goods price relative to credit amount |
| `EMPLOYED_AGE_RATIO` | Employment duration relative to applicant age |
| `INCOME_PER_PERSON` | Applicant income relative to family size |
| `EXT_SOURCE_MEAN` | Mean of available external source scores |
| `EXT_SOURCE_STD` | Standard deviation of external source scores |
| `DOCUMENT_COUNT` | Count of available document indicators |

### Phase 4 — Binary Classification Model Development

This phase develops and compares machine learning classification models for predicting payment difficulties.

**Models explored:**

1. Logistic Regression.
2. L1-Regularized Logistic Regression.
3. L2-Regularized Logistic Regression.
4. Decision Tree.
5. Random Forest.

**Key activities:**

- Preparing model-specific preprocessing pipelines.
- Training binary classification models.
- Applying regularization techniques.
- Tuning model hyperparameters.
- Investigating the impact of model complexity.
- Comparing model performance and behavior.
- Analyzing regularization and sparsity.
- Examining decision-tree structures and diagnostic results.

### Phase 5 — Model Evaluation, Threshold Optimization and Explainability

This phase evaluates the developed models and investigates their suitability for identifying applicants at risk of payment difficulties.

**Key activities:**

- Evaluating classification performance using appropriate metrics.
- Generating confusion matrices.
- Analyzing ROC curves and ROC-AUC.
- Examining Precision-Recall curves and average precision.
- Evaluating probability calibration.
- Optimizing classification thresholds.
- Investigating false positives and false negatives.
- Comparing model performance.
- Examining feature importance.
- Interpreting model predictions using odds ratios and other explainability techniques.

**Evaluation metrics include:**

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Average Precision.
- Confusion Matrix.

The evaluation emphasizes recall, precision, and ranking performance because the target classes are imbalanced and missing a high-risk applicant may have significant consequences.

### Final Conclusions

The final section summarizes the results of the exploratory analysis, engineered features, classification experiments, and model evaluation.

It discusses the strengths and limitations of the developed models and identifies opportunities for improving predictive performance and reliability.

---

## 4. Technologies and Libraries

The project uses the following technologies:

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Preprocessing and machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical testing |
| Jupyter Notebook | Interactive development and analysis |

---

## 5. Repository Structure

```text
Home-Credit-Default-Risk/
│
├── data/
│   └── Dataset files (download separately)
│
├── processed/
│   └── Processed datasets
│
├── figures/
│   ├── p1_income_log_transform.png
│   ├── p1_missing_top30.png
│   ├── p1_outliers_boxplot_raw.png
│   ├── p2_correlation_heatmap.png
│   ├── p2_default_rate_categorical.png
│   ├── p2_default_rate_occupation_age.png
│   ├── p2_kde_continuous.png
│   ├── p2_target_imbalance.png
│   ├── p3_engineered_features_deciles.png
│   ├── p4_l1_sparsity.png
│   ├── p4_l2_tuning_shrinkage.png
│   ├── p4_ols_diagnostics.png
│   ├── p4_tree_depth.png
│   ├── p4_tree_rules.png
│   ├── p5_calibration.png
│   ├── p5_confusion_matrix.png
│   ├── p5_odds_ratios.png
│   ├── p5_rf_importance.png
│   └── p5_roc_pr_curves.png
│
├── notebooks/
│   └── Home_Credit_Default_Risk_Project_Updated.ipynb
│
├── reports/
│   ├── Home_Credit_Default_Risk_Report.docx
│   └── leaderboard.csv
│
├── slides/
│   └── Home_Credit_Viva_Presentation.pptx
│
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── features.py
│   └── pipeline.py
│
├── Home Credit Default Risk Methodology Flowchart.png
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 6. Installation and Setup

### Step 1 — Clone the Repository

```bash
git clone https://github.com/faryalhyder15/Home-Credit-Default-Risk.git
cd Home-Credit-Default-Risk
```

### Step 2 — Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download the Dataset

Download the Home Credit Default Risk competition data from Kaggle:

https://www.kaggle.com/competitions/home-credit-default-risk/data

Extract the required CSV files into the `data/` directory.

### Step 5 — Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the project notebook:

`notebooks/Home_Credit_Default_Risk_Project_Updated.ipynb`

Run the notebook cells in sequence.

---

## 7. Requirements

The main project dependencies are:

```text
pandas
numpy
scikit-learn>=1.4
matplotlib
seaborn
scipy
jupyter
```

---

## 8. Data Management and Reproducibility

To keep the repository organized and lightweight:

- Raw datasets are not committed to GitHub.
- Processed datasets are excluded from version control.
- Python cache files and Jupyter checkpoint files are ignored.
- Virtual environments are excluded.
- Project notebooks, source code, documentation, and relevant visualizations are maintained in the repository.

The preprocessing and modeling workflow is designed to minimize data leakage by fitting transformations on the appropriate training data and applying them to validation or test data.

---

## 9. Project Deliverables

The project deliverables include:

- Complete project notebook.
- Data cleaning and exploratory analysis.
- Engineered predictive features.
- Machine learning classification models.
- Model evaluation and comparison.
- Statistical and model visualizations.
- Final project report.
- Viva presentation.

---

