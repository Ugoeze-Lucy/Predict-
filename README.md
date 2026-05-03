# Predicting Maternal Health Risk Severity Using Machine Learning
### A Comparative Analysis of Four Classifiers on Physiological Indicators from Rural Bangladesh

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red)
![License](https://img.shields.io/badge/License-CC%20BY%204.0-green)


## Overview

This project builds and compares four machine learning classifiers Decision Tree, Logistic Regression, Random Forest, and XGBoost to predict maternal health risk severity (low, mid, high) from routine physiological measurements collected via IoT-based monitoring systems in rural Bangladesh. The analysis addresses the need for scalable, data-driven risk stratification tools in low- and middle-income country (LMIC) maternal health systems, directly relevant to SDG 3 targets on reducing maternal mortality.


## Dataset

**Source:** [UCI Machine Learning Repository: Maternal Health Risk](https://doi.org/10.24432/C5DP5D)

**Citation:** Ahmed, M. (2020). Maternal Health Risk Dataset. UCI Machine Learning Repository.

| Attribute | Detail |
|---|---|
| Records | 1,014 pregnant women |
| Features | 6 physiological indicators |
| Target | Risk level: low risk / mid risk / high risk |
| Missing values | None |
| Collection method | IoT-based monitoring, rural Bangladesh |

**Features:**

| Variable | Description | Clinical relevance |
|---|---|---|
| Age | Patient age in years | Teenage and advanced maternal age both carry elevated risk |
| SystolicBP | Systolic blood pressure (mmHg) | Threshold ≥140 mmHg diagnostic of gestational hypertension |
| DiastolicBP | Diastolic blood pressure (mmHg) | Threshold ≥90 mmHg diagnostic of hypertensive disorders |
| BS | Blood glucose (mmol/L) | Elevated levels indicate gestational diabetes |
| BodyTemp | Body temperature (°F) | Fever (≥100.4°F) signals infection risk |
| HeartRate | Resting heart rate (bpm) | Tachycardia may indicate anaemia or systemic infection |

**Class distribution:**

| Risk Level | N | Proportion |
|---|---|---|
| Low risk | 406 | 40.0% |
| Mid risk | 336 | 33.1% |
| High risk | 272 | 26.8% |


## Research Questions

1. How do clinical physiological indicators differ across low, mid, and high-risk pregnancies in this dataset?
2. How accurately can Decision Tree, Logistic Regression, Random Forest, and XGBoost classify maternal health risk level?
3. Which physiological features are the strongest predictors of elevated maternal risk?
4. Does model performance differ meaningfully across risk classes specifically, is high-risk pregnancy better or worse predicted than low-risk?


## Methods

### Data Preparation
- Loaded from local CSV
- 80/20 stratified train/test split (`random_state=42`) preserving class proportions
- `StandardScaler` fitted on training data only
- Decision Tree and Random Forest trained on unscaled data; Logistic Regression and XGBoost trained on scaled data

### Models Trained

| Model | Key hyperparameters | Notes |
|---|---|---|
| Decision Tree | `max_depth=5` | Baseline; interpretable |
| Logistic Regression | `max_iter=1000`, OvR | Probabilistic; linear boundary |
| Random Forest | `n_estimators=500`, `class_weight='balanced'` | Ensemble, parallel trees |
| XGBoost | `n_estimators=300`, `max_depth=4`, `learning_rate=0.1` | Ensemble, sequential boosting |

### Evaluation Metrics
- Test accuracy, Macro AUC (one-vs-rest), Cross-validated AUC (5-fold stratified)
- Macro F1, Macro Precision, Macro Recall
- Per-class precision, recall, F1
- Precision-Recall curves with Average Precision (AP) scores
- Confusion matrices with focus on high-risk → low-risk misclassification rate

### Pipeline
All models were wrapped in a scikit-learn `Pipeline` (StandardScaler → model) for cross-validation to ensure correct scaler fitting within each fold and prevent data leakage.


## Key Findings

### Model Performance Summary

| Model | Test Accuracy | Macro AUC | CV AUC | Macro F1 | High-risk Recall | Mid-risk Recall | HR→LR Errors |
|---|---|---|---|---|---|---|---|
| Decision Tree | 0.670 | 0.859 | 0.856 | 0.656 | 0.764 | 0.299 | 5/55 (9.1%) |
| Logistic Regression | 0.660 | 0.805 | 0.792 | 0.644 | 0.800 | 0.313 | 5/55 (9.1%) |
| Random Forest | 0.828 | 0.946 | 0.919 | 0.837 | 0.909 | 0.791 | 2/55 (3.6%) |
| **XGBoost** | **0.867** | **0.955** | **0.927** | **0.872** | **0.927** | **0.866** | **1/55 (1.8%)** |

**XGBoost was the best-performing model across all nine evaluation metrics.**

### Clinical Findings

**1. Blood glucose and systolic blood pressure are the dominant risk predictors.**
Across all four models, blood glucose (BS) and systolic blood pressure (SystolicBP) emerged as the two strongest predictors of maternal risk severity. XGBoost uniquely identified SystolicBP (0.274) as marginally more important than BS (0.231), reflecting the model's sequential error-correction finding that hypertensive risk captures variance that glucose alone misses.

**2. Mid-risk is the hardest class to classify, ensemble methods are essential.**
Decision Tree (recall=0.299) and Logistic Regression (recall=0.313) correctly identified fewer than one third of mid-risk patients. Random Forest (0.791) and XGBoost (0.866) increased mid-risk recall dramatically, demonstrating that the overlapping clinical profile of mid-risk patients requires non-linear, ensemble-based classification.

**3. XGBoost reduced the most dangerous clinical error by 80%.**
The rate of actual high-risk patients incorrectly classified as low risk fell from 9.1% (Decision Tree, Logistic Regression) to 3.6% (Random Forest) to 1.8% (XGBoost). In a real screening context deployed across large populations, this reduction directly translates to earlier identification of high-risk pregnancies.

**4. Random Forest feature importance revealed features suppressed by the single Decision Tree.**
Age (RF importance=0.151 vs DT=0.076), DiastolicBP (0.129 vs 0.003), and HeartRate (0.099 vs 0.009) all contributed substantially more in the ensemble model — highlighting a known limitation of single decision trees that give first-split features disproportionate importance scores.

**5. AUC alone is insufficient for clinical model evaluation.**
Decision Tree and Logistic Regression achieved comparable AUC scores for the high-risk class (0.965 and 0.935 respectively), yet the Decision Tree misclassified 68% of mid-risk patients. Precision-Recall curves, class-specific recall, and confusion matrix analysis provided the clinically meaningful distinctions that AUC summary scores obscured.


## Repository Structure

maternal-health-risk-ml/
│
├── data/
│   └── maternal_health_risk.csv          # Dataset (UCI, CC BY 4.0)
│
├── scripts/
│   ├── week13_maternal_health.py         # EDA + Decision Tree baseline
│   ├── week14_maternal_health.py         # Logistic Regression + Random Forest
│   └── week16_maternal_health.py         # XGBoost + Pipeline + final comparison
│
├── outputs/
│   ├── plots/                            # All generated figures (PNG)
│   └── w16_four_model_comparison.csv     # Final results table
│
└── README.md


## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Ugoeze-Lucy/maternal-health-risk-ml.git
cd maternal-health-risk-ml

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost ucimlrepo
```

**3. Run the scripts in order**
```bash
# Week 13: EDA and Decision Tree
python scripts/week13_maternal_health.py

# Week 14: Logistic Regression and Random Forest
python scripts/week14_maternal_health.py

# Week 16: XGBoost, Pipeline, and final comparison
python scripts/week16_maternal_health.py
```

Each script saves plots to the working directory and prints detailed output to the terminal with step-by-step explanations.


## Requirements

```
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
xgboost>=1.7.0
ucimlrepo>=0.0.3
```


## Limitations

- Dataset collected via IoT sensors in a specific rural Bangladeshi context; generalisability to other LMIC settings requires validation
- 1,014 records is small for a multiclass ML task; larger datasets may yield more stable feature importance estimates
- Suspected duplicate records among patients aged under 15 (54 patients, repeated identical values); noted as a data quality observation
- No temporal or longitudinal data risk classification is cross-sectional
- XGBoost and Random Forest are less interpretable than Decision Tree or Logistic Regression; deployment in clinical settings would require explainability tools (e.g. SHAP values)

---

## Author

**Ugoeze Lucy Unegbu**
MSc candidate, Medical Statistics and Epidemiology
University of Nigeria, Nsukka

ORCID: [0009-0007-4682-6333](https://orcid.org/0009-0007-4682-6333)
GitHub: [github.com/Ugoeze-Lucy](https://github.com/Ugoeze-Lucy)

*Part of a 12-month self-directed Health Data Science curriculum.*
*Related project: [Survey-weighted ANC utilization analysis using Nigeria DHS 2018](https://github.com/Ugoeze-Lucy)*

---

## License

Dataset: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
Code: MIT License
