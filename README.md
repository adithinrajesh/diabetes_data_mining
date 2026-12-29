# Diabetes Risk Prediction and Population Segmentation

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-XGBoost-orange)

A data mining project on the CDC Diabetes Health Indicators survey (BRFSS 2015, 253,680 responses). It covers two tasks:

1. **Classification:** predict whether a respondent has no diabetes, prediabetes or diabetes, comparing six models and explaining them with RFE and SHAP.
2. **Unsupervised analysis:** find population segments and co-occurring risk factors with K-Means, DBSCAN, PCA and Apriori association rules.

## Results

Models were tuned with grid or randomised search and evaluated on a held-out test set of 45,957 respondents. SMOTE was used to address class imbalance during training.

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
|---|---:|---:|---:|---:|
| **XGBoost** | **0.806** | 0.803 | **0.806** | **0.804** |
| Random Forest | 0.745 | 0.815 | 0.745 | 0.771 |
| SVM (RBF) | 0.667 | 0.828 | 0.667 | 0.727 |
| Logistic Regression | 0.654 | 0.830 | 0.654 | 0.719 |
| KNN | 0.606 | 0.804 | 0.606 | 0.673 |
| Decision Tree | 0.603 | 0.827 | 0.603 | 0.666 |

XGBoost performed best overall and recalled 50% of diabetic respondents. Prediabetes (2% of the data) was the hardest class: no model separated it reliably from the other two, which reflects how little these self-reported indicators distinguish it.

![SHAP feature importance for the diabetes class](docs/shap_diabetes_class.png)

SHAP shows general health, the engineered health-risk score, BMI and the age–BMI interaction as the strongest drivers of a diabetes prediction.

**Unsupervised findings:** on a 50,000-respondent sample, K-Means (k = 3) and DBSCAN found only weakly separated segments (silhouette scores of 0.11 and 0.18), suggesting the population forms a continuum rather than distinct groups. Apriori mined 7,413 association rules linking risk factors such as high blood pressure, high cholesterol and poor general health.

## Approach

- **Data understanding and cleaning:** class balance, distributions, correlations and statistical tests; 23,899 exact duplicate rows removed (229,781 rows remain)
- **Feature engineering:** composite scores such as `Health_Risk_Score`, `Lifestyle_Score`, `Age_BMI_Risk` and `Total_Health_Days`, plus outlier analysis
- **Modelling:** Logistic Regression, Decision Tree, Random Forest, SVM, KNN and XGBoost with hyperparameter tuning
- **Explainability:** Recursive Feature Elimination (RFE) and SHAP
- **Segmentation:** K-Means with elbow and silhouette analysis, DBSCAN with an eps search, PCA for visualisation, and Apriori association rules

## Notebooks

Run them in order:

| Notebook | Contents |
|---|---|
| `01_data_understanding_EDA.ipynb` | Data understanding, EDA and cleaning (writes `Dataset_Cleaned.csv`) |
| `02_preprocessing_feature_engineering.ipynb` | Outlier analysis and feature engineering (writes `features.csv` and `clustering_data.csv`) |
| `03_classification.ipynb` | Model training, tuning, comparison, RFE and SHAP |
| `04_clustering_association_rules.ipynb` | Apriori, K-Means, DBSCAN and PCA |

The processed datasets (`Dataset_Cleaned.csv`, `features.csv`, `clustering_data.csv`) are included, so notebooks 02–04 run without the raw data. To run notebook 01, download the [CDC Diabetes Health Indicators dataset](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) (`diabetes_012_health_indicators_BRFSS2015.csv`) and save it as `CDC Diabetes Dataset.csv` in the repository root.

## Getting started

```bash
git clone https://github.com/adithinrajesh/diabetes_data_mining.git
cd diabetes_data_mining
```

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook
```

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn · SHAP · mlxtend · Matplotlib · Seaborn · SciPy · Jupyter
