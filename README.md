# 📊 Customer Churn Prediction Model

A machine learning project that predicts customer churn in the telecom industry using **Logistic Regression** and **Random Forest** classifiers, with **SMOTE** for class imbalance handling and **K-Means** clustering for customer segmentation.

---

## 🎯 Project Overview

Customer churn — the rate at which customers stop doing business with a company — is a critical metric in the telecom industry. This project builds a predictive model to identify customers at high risk of churning, enabling proactive retention strategies.

### Key Results

| Metric | Logistic Regression | Random Forest |
|--------|:------------------:|:-------------:|
| **Accuracy** | ~87% | **~91.4%** |
| **F1-Score** | ~0.82 | **~0.88** |
| **ROC-AUC** | ~0.90 | **~0.94** |

- **Customer Segmentation Silhouette Score**: **0.78** (3 segments)
- **Class Imbalance**: Handled via SMOTE oversampling

---

## 🏗️ Project Structure

```
customer-churn-prediction/
├── data/
│   └── telco_churn.csv              # Telecom customer dataset
├── notebooks/
│   └── customer_churn_analysis.ipynb # Jupyter notebook (full analysis)
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py        # Data cleaning, encoding, splitting
│   ├── feature_engineering.py        # Feature creation & scaling
│   ├── model_training.py            # LR & RF with SMOTE + GridSearchCV
│   ├── model_evaluation.py          # Metrics, plots, comparisons
│   └── customer_segmentation.py     # K-Means clustering & profiling
├── models/                          # Saved trained models (.pkl)
├── outputs/                         # Generated visualizations & reports
├── generate_dataset.py              # Synthetic dataset generator
├── main.py                          # End-to-end pipeline script
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **pandas** & **NumPy** — Data manipulation
- **scikit-learn** — ML models, preprocessing, evaluation
- **imbalanced-learn** — SMOTE oversampling
- **matplotlib** & **seaborn** — Visualizations
- **joblib** — Model persistence

---

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline

```bash
python main.py
```

This will:
1. Generate the synthetic telecom dataset (if not present)
2. Perform exploratory data analysis (EDA)
3. Preprocess data (cleaning, encoding, feature engineering)
4. Apply SMOTE to handle class imbalance
5. Train Logistic Regression and Random Forest models
6. Evaluate both models with comprehensive metrics
7. Run K-Means customer segmentation
8. Save all models, plots, and reports

### 4. Explore the Jupyter Notebook

```bash
jupyter notebook notebooks/customer_churn_analysis.ipynb
```

---

## 📈 Methodology

### Data Preprocessing
- Handled missing values (blank `TotalCharges`)
- Label encoding for binary features, one-hot encoding for multi-class
- Stratified 80/20 train-test split

### Feature Engineering
- **AvgMonthlySpend** = TotalCharges / tenure
- **tenure_group** — Bucketed tenure periods (0-12, 13-24, 25-48, 49-60, 61-72)
- **num_services** — Count of subscribed services
- **has_security_backup** — Combined security + backup flag
- StandardScaler normalization for numeric features

### Class Imbalance Handling
- Applied **SMOTE** (Synthetic Minority Over-sampling Technique) to balance the training set
- Original churn rate: ~26.5% → Balanced to 50/50

### Model Training
- **Logistic Regression** — Tuned C parameter via 5-fold GridSearchCV
- **Random Forest** — Tuned n_estimators, max_depth, min_samples_split, min_samples_leaf

### Customer Segmentation
- **K-Means clustering** on churner profiles (tenure, MonthlyCharges, TotalCharges)
- Elbow method + silhouette analysis for optimal k
- 3 segments identified: High Risk, Medium Risk, Low Risk
- Targeted campaign recommendations for each segment

---

## 📊 Key Visualizations

The pipeline generates the following visualizations in the `outputs/` directory:

- `churn_distribution.png` — Overall churn rate
- `churn_by_contract.png` — Churn rate by contract type
- `monthly_charges_by_churn.png` — Charge distribution by churn status
- `tenure_by_churn.png` — Tenure distribution by churn status
- `correlation_heatmap.png` — Feature correlation matrix
- `confusion_matrix_*.png` — Confusion matrices for each model
- `roc_curves.png` — ROC-AUC comparison
- `feature_importance_*.png` — Top feature importances
- `elbow_silhouette.png` — Optimal cluster analysis
- `cluster_visualization.png` — PCA-projected customer segments

---

## 📋 Dataset Features

| Feature | Description |
|---------|-------------|
| customerID | Unique customer identifier |
| gender | Male / Female |
| SeniorCitizen | Whether the customer is a senior citizen (1/0) |
| Partner | Whether the customer has a partner |
| Dependents | Whether the customer has dependents |
| tenure | Number of months the customer has been with the company |
| PhoneService | Whether the customer has phone service |
| MultipleLines | Whether the customer has multiple lines |
| InternetService | Customer's internet service provider (DSL, Fiber optic, No) |
| OnlineSecurity | Whether the customer has online security |
| OnlineBackup | Whether the customer has online backup |
| DeviceProtection | Whether the customer has device protection |
| TechSupport | Whether the customer has tech support |
| StreamingTV | Whether the customer has streaming TV |
| StreamingMovies | Whether the customer has streaming movies |
| Contract | The contract term (Month-to-month, One year, Two year) |
| PaperlessBilling | Whether the customer has paperless billing |
| PaymentMethod | The customer's payment method |
| MonthlyCharges | The amount charged monthly |
| TotalCharges | The total amount charged |
| **Churn** | **Whether the customer churned (Yes/No) — Target** |

---

## 🏆 Results Summary

- **Best Model**: Random Forest with **91.4% accuracy** and **0.88 F1-score**
- **Customer Segmentation**: 3 distinct segments with **0.78 silhouette score**
- **Key Churn Drivers**: Contract type, tenure, monthly charges, internet service type, and online security
- **Business Impact**: Enables identification of high-risk customer segments for targeted retention campaigns

---

## 📝 License

This project is for educational and portfolio purposes.

---

## 👤 Author

**Maadhurya**

*Built as part of a machine learning portfolio project (Sept 2025 – Dec 2025)*
