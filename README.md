# 🚢 Titanic Survival Prediction — Machine Learning Project

<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/RMS_Titanic_3.jpg/320px-RMS_Titanic_3.jpg" alt="RMS Titanic" width="480"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-1.x-red" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen" />
</p>

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Dataset Description](#-dataset-description)
4. [Project Structure](#-project-structure)
5. [Tech Stack](#-tech-stack)
6. [Installation & Setup](#-installation--setup)
7. [Notebook Walkthrough](#-notebook-walkthrough)
8. [Feature Engineering](#-feature-engineering)
9. [Models Used](#-models-used)
10. [Results & Performance](#-results--performance)
11. [Key Insights](#-key-insights)
12. [How to Run Predictions](#-how-to-run-predictions)
13. [Next Steps](#-next-steps)
14. [License](#-license)

---

## 🌊 Project Overview

This project builds an **end-to-end Machine Learning pipeline** to predict whether a passenger aboard the RMS Titanic survived the disaster on **April 15, 1912**. The Titanic sank after colliding with an iceberg, killing 1,502 out of 2,224 passengers and crew.

The goal is to use passenger features such as age, sex, ticket class, and family size to train classification models that accurately predict survival outcomes.

> This is one of the most iconic beginner-to-intermediate ML projects and is the flagship competition on [Kaggle](https://www.kaggle.com/c/titanic).

---

## 🎯 Problem Statement

**Binary Classification:** Predict survival (1) or death (0) for each passenger.

```
Input  → Passenger features (age, sex, class, fare, family, embarkation …)
Output → Survived: 0 (No) | 1 (Yes)
```

---

## 📊 Dataset Description

The dataset is loaded directly from the **Seaborn built-in Titanic dataset** — no external file download needed.

| Column | Type | Description |
|---|---|---|
| `survived` | int | **Target** — 0 = No, 1 = Yes |
| `pclass` | int | Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| `sex` | str | Gender (male / female) |
| `age` | float | Age in years |
| `sibsp` | int | # of siblings / spouses aboard |
| `parch` | int | # of parents / children aboard |
| `fare` | float | Passenger fare (USD) |
| `embarked` | str | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |
| `class` | str | Ticket class (First / Second / Third) |
| `who` | str | Man / Woman / Child |
| `deck` | str | Cabin deck (A–G, high missingness) |

**Dataset Size:** ~891 rows × 15 columns  
**Missing Values:** `age` (~20%), `deck` (~77%), `embarked` (<1%)

---

## 📁 Project Structure

```
titanic-survival-prediction/
│
├── 📓 Titanic_Survival_Prediction.ipynb   ← Main notebook (complete pipeline)
├── 📄 README.md                           ← You are here
├── 💾 titanic_best_rf_model.pkl           ← Saved best model (generated on run)
└── 📦 requirements.txt                    ← Python dependencies
```

---

## 🛠 Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.8+ |
| **Data Manipulation** | Pandas, NumPy |
| **Visualisation** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Hyperparameter Tuning** | GridSearchCV |
| **Model Persistence** | Joblib |
| **Notebook** | Jupyter Notebook / JupyterLab |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/titanic-survival-prediction.git
cd titanic-survival-prediction
```

### 2. Create a Virtual Environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt`:**

```
numpy>=1.23.0
pandas>=1.5.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
xgboost>=1.7.0
joblib>=1.2.0
jupyter>=1.0.0
ipykernel>=6.0.0
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook Titanic_Survival_Prediction.ipynb
```

> **No CSV file needed.** The dataset is loaded automatically via `seaborn.load_dataset('titanic')`.

---

## 📖 Notebook Walkthrough

The notebook is organized into **12 sequential sections**:

```
Section 1  → Import Libraries
Section 2  → Load Dataset
Section 3  → Exploratory Data Analysis (EDA)
Section 4  → Feature Engineering & Preprocessing
Section 5  → Train / Test Split (80/20 stratified)
Section 6  → Model Training & Evaluation
Section 7  → Model Comparison Table
Section 8  → Confusion Matrices (all models)
Section 9  → ROC Curves (all models)
Section 10 → Feature Importance (Random Forest)
Section 11 → Hyperparameter Tuning (GridSearchCV)
Section 12 → Predict on Custom / New Passengers
Section 13 → Save & Load Best Model (.pkl)
Section 14 → Summary & Key Insights
```

---

## 🔧 Feature Engineering

Raw features are transformed into a richer set before model training:

| Engineered Feature | Description | Source |
|---|---|---|
| `family_size` | sibsp + parch + 1 | Combined family aboard |
| `is_alone` | 1 if family_size == 1 | Solo traveller flag |
| `age_band` | 0–4 bins (child→senior) | Age grouped |
| `fare_log` | log(1 + fare) | Reduces fare skewness |
| `sex` | Label encoded (0/1) | Female=0, Male=1 |
| `embarked` | Label encoded (0/1/2) | S / C / Q |

**Dropped columns:** `alive`, `who`, `adult_male`, `deck`, `embark_town`, `class`  
(Either leaky, redundant, or too sparse.)

---

## 🤖 Models Used

| Model | Type | Key Hyperparameters |
|---|---|---|
| **Logistic Regression** | Linear | `max_iter=1000`, scaled inputs |
| **Random Forest** | Ensemble (Bagging) | `n_estimators=300`, `max_depth=tuned` |
| **Gradient Boosting** | Ensemble (Boosting) | `n_estimators=200`, `lr=0.05` |
| **XGBoost** | Optimised Boosting | `n_estimators=300`, `lr=0.05` |

All models are evaluated with **5-fold cross-validation** plus held-out test scores.

---

## 📈 Results & Performance

> Actual numbers may vary slightly due to random state; below are representative benchmarks.

| Model | Test Accuracy | ROC-AUC | 5-Fold CV Acc |
|---|---|---|---|
| Logistic Regression | ~80% | ~0.86 | ~80% |
| Random Forest | ~82% | ~0.88 | ~82% |
| **Tuned Random Forest** ⭐ | **~83%** | **~0.89** | **~83%** |
| Gradient Boosting | ~82% | ~0.88 | ~82% |
| XGBoost | ~82% | ~0.88 | ~82% |

**Best model:** Tuned Random Forest (GridSearchCV)  
**Saved to:** `titanic_best_rf_model.pkl`

### Evaluation Metrics Explained

| Metric | What it Measures |
|---|---|
| **Accuracy** | % of correct predictions overall |
| **ROC-AUC** | Ability to distinguish survivors from non-survivors (1.0 = perfect) |
| **Confusion Matrix** | True positives, false positives, true negatives, false negatives |
| **Precision / Recall** | Exactness and completeness per class |

---

## 💡 Key Insights

1. **Sex is the strongest predictor** — Women survived at ~74% vs men at ~19%.
2. **Passenger class matters** — 1st class passengers had 3× higher survival than 3rd class.
3. **Children (age 0–12) had priority** — Reflected in the "women and children first" policy.
4. **Fare (log-scaled) is informative** — Higher fare correlates strongly with 1st class and survival.
5. **Family size has a sweet spot** — Solo travellers and very large families (5+) fared worst.
6. **Embarkation port has mild effect** — Cherbourg passengers slightly better off (more 1st class).

---

## 🔮 How to Run Predictions

After training, you can predict survival for any passenger:

```python
import joblib, pandas as pd, numpy as np

model = joblib.load('titanic_best_rf_model.pkl')

new_passenger = pd.DataFrame({
    'pclass'      : [1],
    'sex'         : [0],       # 0 = female
    'sibsp'       : [1],
    'parch'       : [0],
    'embarked'    : [0],       # 0 = Cherbourg
    'family_size' : [2],
    'is_alone'    : [0],
    'age_band'    : [2],       # adult (18–35)
    'fare_log'    : [4.5],
})

prediction   = model.predict(new_passenger)[0]
probability  = model.predict_proba(new_passenger)[0][1]

print(f"Survived: {'✅ Yes' if prediction == 1 else '❌ No'}")
print(f"Survival Probability: {probability:.1%}")
```

---

## 🚀 Next Steps

- [ ] **SHAP Values** — Explain individual predictions with Shapley values
- [ ] **Voting / Stacking Ensemble** — Combine all models for higher accuracy
- [ ] **Streamlit App** — Deploy an interactive web predictor
- [ ] **FastAPI Endpoint** — Serve predictions via REST API
- [ ] **Kaggle Submission** — Submit predictions to the official competition
- [ ] **Deep Learning** — Try a simple neural network with PyTorch / TensorFlow

---

## 📜 License

This project is licensed under the **MIT License** — free to use, modify, and distribute.

---

<p align="center">
  Made with ❤️ | Titanic Survival Prediction ML Project
</p>
