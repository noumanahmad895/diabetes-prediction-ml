# 🩺 Diabetes Prediction Using Machine Learning

A machine learning classification project built with Python and Scikit-Learn to predict whether a patient has diabetes based on diagnostic medical measurements from the **Pima Indians Diabetes Dataset**.

---

## 📌 Project Overview
* **Objective:** Build an end-to-end binary classification pipeline to predict diabetes (`0` = No Diabetes, `1` = Diabetes) and identify the strongest clinical risk factors.
* **Tech Stack:** Python, Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn

---

## 📊 Dataset Features
The dataset contains **768 medical records** with 8 diagnostic input features and 1 target variable:
* **Pregnancies:** Number of times pregnant
* **Glucose:** Plasma glucose concentration
* **BloodPressure:** Diastolic blood pressure (mm Hg)
* **SkinThickness:** Triceps skin fold thickness (mm)
* **Insulin:** 2-Hour serum insulin (mu U/ml)
* **BMI:** Body mass index ($\text{weight in kg}/(\text{height in m})^2$)
* **DiabetesPedigreeFunction:** Genetic diabetes likelihood score
* **Age:** Age in years
* **Outcome:** Target class (`0` = Non-Diabetic, `1` = Diabetic)

---

## ⚙️ Methodology & Workflow
1. **Data Cleaning & Imputation:** Identified biologically invalid `0` values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`, converted them to `NaN`, and imputed missing entries using feature medians.
2. **Train-Test Split:** Partitioned data into **80% training** and **20% testing** sets.
3. **Feature Scaling:** Applied `StandardScaler` to normalize feature distributions prior to training. *(Note: Fitted strictly on training data to prevent data leakage).*
4. **Model Training:** Trained a **Logistic Regression** classifier chosen for its interpretability in healthcare diagnostics and strong baseline performance on structured tabular data.

---

## 🔍 Key Insights & Model Results

### Exploratory Data Analysis (EDA)
* **Strongest Predictors:** Correlation heatmaps and scatter plots confirmed that **Glucose** and **BMI** show the strongest positive correlation with diabetes outcomes.
* **Skewness & Outliers:** Box plots and histograms revealed heavy right-skewness and outliers in `Insulin` and `SkinThickness`, justifying median imputation over mean imputation.

### Test Set Performance Metrics

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **75%** (0.75) |
| **Precision** | **67%** (0.67) |
| **Recall** | **62%** (0.62) |
| **F1 Score** | **64%** (0.64) |

---

## 🚀 How to Run This Project
1. **Clone the repository:**
   ```bash
   git clone https://github.com/noumanahmad895/diabetes-prediction-ml.git
   cd diabetes-prediction-ml
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
3. **Run the notebook or script:**
   ```bash
   jupyter notebook
   ```

---

## 🔮 Future Improvements
* Compare baseline Logistic Regression against tree-based ensembles (**Random Forest**, **XGBoost**) and **SVM**.
* Optimize classification probability thresholds to boost **Recall** (minimizing false negatives in medical screening).
* Wrap the preprocessing and model steps inside a single Scikit-Learn `Pipeline`.

---

## 📚 References
* **Dataset:** [https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv)
