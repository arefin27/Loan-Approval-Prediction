# Loan Approval Prediction

## Project Overview
This project aims to predict loan approval decisions for applicants using machine learning. The dataset contains applicant information such as income, loan amount, credit history, and other demographic and financial details. The objective is to build accurate predictive models that can classify whether a loan will be approved (`Loan_Status = 1`) or not (`Loan_Status = 0`).

---

## Dataset
- **Training Set:** `train.csv` – contains both features and target variable (`Loan_Status`).
- **Test Set:** `test.csv` – contains features only; used for making predictions.

**Key Features:**
- `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`
- `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`
- `Credit_History`, `Property_Area`

---

## Libraries Used
- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`, `plotly.express`
- **Machine Learning:** `scikit-learn`, `xgboost`
---

## Steps Performed

### 1. Data Exploration
- Checked dataset shape, columns, and info.
- Conducted **univariate analysis** for target and independent variables.
- Visualized distributions with bar charts, histograms, and boxplots.
- Explored **bivariate relationships** between features and target.

### 2. Data Preprocessing
- Filled missing values using **mode** (categorical) and **median** (numerical).
- Applied **log transformation** to reduce skewness for `LoanAmount` and `total_income`.
- Created new features:
  - `total_income` = `ApplicantIncome` + `CoapplicantIncome`
  - `total_income_log` = log of `total_income`
  - `EMI` = `LoanAmount / Loan_Amount_Term`
  - `balance_income` = `total_income - EMI*1000`
- Dropped highly correlated or redundant features to reduce multicollinearity.

### 3. Model Development
- Models trained using **Stratified K-Fold Cross Validation** (5 folds):
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - Random Forest + GridSearchCV
  - XGBoost
  - XGBoost + GridSearchCV
- Pipeline and standard scaling used for Logistic Regression.
- Hyperparameter tuning applied using **GridSearchCV** for Random Forest and XGBoost.

### 4. Model Evaluation
- Evaluated using **Average Mean Validation Accuracy**, and confusion matrices.
- Feature importance analyzed for all tree-based models.
- XGBoost + GridSearchCV identified as the best model (**80.8% accuracy**).

### 5. Visualization
- Plotted:
  - Feature distributions
  - Categorical vs target (stacked bar plots)
  - Numerical vs target (binned bar plots)
  - Correlation heatmap
  - ROC curves
  - Feature importance comparison using **Plotly bar chart**


---

## Key Insights
- **Credit_History** is the most important feature for loan approval across all tree-based models.
- Feature engineering improved predictive performance, especially `total_income_log` and `balance_income`.
- Ensemble models with hyperparameter tuning (XGBoost + GridSearchCV, Random Forest + GridSearchCV) outperform simple models.
- Applicants with higher total income and credit history of 1 are more likely to have loans approved.

---

## Conclusion
- The project demonstrates how data preprocessing, feature engineering, and model optimization can significantly improve predictive performance.
- **Best model:** XGBoost + GridSearchCV with average mean validation accuracy of 0.808.
- Ensemble tree-based methods with careful tuning are highly effective for structured financial data.

---

## How to Run
1. Install dependencies:  
```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn xgboost 