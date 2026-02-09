# 📊 Customer Churn Prediction Project

This project focuses on predicting customer attrition (**churn**) in the telecommunications industry using **Machine Learning** techniques. It covers an end-to-end data science workflow including data cleaning, exploratory data analysis (EDA), model training, and deployment preparation.

## 🛠️ Tech Stack & Libraries

* **Python 3.x**
* **Pandas & NumPy**: For data manipulation and numerical analysis.
* **Matplotlib & Seaborn**: For statistical data visualization and EDA.
* **Scikit-Learn**: For preprocessing (Pipeline, ColumnTransformer), model training, and evaluation.
* **Joblib**: For model serialization and persistence.

## 🚀 Project Workflow

1.  **Data Ingestion & Cleaning:** Handled data type conversions (e.g., `TotalCharges`), managed missing values, and removed non-predictive features like `customerID`.
2.  **Exploratory Data Analysis (EDA):** Analyzed target distribution and the relationship between churn and features like contract type and monthly charges.
3.  **Preprocessing Pipeline:** Built a robust pipeline using `StandardScaler` for numeric scaling and `OneHotEncoder` for categorical encoding.
4.  **Modeling:** * **Logistic Regression:** Used as a baseline model with coefficient analysis.
    * **Random Forest:** Optimized via `GridSearchCV` to find the best hyperparameters.
5.  **Evaluation:** Models were evaluated using Accuracy, F1-Score, and Confusion Matrices.

## 📈 Key Insights

Based on the Logistic Regression analysis, the top factors increasing churn risk are:
* **Month-to-month contracts.**
* **High Monthly Charges.**
* **Fiber Optic internet service.**
