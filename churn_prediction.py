# Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Set plot style
sns.set(style='whitegrid')
## Deliverable 1: Data Exploration and Preprocessing

# Step 2: Load Data
try:
    df = pd.read_excel('data_file.csv')
    print("Data loaded successfully!")
    print(df.head())
except FileNotFoundError:
    print("Error: 'data_file.csv' not found.")
    print("Please make sure the file is in the same directory as this notebook.")

# Step 3: Initial Data Analysis
print("--- Data Info ---")
df.info()

print("\n--- Data Description (Numeric) ---")
print(df.describe())

# Step 4: Data Cleaning

# 1. Handle 'TotalCharges'
# Convert to numeric, coercing errors (like empty strings) to NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# 2. Handle Missing Values
print(f"Missing values BEFORE handling:\n{df.isnull().sum()}")

# 'TotalCharges' now has NaNs. Let's inspect these rows.
# These are typically new customers with tenure = 0, where TotalCharges is not applicable.
print("\nRows with missing TotalCharges:")
print(df[df['TotalCharges'].isnull()][['customerID', 'tenure', 'TotalCharges']])

# For this project, the simplest approach is to drop these few rows.
df.dropna(inplace=True)

print(f"\nMissing values AFTER handling:\n{df.isnull().sum()}")

# 3. Drop 'customerID' as it's just an identifier
df.drop('customerID', axis=1, inplace=True)

# 4. Convert target variable 'Churn' to binary (1 for Yes, 0 for No)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print("\nData cleaned. 'TotalCharges' is now numeric, NaNs are dropped, and 'Churn' is encoded.")
print(f"Remaining data shape: {df.shape}")

# EDA 1: Target Variable Distribution (Churn)
plt.figure(figsize=(6, 4))
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution (0 = No, 1 = Yes)')
plt.show()

print(df['Churn'].value_counts(normalize=True))

# EDA 2: Numeric Features vs. Churn
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for i, col in enumerate(numeric_features):
    sns.histplot(data=df, x=col, hue='Churn', kde=True, ax=axes[i], multiple="stack")
    axes[i].set_title(f'{col} by Churn')
plt.tight_layout()
plt.show()

# EDA 3: Categorical Features vs. Churn
# Let's check a few important ones: Contract, PaymentMethod, InternetService
categorical_features = ['Contract', 'PaymentMethod', 'InternetService']

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
for i, col in enumerate(categorical_features):
    sns.countplot(x=col, hue='Churn', data=df, ax=axes[i])
    axes[i].set_title(f'{col} vs. Churn')
    axes[i].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()

# Step 5: Define Features (X) and Target (y)
X = df.drop('Churn', axis=1)
y = df['Churn']

# Step 6: Identify Numeric and Categorical Columns
# (Excluding the target 'Churn' and already-dropped 'customerID')
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
# 'SeniorCitizen' is technically numeric (0/1) but it's categorical. Let's fix that.
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_cols = X.select_dtypes(include=['object', 'int64']).columns.tolist()
categorical_cols.remove('tenure') # 'tenure' is numeric

print(f"Numeric columns: {numeric_cols}")
print(f"Categorical columns: {categorical_cols}")

# Step 7: Create Preprocessing Pipeline
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore', drop='first')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# Step 8: Split Data into Training and Testing Sets
# We use stratify=y to ensure the train and test sets have a similar churn ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Step 9: Create and Train the Logistic Regression Pipeline
# Create the full pipeline
lr_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42))
])

# Train the model
lr_pipeline.fit(X_train, y_train)

# Step 10: Evaluate the Logistic Regression Model
y_pred_lr = lr_pipeline.predict(X_test)

print("--- Logistic Regression Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

# Plot confusion matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_lr, display_labels=['No Churn', 'Churn'])
disp.plot()
plt.title("Logistic Regression Confusion Matrix")
plt.show()

# Step 11: Create and Train the Random Forest Pipeline
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
])

# Define a parameter grid for tuning
# Note: This is a small grid to run quickly. For a real project, you'd try more options.
param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [10, 20, None],
    'classifier__min_samples_leaf': [1, 2]
}

# Use F1-score for scoring because the dataset is imbalanced
grid_search = GridSearchCV(
    estimator=rf_pipeline, 
    param_grid=param_grid, 
    cv=3, 
    scoring='f1', 
    verbose=1
)

# Train the grid search
print("Starting GridSearchCV for Random Forest...")
grid_search.fit(X_train, y_train)

print(f"\nBest parameters found: {grid_search.best_params_}")

# Get the best model
best_rf_model = grid_search.best_estimator_

# Step 12: Evaluate the Best Random Forest Model
y_pred_rf = best_rf_model.predict(X_test)

print("\n--- Random Forest (Tuned) Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# Plot confusion matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=['No Churn', 'Churn'])
disp.plot()
plt.title("Random Forest Confusion Matrix")
plt.show()

# Step 13: Extract Insights from Logistic Regression

# Get feature names from the OneHotEncoder
cat_features = lr_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
# Combine with numeric feature names
all_features = np.concatenate([numeric_cols, cat_features])

# Get coefficients from the model
coefficients = lr_pipeline.named_steps['classifier'].coef_[0]

# Create a DataFrame of features and their coefficients
coeff_df = pd.DataFrame({
    'Feature': all_features,
    'Coefficient': coefficients
}).sort_values(by='Coefficient', ascending=False)

print("--- Top Features Influencing Churn (Logistic Regression) ---")

print("\nTop 5 Features INCREASING Churn Risk (Positive Coeff):")
print(coeff_df.head(5))

print("\nTop 5 Features DECREASING Churn Risk (Negative Coeff):")
print(coeff_df.tail(5).sort_values(by='Coefficient', ascending=True))

# Plot the top/bottom 10 features
plt.figure(figsize=(10, 8))
top_10 = coeff_df.head(10)
bottom_10 = coeff_df.tail(10)
top_bottom_10 = pd.concat([top_10, bottom_10])
sns.barplot(x='Coefficient', y='Feature', data=top_bottom_10, palette='coolwarm')
plt.title('Top Feature Importance for Churn')
plt.show()

# Step 14: Save the Final Model
final_model = lr_pipeline
model_filename = 'final_churn_model.pkl'

joblib.dump(final_model, model_filename)

print(f"Model saved to {model_filename}")

# Step 15: Load Model and Predict on New Data

# This simulates a new request. We load the model from the file.
loaded_model = joblib.load(model_filename)
print("Model loaded successfully.")

# Create some new sample data
# The data MUST have the same columns as the original X_train (before preprocessing)
new_data = pd.DataFrame({
    'gender': ['Female', 'Male'],
    'SeniorCitizen': [0, 1],
    'Partner': ['Yes', 'No'],
    'Dependents': ['No', 'No'],
    'tenure': [1, 12],
    'PhoneService': ['No', 'Yes'],
    'MultipleLines': ['No phone service', 'No'],
    'InternetService': ['DSL', 'Fiber optic'],
    'OnlineSecurity': ['No', 'No'],
    'OnlineBackup': ['Yes', 'No'],
    'DeviceProtection': ['No', 'Yes'],
    'TechSupport': ['No', 'No'],
    'StreamingTV': ['No', 'Yes'],
    'StreamingMovies': ['No', 'Yes'],
    'Contract': ['Month-to-month', 'Month-to-month'],
    'PaperlessBilling': ['Yes', 'Yes'],
    'PaymentMethod': ['Electronic check', 'Mailed check'],
    'MonthlyCharges': [29.85, 90.05],
    'TotalCharges': [29.85, 1100.0]
})

print("\n--- New Customer Data ---")
print(new_data)

# Get predictions
new_predictions = loaded_model.predict(new_data)
new_probabilities = loaded_model.predict_proba(new_data)

# Display results
for i, prediction in enumerate(new_predictions):
    churn_prob = new_probabilities[i][1] # Probability of churn (class 1)
    print(f"\nCustomer {i+1}:")
    print(f"  Prediction: {'WILL CHURN' if prediction == 1 else 'WILL NOT CHURN'}")
    print(f"  Churn Probability: {churn_prob:.2%}")
    