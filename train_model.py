import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# ==========================================
# 1. Data Loading
# ==========================================
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 
           'DiabetesPedigreeFunction', 'Age', 'Outcome']
# Note: The original dataset has 9 columns, looking at the source to confirm column names
# The source has 8 attributes + class. 
# 1. Number of times pregnant
# 2. Plasma glucose concentration
# 3. Diastolic blood pressure
# 4. Triceps skin fold thickness
# 5. 2-Hour serum insulin
# 6. Body mass index
# 7. Diabetes pedigree function
# 8. Age
# 9. Class variable (0 or 1)

columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 
           'DiabetesPedigreeFunction', 'Age', 'Outcome']

print("Loading dataset from URL...")
df = pd.read_csv(url, names=columns)

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# ==========================================
# 2. Data Exploration
# ==========================================
print("\n--- Data Exploration ---")
print(f"Shape of X: {X.shape}")
print(f"Shape of y: {y.shape}")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Description:")
print(df.describe())

print("\nClass Distribution:")
print(y.value_counts())

is_balanced = "Balanced" if abs(y.value_counts()[0] - y.value_counts()[1]) < (0.1 * len(y)) else "Imbalanced"
print(f"Dataset Balance Status: {is_balanced}")


# ==========================================
# 3. Data Cleaning
# ==========================================
print("\n--- Data Cleaning ---")
# Replace invalid zero values with median
# Zero is invalid for these columns because a living human cannot have 0 glucose, BP, skin thickness, insulin or BMI.
invalid_zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in invalid_zero_cols:
    # Replace 0 with NaN to calculate median correctly (ignoring 0s)
    df[col] = df[col].replace(0, np.nan)
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"Replaced invalid zeros in {col} with median: {median_val}")

# Update X after cleaning
X = df.drop('Outcome', axis=1)


# ==========================================
# 4. Preprocessing
# ==========================================
print("\n--- Preprocessing ---")
# Standard Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Applied StandardScaler.")

# Stratified Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Stratified Split (80/20) - Train shape: {X_train.shape}, Test shape: {X_test.shape}")


# ==========================================
# 5. PCA Analysis
# ==========================================
print("\n--- PCA Analysis ---")
pca = PCA()
pca.fit(X_train)

cumsum = np.cumsum(pca.explained_variance_ratio_)
n_95 = np.argmax(cumsum >= 0.95) + 1
n_99 = np.argmax(cumsum >= 0.99) + 1

print(f"Components required for 95% variance: {n_95}")
print(f"Components required for 99% variance: {n_99}")

# Apply PCA with 95% variance
pca_final = PCA(n_components=n_95)
X_train_pca = pca_final.fit_transform(X_train)
X_test_pca = pca_final.transform(X_test)

print(f"Explained Variance Ratios (Selected {n_95} components): {pca_final.explained_variance_ratio_}")
print(f"Total Explained Variance: {np.sum(pca_final.explained_variance_ratio_):.4f}")


# ==========================================
# 6. Model Training & Evaluation
# ==========================================
print("\n--- Model Training & Evaluation (on PCA data) ---")

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

best_model_name = ""
best_accuracy = 0
best_model_obj = None

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_pca, y_train)
    y_pred = model.predict(X_test_pca)
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"{name} Accuracy: {acc:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    
    if acc > best_accuracy:
        best_accuracy = acc
        best_model_name = name
        best_model_obj = model

# ==========================================
# 7. Model Selection
# ==========================================
print("\n--- Best Model Selection ---")
print(f"Selected Best Model: {best_model_name}")
print(f"Reason: Highest Test Accuracy ({best_accuracy:.4f})")

# ==========================================
# 8. Save Artifacts
# ==========================================
print("\n--- Saving Artifacts ---")
joblib.dump(best_model_obj, 'diabetes_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(pca_final, 'pca.pkl')
print("Saved: diabetes_model.pkl, scaler.pkl, pca.pkl")
