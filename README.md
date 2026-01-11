# Diabetes Prediction System using PCA & Machine Learning
### Final Lab Project - Binary Classification

## 1. Project Overview
This project serves as a complete binary classification pipeline for the **Pima Indians Diabetes Dataset**. It demonstrates a full Data Science workflow including Data Cleaning, Exploratory Data Analysis, Feature Engineering (Scaling & PCA), Model Training, and Deployment using Streamlit.

**Objective**: Predict whether a patient is Diabetic (1) or Non-Diabetic (0) based on 8 diagnostic measures.

## 2. Dataset Description
*   **Source**: [Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)
*   **Target**: `Outcome` (0 or 1).
*   **Features**:
    1.  Pregnancies
    2.  Glucose
    3.  BloodPressure
    4.  SkinThickness
    5.  Insulin
    6.  BMI
    7.  DiabetesPedigreeFunction
    8.  Age

## 3. Implementation Steps

### A. Preprocessing (`train_model.py`)
1.  **Data Loading**: Raw CSV loaded with medical column names.
2.  **Cleaning**: Values of `0` in Glucose, BP, Skin, Insulin, and BMI are medically impossible. These were treated as missing values and imputed with the **Median**.
3.  **Scaling**: `StandardScaler` was applied to normalize features (Mean=0, Std=1), which is critical before PCA.
4.  **Split**: 80/20 Stratified Split ensures the class ratio (Diabetic vs Non-Diabetic) is preserved in training and testing sets.

### B. PCA (Principal Component Analysis)
*   Dimensionality reduction was applied to remove noise and multicollinearity.
*   We analyzed variance and preserved **95% of the variance**.
*   This reduced the feature space while retaining the most critical information.

### C. Modeling & Selection
We trained three models on the PCA-transformed data:
1.  **Decision Tree**: Basic baseline.
2.  **Random Forest**: Ensemble method to reduce overfitting.
3.  **Support Vector Machine (SVM)**: Effective in high-dimensional spaces.

**Best Model**: The script automatically selects the model with the highest Test Accuracy and saves it as `diabetes_model.pkl`.

## 4. How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train Model
Run the training script to generate artifacts (`.pkl` files) and view analysis.
```bash
python train_model.py
```
*Expected Output*: Accuracy scores, Confusion Matrices, and "Saved: diabetes_model.pkl..."

### Step 3: Run Application (Deployment)
Launch the Streamlit dashboard locally.
```bash
streamlit run app.py
```
*Note: Local Streamlit execution is validated as a deployment method for this lab exam.*

## 5. Viva / Exam Questions (One-Liners)

**Q: Why PCA before Machine Learning?**
*A: To reduce dimensionality, remove correlations (multicollinearity) between features, and filter out noise, often improving model performance and speed.*

**Q: Why scaling before PCA?**
*A: PCA seeks to maximize variance. If features have different scales (e.g., Insulin vs Age), PCA will be biased towards larger scales. StandardScaler ensures equal contribution.*

**Q: Why Stratified Split?**
*A: It ensures that the training and test sets have the same proportion of Diabetic vs Non-Diabetic cases, preventing bias in evaluation.*

**Q: Why Random Forest / SVM performed better?**
*A: Random Forest reduces variance (overfitting) via averaging multiple trees. SVM finds the optimal hyperplane margin. Both generalize better than a single Decision Tree.*

**Q: Is this model deployed?**
*A: Yes, it is deployed locally using Streamlit, which serves an interactive UI for real-time predictions.*

**Q: Difference between `train_model.py` and `app.py`?**
*A: `train_model.py` handles backend logic (learning, training, saving). `app.py` handles frontend logic (loading, interface, predicting).*
