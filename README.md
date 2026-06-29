# Metrics and Logistic Regression - Diabetes Prediction
A machine learning project to predict diabetes risk in patients using health metrics, implementing data cleaning, preprocessing, and logistic regression to assist healthcare professionals in early diabetes detection.

## Objective
Problem: Healthcare providers manually identify at-risk diabetes patients using lab results and medical history, which is time-consuming and prone to human error.

Goal: Build a data-driven model that predicts the likelihood of diabetes based on patient health metrics (glucose levels, blood pressure, BMI, etc.) to enable early intervention and improve patient outcomes.

## Dataset
Source: Pima Indians Diabetes Database (from faraway package)

Rows: 768 patient records

### Features: 8 health metrics

pregnant: Number of times pregnant

glucose: Plasma glucose concentration (mg/dL)

bp: Diastolic blood pressure (mm Hg)

skin: Triceps skin fold thickness (mm)

insulin: 2-Hour serum insulin (mu U/ml)

bmi: Body mass index (kg/m²)

pedigree: Diabetes pedigree function

age: Age in years

Target: diabetes (0 = No Diabetes, 1 = Diabetes)

## Tools & Technologies
Python (3.8+), Pandas & NumPy, Scikit-learn, Matplotlib & Seaborn, Jupyter Notebook, Faraway

## Workflow
### 1. Data Cleaning
Converted target variable to integer format

Removed rows with unknown values (diabetes = 2)

Replaced impossible zero values with NaN (glucose, bp, skin, insulin, bmi)

Imputed missing values with column medians to preserve data distribution

### 2. Exploratory Data Analysis (EDA)
Examined dataset structure, shape, and data types

Checked for missing values and distributions

Analyzed target variable distribution (imbalanced: ~35% diabetes)

Generated statistical summaries of all features

### 3. Feature Engineering
Selected all 8 features as predictors

Defined diabetes as the target variable

Standardized features using StandardScaler (mean=0, std=1)

### 4. Model Building
Split data into training (80%) and testing (20%) sets with stratification

Implemented Logistic Regression with:

class_weight='balanced' to handle imbalanced data

max_iter=1000 for convergence

random_state=42 for reproducibility

### 5. Model Evaluation
Confusion Matrix: Visualized correct/incorrect predictions

Classification Report: Precision, Recall, F1-score for each class

ROC Curve & AUC: Assessed model discrimination ability

### 6. Insights
Data cleaning improved recall for diabetes detection (0.44 → 0.67)

Model detects 67% of diabetes cases but with 10% precision

AUC of 0.606 indicates the model is slightly better than random guessing

Feature importance: Glucose, BMI, and Age were strongest predictors

## Results
### Key Performance Metrics
#### Metric	Value	Interpretation
Accuracy	0.61	Model correct 61% of the time

Recall (Diabetes)	0.67	Catches 67% of actual diabetes cases

Precision (Diabetes)	0.10	10% of diabetes alerts are correct

F1-Score (Diabetes)	0.17	Poor balance between precision and recall

AUC	0.606	Slightly better than random guessing

Confusion Matrix
text
[[88 56]   ← 88 True Negatives, 56 False Positives
 [ 3  6]]  ← 3 False Negatives, 6 True Positives
 
## Main Findings
Data cleaning significantly improved recall: Replacing zeros with medians increased diabetes detection from 44% to 67%

Imbalanced dataset challenge: Few diabetes cases (9 in test set) made it difficult for the model to learn patterns

Trade-off identified: Higher recall leads to more false positives (56 cases wrongly flagged)

Clinical utility: Despite low precision, the model can serve as a screening tool to flag at-risk patients for further testing

## Business Insights
For Healthcare: The model can reduce manual workload by automating initial risk assessment

For Patients: Early detection enables timely intervention and better health outcomes

Actionable: Can prioritize patients who need immediate follow-up testing

Scalable: Pipeline can be extended to other chronic disease predictions

## Future Improvements
### Model Enhancements
Hyperparameter Tuning: Use GridSearchCV or RandomizedSearchCV to optimize model parameters

Ensemble Methods: Test Random Forest, XGBoost, or Gradient Boosting for better performance

Threshold Tuning: Adjust decision threshold to balance precision and recall based on clinical needs

Feature Selection: Identify and use only the most predictive features

### Data Improvements
Collect More Data: Larger dataset with more diabetes cases

Additional Features: Include lifestyle factors, family history, medications

External Validation: Test model on other diabetes datasets

Handling Missing Data: Try other imputation techniques (MICE, KNN imputation)
