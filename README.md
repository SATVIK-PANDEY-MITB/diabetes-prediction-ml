# Diabetes Prediction Model Optimization

## Project Overview
This project focuses on building and optimizing machine learning models for diabetes prediction using the **Pima Indians Diabetes Database** (`diabetes.csv`). The main goal was to achieve high accuracy by applying robust data preprocessing, exploring various classification algorithms, and fine-tuning their hyperparameters.

## Dataset
The **Pima Indians Diabetes Database**, originally from the National Institute of Diabetes and Digestive and Kidney Diseases, contains diagnostic measurements for 768 female patients of Pima Indian heritage, aged 21 and above. It includes 8 medical predictor features (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`) and a binary target variable, `Outcome` (1 = diabetic, 0 = non-diabetic).

## Methodology
The analysis followed a comprehensive machine learning workflow:

1. **Data Loading & Initial Exploration**: The Pima Indians Diabetes dataset (`diabetes.csv`) was loaded into a pandas DataFrame. Initial exploration included checking the first/last rows, shape, data types, and descriptive statistics.
2. **Data Preprocessing & Cleaning**:
   - **Missing Value Handling**: Zero values in 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', and 'BMI' were identified as missing and replaced with `NaN`. These `NaN` values were then imputed using the median of their respective columns.
   - **Outlier Treatment**: Outliers in 'Pregnancies', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', and 'Age' were handled using quantile-based clipping (initially 0.05–0.95, then refined to 0.21–0.80 for 'SkinThickness' and 'Insulin'). Box plots were used to visualize distributions and outlier handling.
   - **Feature Scaling**: `StandardScaler` was applied to normalize the features, which is crucial for many machine learning algorithms.
3. **Model Exploration & Optimization**: Several classification models were evaluated and tuned:
   - **Gaussian Naive Bayes**: Initial model, then re-evaluated with scaled data.
   - **Logistic Regression**: Implemented with scaled data.
   - **Random Forest Classifier**: Tuned using `GridSearchCV`.
   - **XGBoost Classifier**: Initial implementation, then tuned extensively using `GridSearchCV` and `RandomizedSearchCV`.
   - **LightGBM Classifier**: Initial implementation, then tuned using `GridSearchCV`.

## Best Performing Model
After thorough experimentation and hyperparameter tuning, the **XGBoost Classifier** (tuned via `GridSearchCV`) achieved the highest accuracy for this dataset.

- **Best Accuracy on Test Data**: **83.12%**
- **Tuning Method**: `GridSearchCV`
- **Key Parameters**: `colsample_bytree=1.0`, `learning_rate=0.1`, `max_depth=5`, `n_estimators=50`, `subsample=0.9`

## Requirements
```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
lightgbm
```
Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm
```

## Usage
1. Place `diabetes.csv` in the working directory (update the file path in the notebook if needed).
2. Run `Diabetes_Prediction_Analysis.ipynb` top to bottom in Jupyter or Google Colab.

## Conclusion
This project successfully developed an optimized machine learning model for diabetes prediction. The systematic approach, encompassing detailed data preprocessing and comprehensive model comparison with hyperparameter tuning, led to a robust and accurate predictive solution. The tuned XGBoost model stands out as the best performer for this specific classification task.

## Note
The dataset is imbalanced (more non-diabetic than diabetic cases), so accuracy alone may not fully capture model quality — precision, recall, and F1-score are worth reviewing for a fuller picture. This project is for educational/exploratory purposes and is not intended for clinical use.
