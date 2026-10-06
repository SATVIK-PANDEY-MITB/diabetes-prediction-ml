# Diabetes Prediction Model Optimization

A machine learning project focused on predicting the risk of diabetes using clinical health indicators and comparing multiple classification algorithms with systematic optimization.

## 1. Project Goal
The objective of this project was to build a reliable binary classification pipeline for predicting diabetes outcomes using the Pima Indians Diabetes dataset and to identify the model that yields the best predictive performance after careful preprocessing and hyperparameter tuning.

## 2. Dataset Overview
The project uses the widely known Pima Indians Diabetes dataset, which contains:

- 768 patient records
- 8 clinical input features
- 1 binary target variable: `Outcome`
- Target encoding: `1 = diabetic`, `0 = non-diabetic`

### Features
- `Pregnancies`
- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`

## 3. Data Preprocessing Pipeline
To improve model quality, the notebook implements a structured cleaning workflow:

1. Missing values were identified in medically invalid zero entries for:
   - `Glucose`
   - `BloodPressure`
   - `SkinThickness`
   - `Insulin`
   - `BMI`
2. These zero values were converted to `NaN` and then imputed using the median of each feature.
3. Outliers were reduced using quantile clipping to prevent extreme values from distorting the model.
4. The feature matrix was standardized using `StandardScaler` for algorithms sensitive to feature scale.
5. The dataset was split into training and test sets to validate generalization performance.

## 4. Modeling Strategy
Multiple classification models were explored and evaluated:

- Gaussian Naive Bayes
- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier
- LightGBM Classifier

Hyperparameter tuning was performed using `GridSearchCV` and `RandomizedSearchCV` where appropriate to improve model performance.

## 5. Performance Comparison
The following results were observed on the test set:

| Model | Accuracy |
| --- | ---: |
| Gaussian Naive Bayes | 0.7857 (78.57%) |
| Logistic Regression | 0.7857 (78.57%) |
| Random Forest | 0.8117 (81.17%) |
| LightGBM (tuned) | 0.7987 (79.87%) |
| XGBoost (tuned) | 0.8312 (83.12%) |

### Best Model
The strongest performing model was the tuned XGBoost classifier.

- Best test accuracy: 83.12%
- Hyperparameter tuning method: `GridSearchCV`
- Key parameters:
  - `colsample_bytree = 1.0`
  - `learning_rate = 0.1`
  - `max_depth = 5`
  - `n_estimators = 50`
  - `subsample = 0.9`

This indicates a measurable improvement over the baseline and demonstrates the value of data cleaning, scaling, and model optimization.

## 6. Technical Stack
The project is built using the Python data science stack:

- `pandas` for data handling
- `numpy` for numerical operations
- `matplotlib` and `seaborn` for visualization
- `scikit-learn` for preprocessing, modeling, and evaluation
- `xgboost` and `lightgbm` for gradient boosting models

## 7. Environment Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm
```

## 8. Usage
1. Ensure the dataset file (`diabetes.csv`) is in the project directory.
2. Open the notebook: `Diabetes_Prediction_Analysis.ipynb`
3. Run all cells sequentially in Jupyter Notebook or Google Colab.

## 9. Key Insights
- Feature scaling materially improved performance for algorithms sensitive to scale.
- Tree-based ensembles consistently outperformed linear and probabilistic baselines.
- XGBoost showed the strongest overall accuracy after tuning.
- The dataset is imbalanced, so accuracy should be interpreted alongside additional classification metrics such as precision, recall, and F1-score for a more complete evaluation.

## 10. Conclusion
This project demonstrates a practical end-to-end machine learning workflow for healthcare prediction: preprocessing, feature standardization, model comparison, and hyperparameter optimization. The tuned XGBoost model delivered the highest performance with 83.12% test accuracy, making it the best-performing model in this study.

## 11. Disclaimer
This project is intended for educational and research purposes. It is not a clinical decision support system and should not be used for real medical diagnosis without appropriate validation and domain oversight.
