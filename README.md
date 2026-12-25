# Diabetes Prediction with Machine Learning

A machine learning study that compares five classification algorithms for predicting diabetes from routine clinical measurements, using the Pima Indians Diabetes dataset. The full analysis is in [`Diabetes_Prediction_Analysis.ipynb`](Diabetes_Prediction_Analysis.ipynb).

> **Educational project only.** This is not a medical device and must not be used for diagnosis or treatment decisions.

## Objective

Predict the binary `Outcome` label (1 = diabetic, 0 = non-diabetic) from eight clinical features, and measure how much hyperparameter tuning changes the performance of common classifiers on a small tabular dataset.

## Dataset

The dataset has 768 records, 8 numeric features and 1 binary target. 268 records (34.9%) are labelled diabetic.

| Feature | Description | Zeros treated as missing |
| --- | --- | ---: |
| `Pregnancies` | Number of pregnancies | – |
| `Glucose` | Plasma glucose concentration | 5 |
| `BloodPressure` | Diastolic blood pressure | 35 |
| `SkinThickness` | Triceps skinfold thickness | 227 |
| `Insulin` | Serum insulin | 374 |
| `BMI` | Body mass index | 11 |
| `DiabetesPedigreeFunction` | Family-history score | – |
| `Age` | Age in years | – |

The data file is included as [`diabetes.csv`](diabetes.csv). It is identical to the copy in [Plotly's public datasets repository](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv).

## Method

1. **Exploration:** summary statistics, missing-value counts, box plots before and after clipping, and a class-balance chart.
2. **Split:** 80/20 train-test split with `random_state=0`, not stratified (614 training and 154 test records).
3. **Preprocessing**, with every value learned from training data only:
   - Zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI` are treated as missing and replaced with the median.
   - All features except `Glucose` are clipped to their 5th–95th percentiles. `SkinThickness` and `Insulin` are then clipped again to their 21st–80th percentiles.
   - Features are standardized with `StandardScaler`.
4. **Tuning:** 5-fold cross-validation on the training set, scored on accuracy. Preprocessing is refit inside each fold.

| Model | Search |
| --- | --- |
| Gaussian Naive Bayes | None |
| Logistic Regression | None |
| Random Forest | `GridSearchCV` (216 combinations) |
| XGBoost | `GridSearchCV` (243 combinations) and `RandomizedSearchCV` (100 samples) |
| LightGBM | `GridSearchCV` (729 combinations) |

## Results

| Model | Cross-validation accuracy | Test accuracy |
| --- | ---: | ---: |
| Always predict non-diabetic (reference) | – | 69.5% |
| Gaussian Naive Bayes | – | 77.9% |
| Logistic Regression | – | 78.6% |
| Random Forest, default | – | 79.9% |
| Random Forest, grid search | **77.0%** | 85.1% |
| XGBoost, default | – | 77.9% |
| XGBoost, grid search | **77.0%** | 82.5% |
| XGBoost, randomized search | 76.5% | 81.2% |
| LightGBM, default | – | 79.9% |
| LightGBM, grid search | 76.5% | 80.5% |

A dash means the notebook does not compute that value.

### Key findings

- **The tuned models are effectively tied.** Their cross-validation accuracies all fall between 76.5% and 77.0%, so the results do not support naming one clear winner.
- **Tuned Random Forest had the highest test accuracy (85.1%), but this is probably optimistic.** It is well above the same model's cross-validation accuracy, and one test record is worth about 0.65 percentage points.
- **Simple models are competitive.** Logistic Regression (78.6%) scored slightly above default XGBoost (77.9%) and close to default Random Forest and LightGBM (both 79.9%).
- **Scaling did not change Gaussian Naive Bayes.** Its test accuracy was the same with and without standardization.

## Limitations

- The test set has only 154 records and comes from a single split, so small differences between models are not meaningful.
- Every model was scored on the same test set. Picking a model by its test accuracy would give an over-optimistic estimate.
- Accuracy is the only metric reported. It does not show how many diabetic cases are missed, which matters on imbalanced medical data.
- Nearly half of the `Insulin` values are missing, so that feature consists largely of imputed medians.
- The clipping percentiles were chosen while exploring the full dataset.
- The dataset describes a narrow population (women of Pima heritage aged 21 and over), and the models have not been validated on any other data.

Useful next steps would be recall, precision, F1-score, ROC-AUC and confusion matrices, along with repeated or nested cross-validation.

## Running the notebook

1. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/SATVIK-PANDEY-MITB/diabetes-prediction-ml.git
   cd diabetes-prediction-ml
   pip install notebook pandas numpy matplotlib seaborn "scikit-learn<1.12" xgboost lightgbm
   ```

2. Start Jupyter and run all cells in order:

   ```bash
   jupyter notebook Diabetes_Prediction_Analysis.ipynb
   ```

In Google Colab, upload `diabetes.csv` to the session's default folder (`/content`) and run all cells.

The saved outputs were produced with Python 3.13, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, XGBoost 3.5.0 and LightGBM 4.7.0. Other versions or hardware can shift the scores slightly. The `scikit-learn<1.12` limit is there because the notebook's Logistic Regression uses the `liblinear` solver, which scikit-learn has deprecated and plans to remove in 1.12.

## Repository structure

```text
diabetes-prediction-ml/
├── Diabetes_Prediction_Analysis.ipynb   # Exploration, preprocessing, training and evaluation
├── diabetes.csv                         # Dataset (768 records)
├── LICENSE                              # MIT License
└── README.md
```

## License

The notebook and documentation are available under the [MIT License](LICENSE). The license does not cover `diabetes.csv`, which comes from a third-party source.

## Author

**Satvik Pandey** – [GitHub](https://github.com/SATVIK-PANDEY-MITB)

## Disclaimer

This project is for education and research only. It has not been clinically validated and is not intended for medical diagnosis, screening or treatment. Consult a qualified healthcare professional about any health concern.
