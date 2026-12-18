# Medical Insurance Cost Prediction

A machine learning regression project that predicts individual medical insurance charges using demographic and health-related information.

## Project Overview

This project explores different machine learning regression algorithms to estimate medical insurance costs. It includes data exploration, preprocessing, model training, hyperparameter tuning, performance evaluation, and feature importance analysis.

The primary objective is to compare different regression approaches and identify a model that performs well on unseen data.

## Dataset

**Dataset:** Medical Cost Personal Dataset

The dataset contains 1,338 records and 7 columns.

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of dependents |
| smoker | Smoking status |
| region | Residential region |
| charges | Individual medical insurance charges (target) |

One duplicate record was removed during data cleaning, leaving 1,337 records.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Google Colab

## Project Workflow

1. Dataset loading and exploration
2. Data cleaning and duplicate removal
3. Exploratory Data Analysis
4. Categorical feature encoding using One-Hot Encoding
5. Train-test splitting (80/20)
6. Regression model development
7. Hyperparameter tuning using GridSearchCV
8. Model evaluation and comparison
9. Feature importance analysis
10. Residual analysis
11. Model serialization using Joblib

## Machine Learning Models

The following models were implemented:

- Linear Regression
- SGD Regressor
- Decision Tree Regressor
- Tuned Decision Tree Regressor
- Random Forest Regressor
- Tuned Random Forest Regressor

Five-fold cross-validation with R² scoring was used for hyperparameter tuning.

## Model Performance

All results below are calculated on the held-out test dataset.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 4177.05 | 5956.34 | 0.80693 |
| SGD Regressor | 4177.82 | 5955.72 | 0.80697 |
| Decision Tree | 2656.84 | 4411.54 | 0.89409 |
| Tuned Decision Tree | 2654.70 | 4409.11 | 0.89421 |
| Random Forest | 2521.90 | 4474.60 | 0.89104 |
| **Tuned Random Forest** | **2378.09** | **4218.00** | **0.90318** |

### Best Model: Tuned Random Forest

The Tuned Random Forest achieved the best overall test performance:

- **MAE:** 2,378.09
- **RMSE:** 4,218.00
- **R² Score:** 0.90318

An R² score of approximately 0.903 indicates that the model explains around 90.32% of the variation in insurance charges in the test dataset.

## Feature Importance

Feature importance analysis identified the following leading predictors:

| Feature | Importance |
|---|---:|
| Smoking Status | 68.25% |
| BMI | 17.85% |
| Age | 12.35% |
| Number of Children | 1.21% |

Smoking status was the most influential feature in the trained Random Forest model, followed by BMI and age.

These values represent predictive importance within the model and should not be interpreted as causal effects.

## Limitations

- The dataset is relatively small, containing 1,337 records after cleaning.
- The model struggles with some unusually high insurance charges.
- Residual analysis suggests that prediction errors are not evenly distributed across all prediction ranges.
- Results are specific to this dataset and may not generalize to other populations or insurance markets.
- Feature importance does not establish causal relationships.

## Project Structure

```text
medical-insurance-cost-prediction/
│
├── README.md
├── medical_insurance_cost_prediction.ipynb
├── insurance_cost_model.pkl
├── requirements.txt
└── .gitignore
```

## How to Run

### Option 1: Google Colab

1. Clone or download this repository.
2. Open the notebook in Google Colab.
3. Upload the dataset CSV file when required.
4. Run the notebook cells sequentially.

### Option 2: Local Environment

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook
```

Run the notebook cells sequentially.

## Model Usage

The trained model is saved as `insurance_cost_model.pkl` using Joblib.

The saved model bundle contains the trained estimator and the feature names required for prediction.

## Disclaimer

This project is intended for educational and machine learning experimentation purposes only. Predictions should not be used as actual medical insurance quotes or financial decisions.