# Mortgage Loan Amount Prediction

A Python machine learning project that estimates a borrower's maximum mortgage loan amount from applicant and financial information. It prepares a mortgage dataset, trains a Random Forest regression model, evaluates its predictions, and tunes model settings to compare performance.

## Project Goal

Mortgage underwriting can involve lengthy manual review. This project explores how a predictive model could support loan officers with a consistent, data-informed estimate of a potential loan amount. The model is intended as decision support; a qualified person would review the prediction and make any lending decision.

## How It Works

1. Loads `mortgage_loan_dataset.csv` with pandas.
2. Trims extra spaces from text fields and encodes categorical fields such as education, job, and area.
3. Fills missing values with numeric column medians and standardizes selected numeric fields.
4. Saves the prepared dataset as `preprocessed_mortgage_loan_dataset.csv`.
5. Splits the data into training and test sets using an 80/20 split and a fixed random seed (`3000`).
6. Trains a baseline Random Forest regressor and reports R², mean absolute error (MAE), and mean absolute percentage error (MAPE).
7. Runs five-fold cross-validation and uses `GridSearchCV` to explore different Random Forest settings.
8. Reports the tuned model's test metrics and the best hyperparameters found.

## Data

The target column is `Max Loan Amount (USD)`. The model uses the other columns in the dataset as input features. The script specifically preprocesses fields for applicant profile and financial history, including age, gender, marital status, education, job, area, employment years, annual income, interest rate, down payment, credit score, existing monthly debt, and loans repaid.

The CSV should contain these columns with names matching those used in the script.

## Requirements

- Python 3
- pandas
- scikit-learn

Install dependencies:

```bash
python -m pip install pandas scikit-learn
```

## Run

Place `mortgage_loan_dataset.csv` in the same working directory as the Python script. The train/test split uses a fixed random seed for consistent results between runs:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=3000
)
```

Then run the script, replacing the example filename if yours is different:

```bash
python mortgage_loan_prediction.py
```

The prepared CSV and printed evaluation results will be saved or displayed in the working directory and terminal, respectively.

## Evaluation

The script reports:

- R²: Indicates how much variation in the target is explained by the model.
- MAE: Average absolute prediction error.
- MAPE: Average percentage error; interpretation can be affected by target values close to zero.
- Cross-validation R²: R² scores across five folds, with the mean and standard deviation.

The script standardizes `Max Loan Amount (USD)` before model evaluation, so its MAE and MAPE values are in standardized units rather than dollars. Performance figures should be interpreted with that in mind. No specific results are listed here because they depend on the dataset used.

## Potential Improvements

- Calculate final errors in dollars by retaining the original target scale or converting predictions back to dollars.
- Compare the model with a simple baseline and review feature encoding choices.
