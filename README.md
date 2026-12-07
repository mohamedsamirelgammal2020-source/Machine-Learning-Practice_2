# Polynomial Regression with Ridge/Lasso and GridSearchCV

A practice exercise in building a scikit-learn pipeline and tuning it properly: preprocessing, polynomial features, regularized regression, hyperparameter search, and evaluation on held-out data.

> **Note:** This is a learning exercise on **synthetic data**, not a real-world project. The goal is to practice the modeling workflow, not to draw conclusions about real data.
> 

## What this does

1. Generates a synthetic dataset (500 samples, 3 features) with a known non-linear relationship plus random noise.
2. Splits the data into train (70%) and test (30%) sets.
3. Builds a `Pipeline`: `StandardScaler` → `PolynomialFeatures` → regression model.
4. Uses `GridSearchCV` with 5-fold `KFold` (shuffled) to search over:
    - Polynomial degree: 1 to 5
    - Model: `Ridge` or `Lasso`
    - Regularization strength `alpha`: 0.01, 0.1, 1, 10, 100
5. Evaluates the best model on the test set only (R² and MSE), compares train vs. test score to check for overfitting, and plots actual vs. predicted values.

## The synthetic data

```
y = 2 * x0^2 - 3 * x1 + x0 * x2 + noise
noise ~ Normal(0, 2)
```

Because the true relationship is quadratic, the search should favor degree 2. This makes it easy to check that the tuning process behaves sensibly. The noise has standard deviation 2 (variance 4), so the lowest achievable MSE is around 4.

## Results

From my run (`random_state=42`):

| Metric | Value |
| --- | --- |
| Best model | Lasso |
| Best alpha | 0.1 |
| Best polynomial degree | 2 |
| R² (train) | ~0.941 |
| R² (test) | ~0.933 |
| MSE (test) | ~4.27 |

**Interpretation:**

- The search recovered degree 2, which matches how the data was generated.
- Train and test scores are very close, so there is no sign of overfitting.
- The test MSE is close to the noise variance (4), meaning the model captures almost all the learnable signal.

## How to run

```bash
pip install scikit-learn numpy matplotlib
python polynomial_regression_gridsearch.py
```

## Tech stack

- Python 3
- scikit-learn (`Pipeline`, `GridSearchCV`, `KFold`, `Ridge`, `Lasso`, `PolynomialFeatures`, `StandardScaler`)
- NumPy
- Matplotlib

## Limitations

- The data is synthetic, so there is no data cleaning, missing values, or feature engineering involved.
- Only linear models with polynomial features are compared. Tree-based models (e.g., Random Forest) are not included.
- The same train/test split is used throughout, so the test result comes from a single split.

## Possible next steps

- Apply the same pipeline to a real dataset.
- Compare against tree-based models such as Random Forest and Gradient Boosting.
- Add residual analysis.
