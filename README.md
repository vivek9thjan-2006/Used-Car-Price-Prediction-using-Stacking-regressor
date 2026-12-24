# Used Car Price Prediction Using a Stacking Regressor

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This repository contains an end-to-end machine learning project that estimates the resale value (`selling_price`) of used cars from their specifications, brand and usage history.

The used car market is fragmented, and prices depend non-linearly on factors such as brand, vehicle age and kilometres driven. Individual sellers and dealerships therefore lack a standard valuation benchmark. We address this with a **Stacking Regressor**:

| Level | Model | Role |
|-------|-------|------|
| 0 | Random Forest | Bagging: mainly reduces variance |
| 0 | Gradient Boosting | Boosting: mainly reduces bias |
| 0 | XGBoost | Regularised boosting |
| 1 | Ridge Regression | Combines the base predictions |

---

## 📂 Project Structure

```
Used-Car-Price-Prediction-using-Stacking-Regressor/
│
├── data/
│   └── cardekho_imputated__1__stacking_algo.csv   <- CarDekho listings (15,411 rows × 14 columns)
│
├── models/                                        <- Created by the notebook (not committed)
│   └── stacking_price_model.joblib
│
├── used_car_price_stacking.ipynb                  <- EDA, cleaning, modelling and evaluation
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Environment Setup & Execution

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt

# 5. Open the notebook, then run all cells
jupyter notebook used_car_price_stacking.ipynb
```

On macOS or Linux, activate with `source .venv/bin/activate`.

---

## 🧹 Data Preparation

| Step | Detail |
|------|--------|
| Redundant columns | Dropped the row index and `car_name` (repeats brand and model) |
| Brand spelling | Merged `ISUZU` and `Isuzu` |
| Duplicates | Removed 167 rows to limit data leakage |
| Zero seats | 2 values marked missing and imputed inside the pipeline |
| Odometer outliers | Removed 2 cars above 10,00,000 km, treated as entry errors |
| **Final dataset** | **15,242 rows: 11 features and 1 target** |

---

## 🔬 Methodology
1. **Exploratory analysis:** price distribution, correlations, brand value and depreciation.
2. **Target transform:** models train on `log(1 + price)` to handle the strong right skew.
3. **Split:** 80% training, 20% held-out test (`random_state=42`).
4. **Encoding:** ordinal for `brand` and `model`, one-hot for seller, fuel and transmission type.
5. **Baselines:** median predictor and linear Ridge regression.
6. **Tuning:** randomised search with 3-fold cross-validation for each base learner.
7. **Stacking:** Ridge meta-regressor trained on 5-fold out-of-fold predictions.
8. **Evaluation:** 5-fold cross-validation, then the held-out test set.
9. **Interpretation:** residuals, error by price band and permutation importance.
10. **Price range:** an empirical band around each estimate, intended to cover about 80% of cars.

---

## 📊 Key Results (Held-Out Test Set)

| Evaluation Metric | Stacking Regressor | Meaning |
|-------------------|--------------------|---------|
| **R²** | _to be added_ | Share of price variation explained |
| **MAE** | _to be added_ | Average error in rupees |
| **RMSE** | _to be added_ | Error measure that penalises large misses |
| **Median APE** | _to be added_ | Typical percentage error |

---

## ⚠️ Limitations
- No information on car condition, accident history, ownership count, city or listing date.
- Rare and luxury brands have few examples, so their estimates are less reliable.
- Market prices change, so the model needs periodic retraining.

## 🚀 Future Work
- Nested cross-validation and target encoding for `model`.
- Quantile regression for price ranges.
- A web app for instant price estimates.
