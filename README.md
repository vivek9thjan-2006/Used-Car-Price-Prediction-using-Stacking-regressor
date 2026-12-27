# Used Car Price Prediction Using Stacking Regressor

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This project estimates the resale value (`selling_price`) of used cars from their specifications, brand and usage history. A **Stacking Regressor** combines **Random Forest**, **Gradient Boosting** and **XGBoost** through a **Ridge** meta-regressor (`RidgeCV`).

---

## 📂 Project Structure

```
Used-Car-Price-Prediction-Stacking-Regressor/
│
├── Used_Car_Price_Prediction_Stacking_regressor.ipynb
├── cardekho_imputated.csv          <- 15,411 listings x 14 columns
├── .gitignore
├── requirements.txt
└── README.md
```

Running the notebook creates `artifacts/`, which is not committed.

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
jupyter notebook Used_Car_Price_Prediction_Stacking_regressor.ipynb
```

On macOS or Linux, activate with `source .venv/bin/activate`.

---

## 🔬 Method
- 80/20 train/test split (`random_state=42`).
- Out-of-fold smoothed target encoding for `brand` and `model`, one-hot encoding for other categories.
- Eight baseline models compared.
- Randomised search for the three base learners.
- Stacking with 5-fold out-of-fold predictions, trained on log price.

---

## 📊 Key Results (Held-Out Test Set)

| Model | R² | MAE (₹) | RMSE (₹) |
|-------|----|---------|----------|
| Random Forest (tuned) | 0.94 | 97,156 | 217,504 |
| Gradient Boosting (tuned) | 0.94 | 96,442 | 212,488 |
| XGBoost (tuned) | 0.95 | 93,492 | 189,818 |
| **Stacking Regressor** | 0.95 | **92,876** | 190,624 |

Stacking has the lowest MAE, only slightly ahead of XGBoost, which has a slightly lower RMSE. The median error is 9.5% of the car price.

---

## 🔍 Key Insights
- Car model, maximum power and vehicle age are the most important features in the Random Forest inside the stack.
- Ridge weights: XGBoost 0.52, Gradient Boosting 0.27, Random Forest 0.22.

## ⚠️ Limitations
- Duplicate rows were kept; 52 of 3,083 test rows also appear in training.
- The three base models were picked by comparing baselines on the test set.
- Few luxury, electric and LPG cars, so estimates for them are less reliable.

## 🚀 Future Work
Select models by cross-validation, remove duplicates before splitting and search more hyperparameters.
