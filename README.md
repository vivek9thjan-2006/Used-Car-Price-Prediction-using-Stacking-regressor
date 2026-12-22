# Used Car Price Prediction using a Stacking Regressor

Estimates the resale price (`selling_price`, ₹) of used cars from CarDekho listings.

**Approach:** Random Forest, Gradient Boosting and XGBoost base learners, combined by a Ridge meta-regressor, trained on log-price.

## Highlights
- Data cleaning with documented reasons, including duplicate removal to limit leakage
- Exploratory analysis of brand value and depreciation
- Leakage-safe pipelines, randomised hyperparameter search and 5-fold cross-validation
- Comparison against median and linear baselines
- Residual, price-band and permutation-importance analysis
- Price estimate with an empirical range

## Project structure
```
├── used_car_price_stacking.ipynb
├── data/cardekho_imputated__1__stacking_algo.csv
├── requirements.txt
└── README.md
```

## Run
```bash
pip install -r requirements.txt
jupyter notebook used_car_price_stacking.ipynb
```
Run all cells. The trained model is saved to `models/`.
