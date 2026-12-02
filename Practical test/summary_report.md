# Summary Report — House Price Prediction (Supervised Learning, Set A)

## 1. Business problem and dataset
> ⚠️ Figures below come from the synthetic Ames-like dataset in this repo (`make_dataset.py`); re-run with the Kaggle `train.csv` for official numbers.

A PropTech start-up (NoBroker / MagicBricks type) wants an automated estimator that helps buyers and sellers benchmark property values. I used the Ames Housing dataset (Kaggle `train.csv`: 1,460 houses, 79 features describing size, quality, location, age and amenities) and built a regression model for `SalePrice`.

## 2. Preprocessing and feature engineering
- **Target:** `SalePrice` was right-skewed, so I trained on `log1p(SalePrice)` and converted predictions back with `expm1`. All reported errors are in USD.
- **Outliers:** two very large but cheaply sold houses (`GrLivArea` > 4000, price < 300k) were removed because they distort linear models.
- **Missing values:** columns with > 80 % missing were dropped; "absent feature" NaNs became `None` / 0; other numerics used the median and other categoricals the most frequent value (all inside the pipeline, so there is no data leakage).
- **Features created:** `TotalSF`, `HouseAge`, `RemodAge`, `HasGarage`, `HasPool`.
- **Encoding / scaling:** quality columns were ordinally encoded (0–5), low-cardinality categoricals one-hot encoded, `Neighborhood` and other high-cardinality columns target-encoded with cross-fitting, skewed numerics (> 0.75) log-transformed and everything scaled with `StandardScaler`.
- Everything is chained in one `ColumnTransformer` + `Pipeline`, using an 80/20 split with `random_state=42`.

## 3. Best model
Six models were compared (Linear, Ridge, Lasso, Random Forest, XGBoost, tuned XGBoost). The best test result came from **Lasso** with **RMSE $20,683**, **MAE $15,096** and **R² 0.872** (the weakest model was Random Forest). Its 5-fold CV RMSE (log scale) was 0.1243 ± 0.0032, consistent with the test score. Residuals are centred on zero and roughly bell-shaped, with a few heavy-tail errors from unusual sales.

## 4. Most predictive features
The top three features were **GrLivArea**, **OverallQual** and **YearBuilt**. For a real-estate professional these are the levers that drive price most: usable area, build quality and age. Improving finish quality or adding usable area is the most reliable way to raise a property's value, while the neighbourhood sets the overall price band.

## 5. Next steps for production
- Collect more (and more recent, India-specific) data and retrain regularly to handle price drift.
- Ensemble / stack the boosted and linear models and use Bayesian optimisation for tuning.
- Add prediction intervals (e.g. quantile regression) so users see a price range, and monitor errors by neighbourhood.
- Serve the pipeline behind an API or Streamlit app and add data-validation checks on incoming rows.
