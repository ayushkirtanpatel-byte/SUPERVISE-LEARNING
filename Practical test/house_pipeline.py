"""
house_pipeline.py
Reusable preprocessing for the Ames Housing project.

Keeping the custom transformers in a module (instead of the notebook) means the
saved pickle (house_price_model.pkl) can be loaded from any script:

    import joblib
    model = joblib.load("house_price_model.pkl")   # house_pipeline.py must be importable
    model.predict(raw_dataframe_rows)              # returns price in USD
"""
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# ---------------------------------------------------------------- constants
QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}

# Quality / condition columns -> ordinal 0-5
ORDINAL_COLS = ["ExterQual", "ExterCond", "KitchenQual", "BsmtQual", "BsmtCond",
                "FireplaceQu", "HeatingQC", "GarageQual", "GarageCond"]

# Categorical columns where NaN really means "feature absent"  -> 'None'
NONE_COLS = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
             "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
             "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature",
             "MasVnrType"]

# Numeric columns where NaN really means "feature absent" -> 0
ZERO_COLS = ["GarageArea", "GarageCars", "GarageYrBlt", "BsmtFinSF1", "BsmtFinSF2",
             "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]

BINARY_COLS = ["HasGarage", "HasPool"]


# ------------------------------------------------------------ transformers
class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless-ish cleaning + feature engineering on the RAW dataframe.

    fit()       : remembers which columns have > `missing_threshold` missing values
    transform() : drops those columns, fills 'None'/0, builds TotalSF, HouseAge,
                  RemodAge, HasGarage, HasPool and ordinal-encodes quality columns.
    Remaining NaNs (LotFrontage, Electrical, ...) are handled later by imputers
    inside the ColumnTransformer, so no information leaks from the test set.
    """

    def __init__(self, missing_threshold=0.80, drop_cols=None):
        self.missing_threshold = missing_threshold
        self.drop_cols = drop_cols      # fixed list (set by build_pipeline) so CV folds stay consistent

    def fit(self, X, y=None):
        if self.drop_cols is not None:
            self.drop_cols_ = list(self.drop_cols)
        else:
            self.drop_cols_ = X.columns[X.isna().mean() > self.missing_threshold].tolist()
        return self

    def transform(self, X):
        X = X.copy()
        to_drop = [c for c in self.drop_cols_ + ["Id", "SalePrice"] if c in X.columns]
        X = X.drop(columns=to_drop)

        # MSSubClass is a numeric CODE, not a quantity -> treat as category
        X["MSSubClass"] = X["MSSubClass"].astype(str)

        for c in NONE_COLS:
            if c in X.columns:
                X[c] = X[c].fillna("None")
        for c in ZERO_COLS:
            if c in X.columns:
                X[c] = X[c].fillna(0)

        # Feature engineering
        X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
        X["HouseAge"] = X["YrSold"] - X["YearBuilt"]
        X["RemodAge"] = X["YrSold"] - X["YearRemodAdd"]
        X["HasGarage"] = (X["GarageArea"] > 0).astype(int)
        X["HasPool"] = (X["PoolArea"] > 0).astype(int)

        # Ordinal encoding of quality columns (Po=1 ... Ex=5, None=0)
        for c in ORDINAL_COLS:
            if c in X.columns:
                X[c] = X[c].fillna("None").map(QUALITY_MAP).fillna(0).astype(float)
        return X


class SkewedLog1p(BaseEstimator, TransformerMixin):
    """log1p only the columns whose skewness (measured on TRAIN) > threshold."""

    def __init__(self, threshold=0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        sk = np.nan_to_num(skew(X, axis=0))
        self.skewed_idx_ = np.where(sk > self.threshold)[0]
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)
        if len(self.skewed_idx_):
            X[:, self.skewed_idx_] = np.log1p(np.clip(X[:, self.skewed_idx_], 0, None))
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# ----------------------------------------------------------- pipeline maker
def build_pipeline(model, X_ref):
    """Return  FeatureEngineer -> ColumnTransformer -> model  (unfitted).

    `X_ref` (the TRAIN dataframe) is only used to decide which columns belong
    to which group (numeric / one-hot / target-encoded).
    """
    drop_cols = HouseFeatureEngineer().fit(X_ref).drop_cols_
    ref = HouseFeatureEngineer(drop_cols=drop_cols).fit(X_ref).transform(X_ref)

    cat_cols = ref.select_dtypes(exclude=np.number).columns.tolist()
    onehot_cols = [c for c in cat_cols if ref[c].nunique() <= 10]
    target_cols = [c for c in cat_cols if ref[c].nunique() > 10]   # e.g. Neighborhood
    num_cols = [c for c in ref.select_dtypes(include=np.number).columns
                if c not in ORDINAL_COLS + BINARY_COLS]

    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("skew", SkewedLog1p(0.75)),
                         ("scale", StandardScaler())])
    ord_pipe = Pipeline([("scale", StandardScaler())])
    oh_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    te_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                        ("te", TargetEncoder(target_type="continuous")),
                        ("scale", StandardScaler())])

    prep = ColumnTransformer(
        [("num", num_pipe, num_cols),
         ("ord", ord_pipe, ORDINAL_COLS),
         ("bin", "passthrough", BINARY_COLS),
         ("oh", oh_pipe, onehot_cols),
         ("te", te_pipe, target_cols)],
        sparse_threshold=0, verbose_feature_names_out=False)

    return Pipeline([("fe", HouseFeatureEngineer(drop_cols=drop_cols)), ("prep", prep), ("model", model)])


# ------------------------------------------------- XGBoost fallback (optional)
from sklearn.ensemble import GradientBoostingRegressor


class XGBRegressorFallback(GradientBoostingRegressor):
    """Used ONLY when the `xgboost` package is not installed.
    Accepts the same hyper-parameter names so the notebook runs unchanged
    (sklearn gradient boosting under the hood)."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0,
                 colsample_bytree=1.0, min_child_weight=1, reg_lambda=1.0,
                 random_state=None, n_jobs=None):
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                         subsample=subsample, max_features=colsample_bytree,
                         min_samples_leaf=int(min_child_weight), random_state=random_state)
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
