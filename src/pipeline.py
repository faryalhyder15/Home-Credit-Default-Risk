"""Phase 3 - leak-free preprocessing (fitted inside every CV fold)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder

from src.cleaning import AMT_COLS

RANDOM_STATE = 42


class Winsorizer(BaseEstimator, TransformerMixin):
    """Caps each column at its lower/upper percentile; caps are learned in fit() on training data only."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.lower, axis=0)
        self.upper_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def split_columns(train_df: pd.DataFrame, id_col="SK_ID_CURR", target="TARGET", max_low_card=15):
    """Return (features, cont_cols, bin_cols, low_card, high_card) learned from the training split."""
    exclude = [id_col, target] + AMT_COLS
    features = [c for c in train_df.columns if c not in exclude]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(train_df[c])]
    num_cols = [c for c in features if c not in cat_cols]
    bin_cols = [c for c in num_cols if train_df[c].nunique(dropna=True) <= 2]
    cont_cols = [c for c in num_cols if c not in bin_cols]
    low_card = [c for c in cat_cols if train_df[c].nunique() <= max_low_card]
    high_card = [c for c in cat_cols if c not in low_card]
    return features, cont_cols, bin_cols, low_card, high_card


def make_preprocessor(cont_cols, bin_cols, low_card, high_card):
    cont_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", RobustScaler())])
    bin_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    low_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    high_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("target_enc", TargetEncoder(target_type="binary", cv=5, shuffle=True,
                                                       random_state=RANDOM_STATE)),
                          ("scale", StandardScaler())])
    return ColumnTransformer([("cont", cont_pipe, cont_cols), ("bin", bin_pipe, bin_cols),
                              ("ohe", low_pipe, low_card), ("te", high_pipe, high_card)], remainder="drop")
