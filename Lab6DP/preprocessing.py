from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_regression

from data_loader import NUMERIC, CATEGORICAL, CONFIG
from factory import Factory


# Pattern: Strategy
class NoScaler(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()

        result["TotalSF"] = (
            result["TotalBsmtSF"].fillna(0)
            + result["FirstFlrSF"]
        )

        result["HouseAge"] = (
            result["YrSold"] - result["YearBuilt"]
        )

        return result


class RareCategories(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=0.01):
        self.threshold = threshold

    def fit(self, X, y=None):
        frequencies = (
            X["Neighborhood"].value_counts() / len(X)
        )

        self.common_ = set(
            frequencies[
                frequencies >= self.threshold
            ].index
        )

        return self

    def transform(self, X):
        result = X.copy()

        mask = (
            result["Neighborhood"].notna()
            & ~result["Neighborhood"].isin(self.common_)
        )

        result.loc[mask, "Neighborhood"] = "Other"

        return result


def build_pipeline(model, scaler, derived=True, select=False):

    zero_columns = ["TotalBsmtSF", "GarageCars"]

    median_columns = [
        name for name in NUMERIC
        if name not in zero_columns
    ]

    if derived:
        median_columns += ["TotalSF", "HouseAge"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", Factory.create_scaler(scaler))
    ])

    zero_pipe = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value=0
        )),
        ("scaler", Factory.create_scaler(scaler))
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, median_columns),
        ("zero", zero_pipe, zero_columns),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])

    selector = (
        SelectKBest(
            f_regression,
            k=CONFIG["selected_features"]
        )
        if select else "passthrough"
    )

    return Pipeline([
        (
            "engineer",
            FeatureEngineer() if derived else "passthrough"
        ),
        (
            "rare",
            RareCategories(CONFIG["rare_threshold"])
        ),
        ("preprocessor", preprocessor),
        ("selector", selector),
        ("model", Factory.create_model(model))
    ])