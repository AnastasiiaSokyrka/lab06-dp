from pathlib import Path

import yaml
import numpy as np

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent

with open(ROOT / "configs/config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


NUMERIC = [
    "OverallQual",
    "GrLivArea",
    "FirstFlrSF",
    "TotalBsmtSF",
    "GarageCars",
    "YearBuilt",
    "YrSold",
    "FullBath",
    "TotRmsAbvGrd"
]

CATEGORICAL = [
    "Neighborhood",
    "KitchenQual",
    "CentralAir"
]

FEATURES = NUMERIC + CATEGORICAL


def load_data():
    data = fetch_openml(
        name="house_prices",
        version=1,
        as_frame=True
    ).frame

    data = data.rename(
        columns={"1stFlrSF": "FirstFlrSF"}
    )

    data = data[FEATURES + ["SalePrice"]].copy()

    for column in NUMERIC + ["SalePrice"]:
        data[column] = data[column].astype(float)

    for column in CATEGORICAL:
        data[column] = data[column].astype(object)
        data[column] = data[column].where(
            data[column].notna(), np.nan
        )

    return data


def split_data(data):
    X = data[FEATURES]
    y = data["SalePrice"]

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=CONFIG["random_state"]
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp,
        test_size=0.50,
        random_state=CONFIG["random_state"]
    )

    return X_train, X_val, X_test, y_train, y_val, y_test