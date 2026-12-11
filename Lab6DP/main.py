import sys
import json
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

from data_loader import (
    load_data,
    split_data,
    CONFIG,
    FEATURES,
    NUMERIC,
    CATEGORICAL
)

from preprocessing import build_pipeline
from repository import Repository


def metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
    }


def prototype():
    data = load_data()

    X_train, X_val, _, y_train, y_val, _ = split_data(data)

    columns = ["OverallQual", "GrLivArea", "YearBuilt"]

    X_train = X_train[columns]
    X_val = X_val[columns]

    median = X_train.median()

    X_train = X_train.fillna(median)
    X_val = X_val.fillna(median)

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    print("Prototype MAE:", mean_absolute_error(
        y_val, predictions
    ))


def save_plots(y_test, predictions, path):
    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, predictions, alpha=0.6)

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--"
    )

    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title("Actual vs Predicted Price")

    plt.tight_layout()
    plt.savefig(path / "prediction.png")
    plt.close()

    residuals = np.asarray(y_test) - predictions

    plt.figure(figsize=(8, 6))

    plt.hist(residuals, bins=30, edgecolor="black")

    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")

    plt.tight_layout()
    plt.savefig(path / "residuals.png")
    plt.close()


def train():
    data = load_data()

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_data(data)
    )

    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    best_model = None
    best_mae = float("inf")
    best_settings = None
    best_metrics = None

    results = []

    for model, scaler, derived, select in CONFIG["experiments"]:

        pipeline = build_pipeline(
            model, scaler, derived, select
        )

        pipeline.fit(X_train, y_train)

        train_predictions = pipeline.predict(X_train)
        val_predictions = pipeline.predict(X_val)

        train_result = metrics(y_train, train_predictions)
        val_result = metrics(y_val, val_predictions)

        print("\nModel:", model)
        print("Scaler:", scaler)
        print("Derived features:", derived)
        print("Feature selection:", select)
        print("Train:", train_result)
        print("Validation:", val_result)

        results.append({
            "model": model,
            "scaler": scaler,
            "derived": derived,
            "selected": select,
            "train_mae": train_result["mae"],
            "train_rmse": train_result["rmse"],
            "train_r2": train_result["r2"],
            "val_mae": val_result["mae"],
            "val_rmse": val_result["rmse"],
            "val_r2": val_result["r2"]
        })

        if val_result["mae"] < best_mae:
            best_mae = val_result["mae"]
            best_model = pipeline
            best_settings = (model, scaler, derived, select)
            best_metrics = val_result

    predictions = best_model.predict(X_test)

    test_result = metrics(y_test, predictions)

    print("\nBest model:", best_settings)
    print("Test metrics:", test_result)

    schema = {
        "feature_order": FEATURES,
        "feature_types": {
            **{name: "number" for name in NUMERIC},
            **{name: "string" for name in CATEGORICAL}
        },
        "categorical_values": {
            "Neighborhood": sorted(
                best_model.named_steps["rare"].common_
                | {"Other"}
            ),
            "KitchenQual": ["Ex", "Gd", "TA", "Fa", "Po"],
            "CentralAir": ["Y", "N"]
        },
        "derived_features": (
            ["TotalSF", "HouseAge"]
            if best_settings[2] else []
        )
    }

    metadata = {
        "version": CONFIG["version"],
        "date": datetime.now(timezone.utc).isoformat(),
        "model": best_settings[0],
        "scaler": best_settings[1],
        "selected_features": (
            CONFIG["selected_features"]
            if best_settings[3] else "all"
        ),
        "metrics_val": best_metrics,
        "metrics_test": test_result,
        "library_versions": {
            name: version(name)
            for name in [
                "scikit-learn",
                "pandas",
                "numpy",
                "joblib"
            ]
        }
    }

    repository = Repository()

    repository.save(best_model, schema, metadata)

    pd.DataFrame(results).to_csv(
        repository.path / "experiments.csv",
        index=False
    )

    sample = X_val.head(5)

    repository.save_json("verification.json", {
        "houses": json.loads(
            sample.to_json(orient="records")
        ),
        "predictions": best_model.predict(sample).tolist()
    })

    save_plots(y_test, predictions, repository.path)

    dummy_mae = next(
        row["val_mae"]
        for row in results
        if row["model"] == "dummy"
    )

    if best_mae >= dummy_mae:
        print("WARNING: Model is not better than Dummy")

    if best_metrics["r2"] < 0.70:
        print("WARNING: R2 is below 0.70")

    print("\nTraining completed!")


def verify():
    repository = Repository()

    model, schema, metadata = repository.load()

    data = repository.load_json("verification.json")

    houses = pd.DataFrame(data["houses"])
    houses = houses[schema["feature_order"]]
    houses = houses.replace({None: np.nan})

    actual = model.predict(houses)

    np.testing.assert_allclose(
        actual,
        data["predictions"]
    )

    print("All five predictions match!")
    print("Verification: PASSED")


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify()
    elif "--prototype" in sys.argv:
        prototype()
    else:
        train()