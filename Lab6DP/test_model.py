import json
from pathlib import Path

from fastapi.testclient import TestClient

from api import app


client = TestClient(app)

path = Path(__file__).parent / "test_data.json"

with open(path, encoding="utf-8") as file:
    data = json.load(file)


def test_valid_house():
    response = client.post(
        "/predict",
        json=data["valid_house"]
    )

    assert response.status_code == 200
    assert response.json()["prediction"] > 0


def test_negative_area():
    response = client.post(
        "/predict",
        json=data["negative_area"]
    )

    assert response.status_code == 422


def test_missing_field():
    response = client.post(
        "/predict",
        json=data["missing_field"]
    )

    assert response.status_code == 422


def test_same_prediction():
    first = client.post(
        "/predict",
        json=data["valid_house"]
    )

    second = client.post(
        "/predict",
        json=data["valid_house"]
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["prediction"]
        == second.json()["prediction"]
    )


def test_unknown_neighborhood():
    response = client.post(
        "/predict",
        json=data["unknown_neighborhood"]
    )

    assert response.status_code == 200