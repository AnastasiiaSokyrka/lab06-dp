from functools import lru_cache
from typing import Literal, Annotated

from fastapi import FastAPI, Depends, HTTPException, Body
from pydantic import BaseModel, Field, ConfigDict, model_validator

from repository import Repository
from prediction_service import PredictionService


app = FastAPI(title="House Price Prediction")


class HouseFeatures(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid"
    )

    OverallQual: int = Field(ge=1, le=10)
    GrLivArea: float = Field(gt=0)
    FirstFlrSF: float = Field(ge=0)
    TotalBsmtSF: float = Field(ge=0)
    GarageCars: float = Field(ge=0)
    YearBuilt: int = Field(ge=1800, le=2010)
    YrSold: int = Field(ge=2006, le=2010)
    FullBath: int = Field(ge=0)
    TotRmsAbvGrd: int = Field(ge=0)

    Neighborhood: str = Field(min_length=1)
    KitchenQual: Literal["Ex", "Gd", "TA", "Fa", "Po"]
    CentralAir: Literal["Y", "N"]

    @model_validator(mode="after")
    def check_years(self):
        if self.YearBuilt > self.YrSold:
            raise ValueError(
                "YearBuilt cannot exceed YrSold"
            )

        return self


class PredictionResponse(BaseModel):

    model_config = ConfigDict(allow_inf_nan=False)

    prediction: float
    currency: str = "USD"
    model_version: str


@lru_cache(maxsize=1)
def get_service():
    try:
        return PredictionService(Repository())

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )


@app.get("/health")
def health():
    try:
        get_service()

        return {
            "status": "ok",
            "model_loaded": True
        }

    except HTTPException:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unavailable",
                "model_loaded": False
            }
        )


@app.get("/model/info")
def model_info(service=Depends(get_service)):
    return service.metadata


@app.get("/features")
def features(service=Depends(get_service)):
    return service.schema


@app.post("/predict", response_model=PredictionResponse)
def predict(
    house: HouseFeatures,
    service=Depends(get_service)
):
    try:
        price = service.predict_one(house.model_dump())

    except ValueError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    return PredictionResponse(
        prediction=price,
        model_version=service.metadata["version"]
    )


@app.post(
    "/predict/batch",
    response_model=list[PredictionResponse]
)
def predict_batch(
    houses: Annotated[
        list[HouseFeatures],
        Body(min_length=1, max_length=100)
    ],
    service=Depends(get_service)
):
    return [
        predict(house, service)
        for house in houses
    ]