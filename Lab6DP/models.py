from abc import ABC, abstractmethod

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor


# Pattern: Strategy
class ModelStrategy(RegressorMixin, BaseEstimator, ABC):

    @abstractmethod
    def fit(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass


class DummyModel(ModelStrategy):

    def __init__(self, strategy="median"):
        self.strategy = strategy

    def fit(self, X, y):
        self.model_ = DummyRegressor(
            strategy=self.strategy
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class RidgeModel(ModelStrategy):

    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class ForestModel(ModelStrategy):

    def __init__(self, n_estimators=200, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)