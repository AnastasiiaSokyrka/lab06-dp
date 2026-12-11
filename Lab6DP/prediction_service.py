import math
import pandas as pd

from repository import Repository


# Pattern: Facade
class PredictionService:

    def __init__(self, repository: Repository):
        self.model, self.schema, self.metadata = (
            repository.load()
        )

    def predict_one(self, house):
        frame = pd.DataFrame([house])

        frame = frame[self.schema["feature_order"]]

        prediction = float(
            self.model.predict(frame)[0]
        )

        if not math.isfinite(prediction):
            raise ValueError("Invalid prediction")

        return round(prediction, 2)