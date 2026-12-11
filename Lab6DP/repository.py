import json
import joblib

from data_loader import ROOT, CONFIG


# Pattern: Repository
class Repository:

    def __init__(self):
        self.path = (
            ROOT / "artifacts" / CONFIG["version"]
        )

    def save(self, model, schema, metadata):
        self.path.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            model,
            self.path / "model.joblib"
        )

        self.save_json("feature_schema.json", schema)
        self.save_json("metadata.json", metadata)

    def save_json(self, filename, data):
        self.path.mkdir(parents=True, exist_ok=True)

        with open(
            self.path / filename,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

    def load_json(self, filename):
        with open(
            self.path / filename,
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def load(self):
        model = joblib.load(
            self.path / "model.joblib"
        )

        schema = self.load_json("feature_schema.json")
        metadata = self.load_json("metadata.json")

        return model, schema, metadata