from importlib import import_module

from data_loader import CONFIG


# Pattern: Factory
class Factory:

    @staticmethod
    def get_class(path):
        module_name, class_name = path.rsplit(".", 1)

        module = import_module(module_name)

        return getattr(module, class_name)

    @staticmethod
    def create_model(name):
        settings = CONFIG["models"][name]

        model_class = Factory.get_class(
            settings["class"]
        )

        return model_class(**settings["params"])

    @staticmethod
    def create_scaler(name):
        scaler_class = Factory.get_class(
            CONFIG["scalers"][name]
        )

        return scaler_class()