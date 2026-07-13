

from importlib import import_module


__all__ = [
    "ForecastingDatasetConfig",
    "ForecastingDatasetProfile",
    "ForecastingDatasetResult",
    'loadForecastingDatasetConfig',
    'runForecastingDataset',
    'saveForecastingDatasetProfile',
]


def __getattr__(name):
    if name in __all__:
        forecastingPipeline = import_module("src.datasets.forecasting_pipeline")
        return getattr(forecastingPipeline, name)
    raise AttributeError(name)
