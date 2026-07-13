import argparse
from pathlib import Path

import numpy as np

from src.common.config.files import loadMapping as readMapping, resolvePath, writeJson
from src.datasets.forecasting import ForecastingData, ForecastingPartition
from src.forecasting.training.pipeline import (
    ForecastingTrainingConfig,
    buildForecastingTrainingData,
    loadForecastingTrainingConfig,
)


def ForecastingDatasetProfile(**values):
    defaults = {"enabled": True}
    return dict(**{**defaults, **values})


ForecastingDatasetConfig = dict
ForecastingDatasetResult = dict


def runForecastingDataset(config):

    outputPaths = {}
    summaries = {}
    config["outputDirectory"].mkdir(parents=True, exist_ok=True)
    for profile in config["profiles"]:
        if not profile["enabled"]:
            continue
        trainingConfig = loadForecastingTrainingConfig(
            profile["configPath"],
            projectRoot=config["projectRoot"],
        )
        data = buildForecastingTrainingData(trainingConfig)
        profileDir = config["outputDirectory"] / profile["name"]
        paths, summary = saveForecastingDatasetProfile(
            profile["name"],
            data,
            trainingConfig,
            profileDir,
            profile["configPath"],
        )
        outputPaths[profile["name"]] = paths
        summaries[profile["name"]] = summary

    manifestPath = config["outputDirectory"] / "manifest.json"
    writeJson(
        manifestPath,
        {
            "profiles": summaries,
            "files": {
                profileName: {
                    key: str(path)
                    for key, path in sorted(profilePaths.items())
                }
                for profileName, profilePaths in sorted(outputPaths.items())
            },
        },
    )
    outputPaths["all"] = {"manifest": manifestPath}
    return ForecastingDatasetResult(outputPaths=outputPaths, summaries=summaries)


def saveForecastingDatasetProfile(
    profileName,
    data,
    trainingConfig,
    outputDirectory,
    configPath = None,
):

    outputDirectory.mkdir(parents=True, exist_ok=True)
    paths = {}
    partitionSummaries = {}
    for partitionName, partition in (
        ("train", data["train"]),
        ("validation", data["validation"]),
        ("test", data["test"]),
    ):
        partitionPaths = savePartition(partitionName, partition, outputDirectory)
        paths.update(partitionPaths)
        partitionSummaries[partitionName] = partitionSummary(partition)

    scalerPath = outputDirectory / "normalizador.json"
    paths["scaler"] = scalerPath
    writeJson(
        scalerPath,
        {
            "mean": data["priceScaler"].mean_.tolist(),
            "scale": data["priceScaler"].scale_.tolist(),
            "var": data["priceScaler"].var_.tolist(),
            "n_features_in": int(data["priceScaler"].n_features_in_),
            "n_samples_seen": jsonValue(data["priceScaler"].n_samples_seen_),
        },
    )

    profileManifestPath = outputDirectory / "manifest.json"
    summary = {
        "profile": profileName,
        "mode": trainingConfig["mode"],
        "config_path": None if configPath is None else str(configPath),
        "window_size": int(trainingConfig["windowSize"]),
        "validation_size": int(trainingConfig["validationSize"]),
        "test_size": int(trainingConfig["testSize"]),
        "price_column": trainingConfig["priceValueColumn"],
        "data": {
            "prices": str(trainingConfig["priceDataPath"]),
            "sentiments": (
                None
                if trainingConfig["sentimentDataPath"] is None
                else str(trainingConfig["sentimentDataPath"])
            ),
        },
        "columns": {
            "price_date": trainingConfig["priceDateColumn"],
            "price_value": trainingConfig["priceValueColumn"],
            "sentiment": trainingConfig["sentimentColumn"],
        },
        "settings": {
            "date_format": trainingConfig["dateFormat"],
            "neutral_value": trainingConfig["neutralValue"],
        },
        "partitions": partitionSummaries,
    }
    paths["manifest"] = profileManifestPath
    writeJson(profileManifestPath, summary)
    return paths, summary


def loadForecastingDatasetConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Forecasting dataset configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    profiles = tuple(
        ForecastingDatasetProfile(
            name=str(values["name"]),
            configPath=resolvePath(root, values["config_path"]),
            enabled=bool(values.get("enabled", True)),
        )
        for values in data["profiles"]
    )
    return ForecastingDatasetConfig(
        profiles=profiles,
        outputDirectory=resolvePath(root, data["output"]["directory"]),
        projectRoot=root,
    )


def main(argv = None):

    parser = argparse.ArgumentParser(description="Build forecasting dataset files.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = runForecastingDataset(loadForecastingDatasetConfig(args.config))
    print(f"profiles: {len(result['summaries'])}")
    print(f"output: {result['outputPaths']['all']['manifest'].parent}")
    return 0


def savePartition(
    name,
    partition,
    outputDirectory,
):
    paths = {
        f"{name}_inputs": outputDirectory / f"{name}_inputs.npy",
        f"{name}_targets": outputDirectory / f"{name}_targets.npy",
        f"{name}_frame": outputDirectory / f"{name}_frame.csv",
    }
    np.save(paths[f"{name}_inputs"], partition["inputs"].detach().cpu().numpy())
    np.save(paths[f"{name}_targets"], partition["targets"].detach().cpu().numpy())
    partition["frame"].to_csv(paths[f"{name}_frame"], index=False)
    if partition["alignedFeatures"] is not None:
        featuresPath = outputDirectory / f"{name}_features.npy"
        np.save(featuresPath, partition["alignedFeatures"])
        paths[f"{name}_features"] = featuresPath
    return paths


def partitionSummary(partition):
    featuresShape = None
    if partition["alignedFeatures"] is not None:
        featuresShape = list(partition["alignedFeatures"].shape)
    return {
        "rows": int(len(partition["frame"])),
        "samples": int(partition["inputs"].shape[0]),
        "input_shape": list(partition["inputs"].shape),
        "target_shape": list(partition["targets"].shape),
        "features_shape": featuresShape,
    }


def jsonValue(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value
