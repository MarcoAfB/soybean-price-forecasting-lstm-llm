import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.datasets.sequences import createMultimodalSequences, createPriceSequences
from src.datasets.temporal_splits import TemporalDataFrames, splitTrainValidationTestTail
from src.preprocessing.sentiment_alignment import (
    mergeProbabilisticSentimentsByPeriod,
    mergeScalarSentimentsByPeriod,
)


def ForecastingPartition(
    frame,
    inputs,
    targets,
    alignedFeatures = None,
):

    return dict(
        frame=frame,
        inputs=inputs,
        targets=targets,
        alignedFeatures=alignedFeatures,
    )


def ForecastingData(
    train,
    validation,
    test,
    priceScaler,
):

    return dict(
        train=train,
        validation=validation,
        test=test,
        priceScaler=priceScaler,
    )


def loadForecastingDataProfile(directory):

    root = Path(directory)
    train = loadForecastingPartition(root, "train")
    return ForecastingData(
        train=train,
        validation=loadForecastingPartition(root, "validation"),
        test=loadForecastingPartition(root, "test"),
        priceScaler=loadPriceScaler(root / "normalizador.json", len(train["frame"])),
    )


def buildPriceForecastingData(
    dataframe,
    *,
    validationSize,
    testSize,
    windowSize,
    priceColumn = "preco",
):

    frames = splitTrainValidationTestTail(dataframe, validationSize, testSize)
    scaler = fitPriceScaler(frames["train"], priceColumn)
    return ForecastingData(
        train=buildPricePartition(frames["train"], scaler, priceColumn, windowSize),
        validation=buildPricePartition(
            frames["validation"], scaler, priceColumn, windowSize
        ),
        test=buildPricePartition(frames["test"], scaler, priceColumn, windowSize),
        priceScaler=scaler,
    )


def buildScalarForecastingData(
    dataframe,
    sentiments,
    *,
    validationSize,
    testSize,
    windowSize,
    priceColumn = "preco",
    sentimentColumn = "sentimento",
    neutralValue = 0.0,
):

    frames = splitTrainValidationTestTail(dataframe, validationSize, testSize)
    scaler = fitPriceScaler(frames["train"], priceColumn)

    def features(frame):
        return mergeScalarSentimentsByPeriod(
            frame,
            sentiments,
            sentimentColumn=sentimentColumn,
            neutralValue=neutralValue,
        )

    return buildFeatureData(frames, scaler, features, priceColumn, windowSize)


def buildProbabilityForecastingData(
    dataframe,
    sentiments,
    *,
    validationSize,
    testSize,
    windowSize,
    priceColumn = "preco",
):

    frames = splitTrainValidationTestTail(dataframe, validationSize, testSize)
    scaler = fitPriceScaler(frames["train"], priceColumn)

    def features(frame):
        return mergeProbabilisticSentimentsByPeriod(frame, sentiments)

    return buildFeatureData(frames, scaler, features, priceColumn, windowSize)


def fitPriceScaler(frame, priceColumn):
    scaler = StandardScaler()
    scaler.fit(frame[[priceColumn]].values)
    return scaler


def loadForecastingPartition(root, name):
    frame = pd.read_csv(root / f"{name}_frame.csv")
    if "data" in frame.columns:
        frame["data"] = pd.to_datetime(frame["data"])
    featuresPath = root / f"{name}_features.npy"
    return ForecastingPartition(
        frame=frame,
        inputs=torch.tensor(
            np.load(root / f"{name}_inputs.npy"),
            dtype=torch.float32,
        ),
        targets=torch.tensor(
            np.load(root / f"{name}_targets.npy"),
            dtype=torch.float32,
        ),
        alignedFeatures=(
            np.load(featuresPath)
            if featuresPath.exists()
            else None
        ),
    )


def loadPriceScaler(path, trainRows):
    values = json.loads(path.read_text(encoding="utf-8"))
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(values["mean"], dtype=float)
    scaler.scale_ = np.asarray(values["scale"], dtype=float)
    scaler.var_ = np.asarray(values["var"], dtype=float)
    scaler.n_features_in_ = int(values["n_features_in"])
    scaler.n_samples_seen_ = int(values.get("n_samples_seen", trainRows))
    return scaler


def normalizedPrices(
    frame,
    scaler,
    priceColumn,
):
    return scaler.transform(frame[[priceColumn]].values).flatten()


def buildPricePartition(
    frame,
    scaler,
    priceColumn,
    windowSize,
):
    inputs, targets = createPriceSequences(
        normalizedPrices(frame, scaler, priceColumn),
        windowSize,
    )
    return ForecastingPartition(frame=frame, inputs=inputs, targets=targets)


def buildFeatureData(
    frames,
    scaler,
    featureBuilder,
    priceColumn,
    windowSize,
):
    return ForecastingData(
        train=buildFeaturePartition(
            frames["train"], scaler, featureBuilder(frames["train"]), priceColumn, windowSize
        ),
        validation=buildFeaturePartition(
            frames["validation"],
            scaler,
            featureBuilder(frames["validation"]),
            priceColumn,
            windowSize,
        ),
        test=buildFeaturePartition(
            frames["test"], scaler, featureBuilder(frames["test"]), priceColumn, windowSize
        ),
        priceScaler=scaler,
    )


def buildFeaturePartition(
    frame,
    scaler,
    features,
    priceColumn,
    windowSize,
):
    inputs, targets = createMultimodalSequences(
        normalizedPrices(frame, scaler, priceColumn),
        features,
        windowSize,
    )
    return ForecastingPartition(
        frame=frame,
        inputs=inputs,
        targets=targets,
        alignedFeatures=features,
    )
