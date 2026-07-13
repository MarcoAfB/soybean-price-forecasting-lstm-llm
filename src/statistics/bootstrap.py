from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def pairedStationaryBootstrapCumretTest(
    modelReturns,
    marketReturns,
    numBootstrap = 10000,
    blockLength = 10,
    seed = 42,
):
    from arch.bootstrap import StationaryBootstrap
    from src.evaluation.economic.returns import (
        cumulativeReturn,
        maximumDrawdown,
        sharpeRatio,
    )

    modelReturns = np.asarray(modelReturns, dtype=float)
    marketReturns = np.asarray(marketReturns, dtype=float)
    if modelReturns.shape[0] != marketReturns.shape[0]:
        raise ValueError("model_returns and market_returns must have the same length.")

    observedModelCumret = cumulativeReturn(modelReturns)
    observedMarketCumret = cumulativeReturn(marketReturns)
    observedDiff = observedModelCumret - observedMarketCumret
    meanDailyModel = float(np.mean(modelReturns))
    sharpeModel = sharpeRatio(modelReturns)
    maximumDrawdownModel = maximumDrawdown(modelReturns)

    bootstrap = StationaryBootstrap(
        blockLength,
        modelReturns,
        marketReturns,
        seed=int(seed),
    )
    bootstrapDifferences = np.empty(numBootstrap, dtype=float)

    for index, sample in zip(range(numBootstrap), bootstrap.bootstrap(numBootstrap)):
        sampledModel = sample[0][0]
        sampledMarket = sample[0][1]
        bootstrapDifferences[index] = (
            cumulativeReturn(sampledModel) - cumulativeReturn(sampledMarket)
        )

    pOneSided = float(np.mean(bootstrapDifferences <= 0.0))
    pTwoSided = float(
        np.mean(np.abs(bootstrapDifferences) >= abs(observedDiff))
    )
    confidenceLow, confidenceHigh = np.percentile(
        bootstrapDifferences,
        [5, 95],
    )

    return {
        "nDays": len(modelReturns),
        "cumulativeReturnModel": observedModelCumret,
        "meanDailyModel": meanDailyModel,
        "sharpeModel": sharpeModel,
        "maximumDrawdownModel": maximumDrawdownModel,
        "bootstrapDifferences": bootstrapDifferences,
        "pOneSided": pOneSided,
        "pTwoSided": pTwoSided,
        "confidenceInterval90": (float(confidenceLow), float(confidenceHigh)),
        "observedDifference": observedDiff,
        "blockLength": blockLength,
    }


def testMultipleModelsCumret(
    df,
    priceCol,
    modelSignalCols,
    marketReturnsCol = None,
    signalMode = True,
    blockLengths = (10,),
    numBootstrap = 10000,
    seed = 42,
):
    if signalMode:
        prices = df[priceCol].values
        marketReturns = np.concatenate(
            ([0.0], (prices[1:] - prices[:-1]) / prices[:-1])
        )
    else:
        if marketReturnsCol is None:
            raise ValueError("market_returns_col is required when signal_mode is False.")
        marketReturns = df[marketReturnsCol].fillna(0).values

    results = {}

    for modelName, modelCol in modelSignalCols.items():
        results[modelName] = {}

        if signalMode:
            signals = df[modelCol].fillna(0).values
            modelReturns = signals * marketReturns
        else:
            modelReturns = df[modelCol].fillna(0).values

        for blockLength in blockLengths:
            result = pairedStationaryBootstrapCumretTest(
                modelReturns=modelReturns,
                marketReturns=marketReturns,
                numBootstrap=numBootstrap,
                blockLength=blockLength,
                seed=seed,
            )
            results[modelName][blockLength] = result

    return results
