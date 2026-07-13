import numpy as np
import pandas as pd


def runModelConfidenceSet(
    squaredErrors,
    alpha = 0.10,
    replications = 1000,
    blockSize = 1,
    method = "max",
    bootstrap = "stationary",
    seed = None,
):
    from arch.bootstrap import MCS

    mcsTest = MCS(
        squaredErrors,
        size=alpha,
        reps=replications,
        block_size=blockSize,
        method=method,
        bootstrap=bootstrap,
        seed=seed,
    )
    mcsTest.compute()

    includedDf = mcsTest.included
    excludedDf = mcsTest.excluded
    pvalues = mcsTest.pvalues

    includedModels = tuple(str(value) for value in includedDf)
    excludedModels = tuple(str(value) for value in excludedDf)

    pValuesDict = {}
    if pvalues is not None:
        for modelName in pvalues.index:
            pValuesDict[str(modelName)] = float(pvalues.loc[modelName].iloc[0])

    return {
        "includedModels": includedModels,
        "excludedModels": excludedModels,
        "pValues": pValuesDict,
        "alpha": alpha,
    }


def filterHighVolatilityDays(
    prices,
    errors,
    thresholdPct = 0.85,
):
    pricesArr = np.asarray(prices, dtype=float)
    priceFrame = pd.DataFrame(pricesArr)
    percentageChange = (
        (priceFrame - priceFrame.shift(1)) * 100 / priceFrame
    ).iloc[:, 0]
    mask = percentageChange.abs() >= thresholdPct
    return errors[mask.iloc[: len(errors)].to_numpy()].copy()


def filterWorstModelDays(
    errors,
    modelName,
    sortedPosition = 228,
):
    threshold = errors[modelName].sort_values().iloc[sortedPosition]
    return errors[errors[modelName] > threshold].copy()


def buildSquaredErrorFrame(
    prices,
    modelPredictions,
):

    priceValues = np.asarray(prices, dtype=float)
    naivePredictions = np.roll(priceValues, 1)[1:]
    predictions = {
        name: np.asarray(values, dtype=float).reshape(-1)
        for name, values in modelPredictions.items()
    }
    predictions["Naive_Baseline"] = naivePredictions

    minimumSize = min(len(values) for values in predictions.values())
    actual = priceValues[-minimumSize:]
    return pd.DataFrame(
        {
            name: (actual - values[-minimumSize:]) ** 2
            for name, values in predictions.items()
        }
    )
