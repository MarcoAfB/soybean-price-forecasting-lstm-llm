import numpy as np


def createUnivariateWindows(
    values,
    windowSize,
):

    if windowSize <= 0:
        raise ValueError("window_size must be positive.")
    series = np.asarray(values).reshape(-1)
    features = []
    targets = []
    for index in range(windowSize, len(series)):
        features.append(series[index - windowSize : index].reshape(-1, 1))
        targets.append(float(series[index]))
    return np.asarray(features), np.asarray(targets).reshape(-1, 1)


def createFeatureWindows(
    prices,
    features,
    windowSize,
):

    if windowSize <= 0:
        raise ValueError("window_size must be positive.")
    priceSeries = np.asarray(prices).reshape(-1)
    featureMatrix = np.asarray(features)
    if len(priceSeries) != len(featureMatrix):
        raise ValueError("prices and features must have the same number of rows.")

    windows = []
    targets = []
    for index in range(windowSize, len(priceSeries)):
        priceWindow = priceSeries[index - windowSize : index].reshape(-1, 1)
        featureWindow = featureMatrix[index - windowSize : index]
        windows.append(np.concatenate([priceWindow, featureWindow], axis=1))
        targets.append(float(priceSeries[index]))
    return np.asarray(windows), np.asarray(targets).reshape(-1, 1)
