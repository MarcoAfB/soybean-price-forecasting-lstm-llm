import numpy as np
import torch


def createPriceSequences(
    prices,
    windowSize,
):
    x = []
    y = []
    for i in range(windowSize, len(prices)):
        x.append(prices[i - windowSize : i].reshape(-1, 1))
        y.append(prices[i])
    xTensor = torch.tensor(np.array(x), dtype=torch.float32)
    yTensor = torch.tensor(np.array(y), dtype=torch.float32).reshape(-1, 1)
    return xTensor, yTensor


def createMultimodalSequences(
    prices,
    features,
    windowSize,
):
    x = []
    y = []
    for i in range(windowSize, len(prices)):
        priceWindow = prices[i - windowSize : i].reshape(-1, 1)
        featureWindow = features[i - windowSize : i]
        if featureWindow.ndim == 1:
            featureWindow = featureWindow.reshape(-1, 1)
        sequence = np.concatenate([priceWindow, featureWindow], axis=1)
        x.append(sequence)
        y.append(prices[i])
    xTensor = torch.tensor(np.array(x), dtype=torch.float32)
    yTensor = torch.tensor(np.array(y), dtype=torch.float32).reshape(-1, 1)
    return xTensor, yTensor
