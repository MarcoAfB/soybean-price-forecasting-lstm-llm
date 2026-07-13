import numpy as np


def mse(yTrue, yPred):

    true, pred = alignedArrays(yTrue, yPred)
    return float(np.mean((true - pred) ** 2))


def mae(yTrue, yPred):

    true, pred = alignedArrays(yTrue, yPred)
    return float(np.mean(np.abs(true - pred)))


def mape(yTrue, yPred):

    true, pred = alignedArrays(yTrue, yPred)
    nonzero = true != 0
    if not np.any(nonzero):
        return 0.0
    return float(np.mean(np.abs((true[nonzero] - pred[nonzero]) / true[nonzero])) * 100.0)


def rmse(yTrue, yPred):

    return float(np.sqrt(mse(yTrue, yPred)))


def rSquared(yTrue, yPred):

    true, pred = alignedArrays(yTrue, yPred)
    ssRes = float(np.sum((true - pred) ** 2))
    ssTot = float(np.sum((true - np.mean(true)) ** 2))
    if ssTot == 0:
        return 0.0
    return 1.0 - ssRes / ssTot


def alignedArrays(yTrue, yPred):
    true = np.asarray(yTrue, dtype=float).reshape(-1)
    pred = np.asarray(yPred, dtype=float).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    return true, pred
