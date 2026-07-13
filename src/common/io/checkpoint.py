

from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer


def saveTrainingCheckpoint(
    path,
    model,
    optimizer = None,
    hyperparameters = None,
    trainingResults = None,
    testMetrics = None,
    validationMetrics = None,
    epoch = None,
    bestValidationLoss = None,
    bestValidationMape = None,
    extra = None,
):
    resolvedPath = Path(path).resolve()
    resolvedPath.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "modelo_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        checkpoint["otimizador_state_dict"] = optimizer.state_dict()
    if hyperparameters is not None:
        checkpoint["hiperparametros"] = hyperparameters
    if trainingResults is not None:
        checkpoint["metricas_treino"] = trainingResults
    if testMetrics is not None:
        checkpoint["metricas_teste"] = testMetrics
    if validationMetrics is not None:
        checkpoint["metricas_validacao"] = validationMetrics
    if epoch is not None:
        checkpoint["epoca"] = epoch
    if bestValidationLoss is not None:
        checkpoint["melhorPerdaValidacao"] = bestValidationLoss
    if bestValidationMape is not None:
        checkpoint["melhorMapeValidacao"] = bestValidationMape
    if extra is not None:
        checkpoint.update(extra)

    torch.save(checkpoint, resolvedPath)
    return resolvedPath


def loadTrainingCheckpoint(
    path,
    mapLocation = "cpu",
):
    resolvedPath = Path(path).resolve()
    return torch.load(resolvedPath, map_location=mapLocation, weights_only=False)


def loadModelWeights(
    path,
    model,
    mapLocation = "cpu",
    strict = True,
):
    checkpoint = loadTrainingCheckpoint(path, mapLocation=mapLocation)
    model.load_state_dict(checkpoint["modelo_state_dict"], strict=strict)
    return model


def saveModelWeights(
    path,
    model,
):
    resolvedPath = Path(path).resolve()
    resolvedPath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), resolvedPath)
    return resolvedPath
