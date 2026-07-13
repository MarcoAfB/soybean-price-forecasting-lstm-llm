

import csv

import joblib
import torch
from torch import nn
from torch.optim import Optimizer

from src.common.config.files import writeJson
from src.common.io.runtime import currentTimestamp, prepareDirectory




def saveForecastingOutputs(
    outputDirectory,
    model,
    optimizer,
    scaler,
    hyperparameters,
    trainingResults,
    testMetrics,
    validationMetrics,
    kind,
    *,
    timestamp = None,
):
    output = prepareDirectory(outputDirectory)
    weightNames = {
        "price": "modelo_lstm_final.pth",
        "tanh": "modelo_lstm_llm_tanh_final.pth",
        "probability": "modelo_lstm_llm_probabilidade_final.pth",
    }
    trainingKeys = {
        "price": (
            "melhorEpoca",
            "melhorPerdaValidacao",
            "melhorMapeValidacao",
        ),
        "tanh": ("bestEpoch", "bestValidationLoss", "bestValidationMape"),
        "probability": (
            "bestEpoch",
            "bestValidationLoss",
            "bestValidationMape",
        ),
    }
    bestEpochKey, bestLossKey, bestMapeKey = trainingKeys[kind]
    totalParameters = sum(parameter.numel() for parameter in model.parameters())

    weightsPath = output / weightNames[kind]
    checkpointPath = output / "checkpoint_completo.pth"
    scalerPath = output / "normalizador.pkl"
    resultsPath = output / "resultados_finais.json"
    predictionsPath = output / "previsoes_teste.csv"

    torch.save(model.state_dict(), weightsPath)
    torch.save(
        {
            "modelo_state_dict": model.state_dict(),
            "otimizador_state_dict": optimizer.state_dict(),
            "hiperparametros": hyperparameters,
            "metricas_treino": trainingResults,
            "metricas_teste": testMetrics,
            "metricas_validacao": validationMetrics,
        },
        checkpointPath,
    )
    joblib.dump(scaler, scalerPath)

    results = {
        "hiperparametros": hyperparameters,
        "numeroParametros": totalParameters,
        "melhorEpoca": trainingResults[bestEpochKey],
        "melhorPerdaValidacao": float(trainingResults[bestLossKey]),
        "melhorMapeValidacao": float(trainingResults[bestMapeKey]),
        **forecastTrainingSummary(trainingResults),
        "metricas_teste": forecastMetrics(testMetrics),
        "metricas_validacao": forecastMetrics(validationMetrics),
        "dataHora": timestamp or currentTimestamp(),
    }
    writeJson(resultsPath, results, ensureAscii=True)
    writeForecastPredictions(predictionsPath, testMetrics)

    return {
        "weights": weightsPath,
        "checkpoint": checkpointPath,
        "scaler": scalerPath,
        "results": resultsPath,
        "predictions": predictionsPath,
    }


def saveJointForecastingOutputs(
    outputDirectory,
    model,
    optimizer,
    scaler,
    hyperparameters,
    trainingResults,
    testMetrics,
    validationMetrics,
    kind,
    parameterCounts,
    componentMetrics,
    *,
    timestamp = None,
):
    output = prepareDirectory(outputDirectory)
    weightsPath = output / "modelo_completo.pth"
    checkpointPath = output / "checkpoint_completo.pth"
    scalerPath = output / "normalizador.pkl"
    resultsPath = output / "resultados_finais.json"
    predictionsPath = output / "previsoes_teste.csv"

    torch.save(model.state_dict(), weightsPath)
    checkpoint = {
        "modelo_state_dict": model.state_dict(),
        "otimizador_state_dict": optimizer.state_dict(),
        "hiperparametros": hyperparameters,
        "metricas_treino": trainingResults,
        "metricas_teste": testMetrics,
        "metricas_validacao": validationMetrics,
    }
    checkpoint.update(componentMetrics)
    torch.save(checkpoint, checkpointPath)
    joblib.dump(scaler, scalerPath)

    if kind == "tanh":
        countFields = {
            "numeroParametrosTotal": parameterCounts["total"],
            "numeroParametrosTreinaveis": parameterCounts["trainable"],
            "numeroParametrosCabecaLLM": parameterCounts["llm"],
            "numeroParametrosLSTM": parameterCounts["lstm"],
        }
    else:
        countFields = {
            "numeroParametrosTotal": parameterCounts["total"],
            "numeroParametrosTreinaveis": parameterCounts["trainable"],
            "numeroParametrosTreinaviisLLM": parameterCounts["llm"],
            "numeroParametrosLSTM": parameterCounts["lstm"],
        }

    results = {
        "hiperparametros": hyperparameters,
        **countFields,
        "melhorEpoca": trainingResults["melhorEpoca"],
        "melhorPerdaValidacao": float(
            trainingResults["melhorPerdaValidacao"]
        ),
        "melhorMapeValidacao": float(
            trainingResults["melhorMapeValidacao"]
        ),
        **forecastTrainingSummary(trainingResults),
        "metricas_teste": forecastMetrics(testMetrics),
        "metricas_validacao": forecastMetrics(validationMetrics),
        "dataHora": timestamp or currentTimestamp(),
    }
    writeJson(resultsPath, results, ensureAscii=False)
    writeForecastPredictions(predictionsPath, testMetrics)

    return {
        "weights": weightsPath,
        "checkpoint": checkpointPath,
        "scaler": scalerPath,
        "results": resultsPath,
        "predictions": predictionsPath,
    }


def saveTanhSentimentOutputs(
    outputDirectory,
    model,
    optimizer,
    hyperparameters,
    trainingResults,
    testMetrics,
    validationMetrics,
    *,
    timestamp = None,
):
    output = prepareDirectory(outputDirectory)
    weightsPath = output / "modelo_bert_final.pth"
    checkpointPath = output / "checkpoint_completo.pth"
    resultsPath = output / "resultados_finais.json"
    totalParameters = sum(parameter.numel() for parameter in model.parameters())
    trainableParameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    torch.save(model.state_dict(), weightsPath)
    torch.save(
        {
            "modelo_state_dict": model.state_dict(),
            "otimizador_state_dict": optimizer.state_dict(),
            "hiperparametros": hyperparameters,
            "metricas_treino": trainingResults,
            "metricas_teste": testMetrics,
            "metricas_validacao": validationMetrics,
            "numero_parametros": totalParameters,
            "numero_treinaveis": trainableParameters,
        },
        checkpointPath,
    )
    results = {
        "hiperparametros": hyperparameters,
        "numeroParametros": totalParameters,
        "numeroTreinaveis": trainableParameters,
        "melhorEpoca": trainingResults["bestEpoch"],
        "melhorPerdaValidacao": float(
            trainingResults["bestValidationLoss"]
        ),
        "melhorMaeValidacao": float(trainingResults["bestValidationMae"]),
        "metricas_teste": tanhMetrics(testMetrics),
        "metricas_validacao": tanhMetrics(validationMetrics),
        "dataHora": timestamp or currentTimestamp(),
    }
    writeJson(resultsPath, results, ensureAscii=False)
    return {
        "weights": weightsPath,
        "checkpoint": checkpointPath,
        "results": resultsPath,
    }


def saveProbabilitySentimentOutputs(
    outputDirectory,
    model,
    optimizer,
    hyperparameters,
    trainingResults,
    testMetrics,
    validationMetrics,
    distributions,
    *,
    timestamp = None,
):
    output = prepareDirectory(outputDirectory)
    weightsPath = output / "modelo_llm_probabilidade_final.pth"
    checkpointPath = output / "complete_checkpoint.pth"
    resultsPath = output / "final_results.json"
    totalParameters = sum(parameter.numel() for parameter in model.parameters())
    trainableParameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    torch.save(model.state_dict(), weightsPath)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "hyperparameters": hyperparameters,
            "train_metrics": trainingResults,
            "test_metrics": testMetrics,
            "validation_metrics": validationMetrics,
            "num_parameters": totalParameters,
            "num_trainable": trainableParameters,
            "train_distribution": distributions["train"],
            "validation_distribution": distributions["validation"],
            "test_distribution": distributions["test"],
        },
        checkpointPath,
    )
    results = {
        "hyperparameters": hyperparameters,
        "numParameters": totalParameters,
        "numTrainable": trainableParameters,
        "bestEpoch": trainingResults["bestEpoch"],
        "bestValidationLoss": float(trainingResults["bestValidationLoss"]),
        "bestValidationAccuracy": float(
            trainingResults["bestValidationAccuracy"]
        ),
        "test_metrics": {
            "loss": float(testMetrics["loss"]),
            "accuracy": float(testMetrics["accuracy"]),
        },
        "validation_metrics": {
            "loss": float(validationMetrics["loss"]),
            "accuracy": float(validationMetrics["accuracy"]),
        },
        "outputType": "probabilistic_softmax",
        "lossFunction": "CrossEntropyLoss",
        "dateTime": timestamp or currentTimestamp(),
    }
    writeJson(resultsPath, results, ensureAscii=False)
    return {
        "weights": weightsPath,
        "checkpoint": checkpointPath,
        "results": resultsPath,
    }


def forecastMetrics(metrics):
    return {
        "mse": float(metrics["mse"]),
        "rmse": float(metrics["rmse"]),
        "mae": float(metrics["mae"]),
        "r2": float(metrics["r2"]),
        "mape": float(metrics["mape"]),
    }


def forecastTrainingSummary(trainingResults):
    mappings = {
        "melhorPerdaTreino": ("melhorPerdaTreino", "bestTrainingLoss"),
        "melhorMapeTreino": ("melhorMapeTreino", "bestTrainingMape"),
        "melhorMaeTreino": ("melhorMaeTreino", "bestTrainingMae"),
        "melhorRmseTreino": ("melhorRmseTreino", "bestTrainingRmse"),
        "melhorR2Treino": ("melhorR2Treino", "bestTrainingR2"),
        "melhorMaeValidacao": ("melhorMaeValidacao", "bestValidationMae"),
        "melhorRmseValidacao": ("melhorRmseValidacao", "bestValidationRmse"),
        "melhorR2Validacao": ("melhorR2Validacao", "bestValidationR2"),
    }
    values = {}
    for outputKey, candidates in mappings.items():
        value = firstTrainingValue(trainingResults, candidates)
        if value is not None:
            values[outputKey] = float(value)
    return values


def firstTrainingValue(
    trainingResults,
    names,
):
    for name in names:
        if name in trainingResults:
            return trainingResults[name]
    return None


def tanhMetrics(metrics):
    return {
        "mse": float(metrics["mse"]),
        "rmse": float(metrics["rmse"]),
        "mae": float(metrics["mae"]),
        "acuracia": float(metrics["accuracy"]),
    }


def writeForecastPredictions(path, metrics):
    targets = metricValues(metrics, ("valores_reais", "realValues"))
    predictions = metricValues(metrics, ("predicoes", "predictions"))
    if len(targets) != len(predictions):
        raise ValueError("Quantidade de previsoes e valores reais difere.")
    with path.open("w", encoding="utf-8", newline="") as filePointer:
        writer = csv.writer(filePointer)
        writer.writerow(["valor_real", "previsao"])
        for target, prediction in zip(targets, predictions):
            writer.writerow([float(target), float(prediction)])


def metricValues(metrics, keys):
    for key in keys:
        if key in metrics:
            return flattenValues(metrics[key])
    raise KeyError(keys[0])


def flattenValues(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        flattened = []
        for item in value:
            flattened.extend(flattenValues(item))
        return flattened
    return [value]

