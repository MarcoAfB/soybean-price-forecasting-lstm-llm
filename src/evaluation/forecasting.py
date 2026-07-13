import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.config.files import loadMapping as readMapping, resolvePath, writeJson
from src.statistics.mcs import (
    buildSquaredErrorFrame,
    filterHighVolatilityDays,
    filterWorstModelDays,
    runModelConfidenceSet,
)


def ForecastCheckpoint(path, predictionKey = "predicoes"):

    return dict(path=path, predictionKey=predictionKey)


def StatisticalEvaluationConfig(**values):
    defaults = {
        "testSize": 490,
        "priceColumn": "preco",
        "alpha": 0.10,
        "replications": 1000,
        "blockSize": 1,
        "method": "max",
        "bootstrap": "stationary",
        "highVolatilityThreshold": 0.85,
        "worstModelName": "LSTM_LLM_Probabilidade",
        "worstSortedPosition": 228,
    }
    return dict(**{**defaults, **values})


def loadCheckpointPredictions(
    checkpoints,
):
    predictions = {}
    for modelName, source in checkpoints.items():
        checkpoint = torch.load(source["path"], map_location="cpu", weights_only=False)
        testMetrics = checkpoint["metricas_teste"]
        predictions[modelName] = np.asarray(
            testMetrics[source["predictionKey"]]
        )
    return predictions


def evaluateForecastCheckpoints(
    prices,
    modelPredictions,
    config,
):
    priceValues = np.asarray(prices, dtype=float)[-config["testSize"] :]
    errors = buildSquaredErrorFrame(priceValues, modelPredictions)
    alignedForecasts = buildAlignedForecastFrame(priceValues, modelPredictions)
    actual = priceValues[-len(errors) :]
    summaries = {}
    for modelName in errors.columns:
        modelErrors = errors[modelName].to_numpy()
        modelValues = actual - np.sqrt(modelErrors)
        if modelName in modelPredictions:
            modelValues = np.asarray(modelPredictions[modelName])[-len(errors) :]
        elif modelName == "Naive_Baseline":
            modelValues = np.roll(priceValues, 1)[1:][-len(errors) :]
        summaries[modelName] = {
            "mae": float(np.mean(np.abs(actual - modelValues))),
            "mape": float(np.mean(np.abs((actual - modelValues) / actual)) * 100),
        }

    fullResult = runMcs(errors, config)
    highVolatility = filterHighVolatilityDays(
        priceValues,
        errors,
        thresholdPct=config["highVolatilityThreshold"],
    )
    highResult = runMcs(highVolatility, config)

    worst = filterWorstModelDays(
        errors,
        modelName=config["worstModelName"],
        sortedPosition=config["worstSortedPosition"],
    )
    priceFrame = pd.DataFrame(priceValues)
    percentageChange = (priceFrame - priceFrame.shift(1)) * 100 / priceFrame
    worst["p"] = percentageChange.iloc[:, 0]
    worst = worst.set_axis(range(len(worst)), axis=0)
    worstResult = runMcs(worst, config)

    return {
        "squaredErrors": errors,
        "highVolatilityErrors": highVolatility,
        "worstModelErrors": worst,
        "alignedForecasts": alignedForecasts,
        "summaries": summaries,
        "fullSample": fullResult,
        "highVolatility": highResult,
        "worstModelDays": worstResult,
    }


def runStatisticalEvaluation(
    config,
):
    priceData = pd.read_csv(config["priceDataPath"])
    prices = priceData[config["priceColumn"]].to_numpy()
    predictions = loadCheckpointPredictions(config["checkpoints"])
    config["outputDirectory"].mkdir(parents=True, exist_ok=True)
    result = evaluateForecastCheckpoints(prices, predictions, config)
    outputPaths = saveStatisticalOutputs(result, config["outputDirectory"])
    outputPaths["manifest"] = writeStatisticalManifest(
        config,
        result,
        outputPaths,
    )
    return {
        "squaredErrors": result["squaredErrors"],
        "highVolatilityErrors": result["highVolatilityErrors"],
        "worstModelErrors": result["worstModelErrors"],
        "alignedForecasts": result["alignedForecasts"],
        "summaries": result["summaries"],
        "fullSample": result["fullSample"],
        "highVolatility": result["highVolatility"],
        "worstModelDays": result["worstModelDays"],
        "outputPaths": outputPaths,
    }


def saveStatisticalOutputs(
    result,
    outputDirectory,
):

    outputDirectory.mkdir(parents=True, exist_ok=True)
    squaredErrorsPath = outputDirectory / "erros_quadrados.csv"
    highVolatilityPath = outputDirectory / "erros_alta_variacao.csv"
    worstDaysPath = outputDirectory / "erros_piores_dias.csv"
    forecastsPath = outputDirectory / "previsoes_alinhadas.csv"
    summariesPath = outputDirectory / "resumos_modelos.csv"
    mcsPath = outputDirectory / "resultados_mcs.json"

    result["squaredErrors"].to_csv(squaredErrorsPath, index=False)
    result["highVolatilityErrors"].to_csv(highVolatilityPath, index=False)
    result["worstModelErrors"].to_csv(worstDaysPath, index=False)
    if result["alignedForecasts"] is not None:
        result["alignedForecasts"].to_csv(forecastsPath, index=False)
    pd.DataFrame(
        [
            {
                "modelo": modelName,
                "mae": summary["mae"],
                "mape": summary["mape"],
            }
            for modelName, summary in result["summaries"].items()
        ]
    ).to_csv(summariesPath, index=False)
    writeJson(
        mcsPath,
        {
            "amostra_completa": mcsToMapping(result["fullSample"]),
            "alta_variacao": mcsToMapping(result["highVolatility"]),
            "piores_dias": mcsToMapping(result["worstModelDays"]),
        },
    )
    paths = {
        "squared_errors": squaredErrorsPath,
        "high_volatility_errors": highVolatilityPath,
        "worst_model_errors": worstDaysPath,
        "summaries": summariesPath,
        "mcs": mcsPath,
    }
    if result["alignedForecasts"] is not None:
        paths["aligned_forecasts"] = forecastsPath
    return paths


def buildStatisticalManifest(
    config,
    result,
    outputPaths,
):

    return {
        "dados": {
            "precos": str(config["priceDataPath"]),
            "tamanho_teste": config["testSize"],
            "coluna_preco": config["priceColumn"],
        },
        "modelos": {
            modelName: {
                "checkpoint": str(source["path"]),
                "chave_previsao": source["predictionKey"],
            }
            for modelName, source in config["checkpoints"].items()
        },
        "mcs": {
            "alpha": config["alpha"],
            "replicacoes": config["replications"],
            "tamanho_bloco": config["blockSize"],
            "metodo": config["method"],
            "bootstrap": config["bootstrap"],
        },
        "filtros": {
            "limiar_alta_variacao": config["highVolatilityThreshold"],
            "modelo_piores_dias": config["worstModelName"],
            "posicao_piores_dias": config["worstSortedPosition"],
        },
        "linhas": {
            "erros_quadrados": int(len(result["squaredErrors"])),
            "erros_alta_variacao": int(len(result["highVolatilityErrors"])),
            "erros_piores_dias": int(len(result["worstModelErrors"])),
            "previsoes_alinhadas": (
                0
                if result["alignedForecasts"] is None
                else int(len(result["alignedForecasts"]))
            ),
            "resumos_modelos": int(len(result["summaries"])),
        },
        "arquivos": {
            key: str(path)
            for key, path in sorted(outputPaths.items())
            if key != "manifest"
        },
    }


def writeStatisticalManifest(
    config,
    result,
    outputPaths,
):

    path = config["outputDirectory"] / "manifesto_avaliacao_estatistica.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    writeJson(path, buildStatisticalManifest(config, result, outputPaths))
    return path


def buildAlignedForecastFrame(
    prices,
    modelPredictions,
):

    priceValues = np.asarray(prices, dtype=float)
    predictions = {
        name: np.asarray(values, dtype=float).reshape(-1)
        for name, values in modelPredictions.items()
    }
    predictions["Naive_Baseline"] = np.roll(priceValues, 1)[1:]
    minimumSize = min(len(values) for values in predictions.values())
    rows = {"real": priceValues[-minimumSize:]}
    for modelName, values in predictions.items():
        rows[modelName] = values[-minimumSize:]
    return pd.DataFrame(rows)


def loadStatisticalEvaluationConfig(
    configPath,
    projectRoot = None,
):
    data = readMapping(
        configPath,
        "Evaluation configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    mcs = data["mcs"]
    filters = mcs["filters"]
    worst = filters["worst_model_days"]
    models = data["models"]
    checkpoints = {
        str(modelName): ForecastCheckpoint(
            path=resolvePath(root, values["checkpoint_dir"])
            / str(values.get("checkpoint_filename", "checkpoint_completo.pth")),
            predictionKey=str(values.get("prediction_key", "predicoes")),
        )
        for modelName, values in models.items()
    }
    return StatisticalEvaluationConfig(
        priceDataPath=resolvePath(root, data["data"]["price_data_path"]),
        checkpoints=checkpoints,
        outputDirectory=resolvePath(root, data["output"]["directory"]),
        testSize=int(data["data"].get("test_size", 490)),
        priceColumn=str(data["data"].get("price_value_column", "preco")),
        alpha=float(mcs.get("alpha", 0.10)),
        replications=int(mcs.get("replications", 1000)),
        blockSize=int(mcs.get("block_size", 1)),
        method=str(mcs.get("method", "max")),
        bootstrap=str(mcs.get("bootstrap", "stationary")),
        highVolatilityThreshold=float(
            filters["high_volatility"].get("threshold_percent", 0.85)
        ),
        worstModelName=str(worst["model_name"]),
        worstSortedPosition=int(worst.get("sorted_position", 228)),
    )


def main(argv = None):
    parser = argparse.ArgumentParser(description="Evaluate forecasting checkpoints.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = runStatisticalEvaluation(loadStatisticalEvaluationConfig(args.config))
    for modelName, summary in result["summaries"].items():
        print(modelName)
        print(summary["mae"])
        print(summary["mape"])
    printMcs("MCS TEST", result["fullSample"])
    printMcs("MCS TEST (T-max Method, α=0.1)", result["highVolatility"])
    printMcs("MCS TEST (T-max Method, α=0.1)", result["worstModelDays"])
    return 0


def runMcs(errors, config):
    return runModelConfidenceSet(
        errors,
        alpha=config["alpha"],
        replications=config["replications"],
        blockSize=config["blockSize"],
        method=config["method"],
        bootstrap=config["bootstrap"],
    )


def printMcs(title, result):
    print(title)
    print("Models included in the Model Confidence Set:")
    print(result["includedModels"])
    print("Models excluded from the Model Confidence Set:")
    print(result["excludedModels"])
    print("P-values for each model:")
    print(result["pValues"])


def mcsToMapping(result):
    return {
        "modelos_incluidos": list(result["includedModels"]),
        "modelos_excluidos": list(result["excludedModels"]),
        "p_valores": {
            str(modelName): float(value)
            for modelName, value in result["pValues"].items()
        },
        "alpha": float(result["alpha"]),
    }
