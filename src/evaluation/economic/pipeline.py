import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.config.files import loadMapping as readMapping, resolvePath, writeJson
from src.statistics.bootstrap import testMultipleModelsCumret


def EconomicModelConfig(
    checkpointPath,
    predictionColumn,
    signalColumn,
    resultName,
    predictionKey = "predicoes",
):

    return dict(
        checkpointPath=checkpointPath,
        predictionColumn=predictionColumn,
        signalColumn=signalColumn,
        resultName=resultName,
        predictionKey=predictionKey,
    )


def NaiveSignalConfig(
    signalColumn = "ingenuo_c",
    resultName = "ingenuo",
):

    return dict(signalColumn=signalColumn, resultName=resultName)


def EconomicEvaluationConfig(**values):
    defaults = {
        "testSize": 490,
        "priceColumn": "preco",
        "variationColumn": "var",
        "naiveSignal": NaiveSignalConfig(),
        "blockLengths": (10,),
        "numBootstrap": 10000,
        "seed": 42,
        "signalOrder": (),
    }
    return dict(**{**defaults, **values})


def loadCheckpointPredictions(
    models,
):

    predictions = {}
    for modelName, source in models.items():
        checkpoint = torch.load(source["checkpointPath"], map_location="cpu", weights_only=False)
        testMetrics = checkpoint["metricas_teste"]
        predictions[modelName] = np.asarray(testMetrics[source["predictionKey"]])
    return predictions


def buildSignalFrame(
    priceFrame,
    modelPredictions,
    config,
):

    frame = priceFrame.iloc[-config["testSize"] :].copy()
    frame[config["variationColumn"]] = (
        (frame[config["priceColumn"]] - frame[config["priceColumn"]].shift(1))
        / frame[config["priceColumn"]].shift(1)
        * 100
    )

    for modelName, modelConfig in config["models"].items():
        predictions = np.asarray(modelPredictions[modelName], dtype=float)
        padding = config["testSize"] - len(predictions)
        columnValues = np.concatenate(
            [
                np.full(padding, np.nan, dtype=float),
                predictions.reshape(-1),
            ],
        )
        frame[modelConfig["predictionColumn"]] = columnValues
        frame[modelConfig["signalColumn"]] = np.where(
            frame[modelConfig["predictionColumn"]]
            - frame[config["priceColumn"]].shift(1)
            > 0,
            1,
            -1,
        )

    naiveChange = (
        frame[config["priceColumn"]].shift(1)
        - frame[config["priceColumn"]].shift(2)
    )
    frame[config["naiveSignal"]["signalColumn"]] = np.where(
        naiveChange.isna(),
        np.nan,
        np.where(naiveChange > 0, 1, -1),
    )
    return frame.dropna()


def runEconomicEvaluation(
    config,
):

    priceFrame = pd.read_csv(config["priceDataPath"])
    predictions = loadCheckpointPredictions(config["models"])
    signalFrame = buildSignalFrame(priceFrame, predictions, config)
    signalColumnMap = signalColumns(config)
    returnFrame = buildReturnFrame(
        signalFrame,
        priceColumn=config["priceColumn"],
        signalColumns=signalColumnMap,
    )
    config["outputDirectory"].mkdir(parents=True, exist_ok=True)
    results = testMultipleModelsCumret(
        signalFrame,
        priceCol=config["priceColumn"],
        modelSignalCols=signalColumnMap,
        signalMode=True,
        blockLengths=config["blockLengths"],
        numBootstrap=config["numBootstrap"],
        seed=config["seed"],
    )
    outputPaths = saveEconomicOutputs(
        signalFrame,
        returnFrame,
        signalColumnMap,
        results,
        config["outputDirectory"],
    )
    outputPaths["manifest"] = writeEconomicManifest(
        config,
        signalFrame,
        returnFrame,
        signalColumnMap,
        results,
        outputPaths,
    )
    return {
        "signalFrame": signalFrame,
        "signalColumns": signalColumnMap,
        "returnFrame": returnFrame,
        "bootstrapResults": results,
        "outputPaths": outputPaths,
    }


def saveEconomicOutputs(
    signalFrame,
    returnFrame,
    signalColumns,
    bootstrapResults,
    outputDirectory,
):

    outputDirectory.mkdir(parents=True, exist_ok=True)
    signalsPath = outputDirectory / "sinais.csv"
    returnsPath = outputDirectory / "retornos_modelos.csv"
    resultsPath = outputDirectory / "resultados_bootstrap.json"
    differencesPath = outputDirectory / "diferencas_bootstrap.csv"
    signalFrame.to_csv(signalsPath, index=False)
    returnFrame.to_csv(returnsPath, index=False)

    summary = {
        "colunas_sinal": signalColumns,
        "modelos": {},
    }
    differenceRows = []
    for modelName, byBlock in bootstrapResults.items():
        summary["modelos"][modelName] = {}
        for blockLength, result in byBlock.items():
            blockKey = str(blockLength)
            summary["modelos"][modelName][blockKey] = {
                "n_dias": int(result["nDays"]),
                "retorno_acumulado_modelo": float(result["cumulativeReturnModel"]),
                "media_diaria_modelo": float(result["meanDailyModel"]),
                "sharpe_modelo": float(result["sharpeModel"]),
                "drawdown_maximo_modelo": float(result["maximumDrawdownModel"]),
                "p_unicaudal": float(result["pOneSided"]),
                "p_bicaudal": float(result["pTwoSided"]),
                "intervalo_90_diferenca": [
                    float(result["confidenceInterval90"][0]),
                    float(result["confidenceInterval90"][1]),
                ],
                "diferenca_observada": float(result["observedDifference"]),
                "tamanho_bloco": int(result["blockLength"]),
            }
            for index, value in enumerate(result["bootstrapDifferences"]):
                differenceRows.append(
                    {
                        "modelo": modelName,
                        "tamanho_bloco": int(blockLength),
                        "indice": index,
                        "diferenca": float(value),
                    }
                )

    writeJson(resultsPath, summary)
    pd.DataFrame(differenceRows).to_csv(differencesPath, index=False)
    return {
        "signals": signalsPath,
        "returns": returnsPath,
        "results": resultsPath,
        "differences": differencesPath,
    }


def buildEconomicManifest(
    config,
    signalFrame,
    returnFrame,
    signalColumns,
    bootstrapResults,
    outputPaths,
):

    differenceCount = sum(
        len(result["bootstrapDifferences"])
        for byBlock in bootstrapResults.values()
        for result in byBlock.values()
    )
    return {
        "dados": {
            "precos": str(config["priceDataPath"]),
            "tamanho_teste": config["testSize"],
            "coluna_preco": config["priceColumn"],
            "coluna_variacao": config["variationColumn"],
        },
        "modelos": {
            modelName: {
                "checkpoint": str(source["checkpointPath"]),
                "coluna_previsao": source["predictionColumn"],
                "coluna_sinal": source["signalColumn"],
                "nome_resultado": source["resultName"],
                "chave_previsao": source["predictionKey"],
            }
            for modelName, source in config["models"].items()
        },
        "sinal_ingenuo": {
            "coluna_sinal": config["naiveSignal"]["signalColumn"],
            "nome_resultado": config["naiveSignal"]["resultName"],
        },
        "bootstrap": {
            "tamanhos_bloco": list(config["blockLengths"]),
            "num_bootstrap": config["numBootstrap"],
            "seed": config["seed"],
        },
        "ordem_sinais": list(config["signalOrder"]),
        "colunas_sinal": signalColumns,
        "linhas": {
            "sinais": int(len(signalFrame)),
            "retornos": int(len(returnFrame)),
            "diferencas_bootstrap": int(differenceCount),
        },
        "arquivos": {
            key: str(path)
            for key, path in sorted(outputPaths.items())
            if key != "manifest"
        },
    }


def writeEconomicManifest(
    config,
    signalFrame,
    returnFrame,
    signalColumns,
    bootstrapResults,
    outputPaths,
):

    path = config["outputDirectory"] / "manifesto_avaliacao_economica.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    writeJson(
        path,
        buildEconomicManifest(
            config,
            signalFrame,
            returnFrame,
            signalColumns,
            bootstrapResults,
            outputPaths,
        ),
    )
    return path


def buildReturnFrame(
    signalFrame,
    priceColumn,
    signalColumns,
):

    prices = signalFrame[priceColumn].to_numpy()
    marketReturns = np.concatenate(
        ([0.0], (prices[1:] - prices[:-1]) / prices[:-1])
    )
    rows = {
        "retorno_mercado": marketReturns,
    }
    for modelName, columnName in signalColumns.items():
        signals = signalFrame[columnName].fillna(0).to_numpy()
        rows[modelName] = signals * marketReturns
    return pd.DataFrame(rows)


def loadEconomicEvaluationConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Economic evaluation configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    modelConfigs = {
        str(modelName): EconomicModelConfig(
            checkpointPath=resolvePath(root, values["checkpoint_dir"])
            / str(values.get("checkpoint_filename", "checkpoint_completo.pth")),
            predictionColumn=str(values["prediction_column"]),
            signalColumn=str(values["signal_column"]),
            resultName=str(values["result_name"]),
            predictionKey=str(values.get("prediction_key", "predicoes")),
        )
        for modelName, values in data["models"].items()
    }
    bootstrap = data["bootstrap"]
    naive = data.get("naive_signal", {})
    return EconomicEvaluationConfig(
        priceDataPath=resolvePath(root, data["data"]["price_data_path"]),
        models=modelConfigs,
        outputDirectory=resolvePath(root, data["output"]["directory"]),
        testSize=int(data["data"].get("test_size", 490)),
        priceColumn=str(data["data"].get("price_value_column", "preco")),
        variationColumn=str(data["data"].get("variation_column", "var")),
        naiveSignal=NaiveSignalConfig(
            signalColumn=str(naive.get("signal_column", "ingenuo_c")),
            resultName=str(naive.get("result_name", "ingenuo")),
        ),
        blockLengths=tuple(int(value) for value in bootstrap.get("block_lengths", [10])),
        numBootstrap=int(bootstrap.get("num_bootstrap", 10000)),
        seed=int(bootstrap.get("seed", 42)),
        signalOrder=tuple(str(value) for value in data.get("signal_order", ())),
    )


def main(argv = None):

    parser = argparse.ArgumentParser(description="Evaluate economic forecasting signals.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)

    result = runEconomicEvaluation(loadEconomicEvaluationConfig(args.config))
    print(f"rows: {len(result['signalFrame'])}")
    for modelName, byBlock in result["bootstrapResults"].items():
        for blockLength, values in byBlock.items():
            print(
                f"{modelName} block={blockLength} "
                f"cumret={values['cumulativeReturnModel']:.12g} "
                f"p_one_sided={values['pOneSided']:.12g}"
            )
    return 0


def signalColumns(config):
    available = {
        model["resultName"]: model["signalColumn"]
        for model in config["models"].values()
    }
    available[config["naiveSignal"]["resultName"]] = config["naiveSignal"]["signalColumn"]
    if not config["signalOrder"]:
        return available
    columns = {}
    for name in config["signalOrder"]:
        columns[name] = available[name]
    return columns
