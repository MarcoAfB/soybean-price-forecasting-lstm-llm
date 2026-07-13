import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.optim import SGD, AdamW, RMSprop
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader, TensorDataset

from src.common.config.files import (
    jsonReady,
    loadMapping as readMapping,
    optionalPath,
    resolvePath,
)
from src.common.io.experiment_outputs import saveForecastingOutputs
from src.common.seed import setSeed
from src.datasets.forecasting import (
    ForecastingData,
    buildPriceForecastingData,
    buildProbabilityForecastingData,
    buildScalarForecastingData,
    loadForecastingDataProfile,
)
from src.forecasting.models.lstm import StackedLSTM
from src.forecasting.training.evaluator import evaluateModel
from src.forecasting.training.trainer import trainForecastingModel




def ForecastingTrainingConfig(**values):
    defaults = {
        "datasetDirectory": None,
        "priceDateColumn": "data",
        "priceValueColumn": "preco",
        "dateFormat": "%Y-%m-%d",
        "sentimentDataPath": None,
        "sentimentColumn": "sentimento",
        "neutralValue": 0.0,
        "optimizerName": "RMSprop",
        "learningRate": 1e-3,
        "weightDecay": 0.0,
        "useScheduler": False,
        "schedulerName": None,
        "schedulerParams": None,
        "numWarmupEpochs": 0,
        "batchSize": 4,
        "numEpochs": 100,
        "patience": 10,
        "gradientClipNorm": 1.0,
        "seed": 42,
        "device": "auto",
    }
    return dict(**{**defaults, **values})


ForecastingTrainingResult = dict


def loadForecastingTrainingConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Forecasting training configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    model = data["model"]
    training = data["training"]
    inputData = data["data"]
    output = data["output"]
    sentiment = data.get("sentiment")
    mode = "price"
    sentimentDataPath = None
    sentimentColumn = "sentimento"
    neutralValue = 0.0
    if sentiment is not None:
        if sentiment["type"] == "tanh":
            mode = "tanh"
            sentimentColumn = str(sentiment.get("sentiment_column", "sentimento"))
            neutralValue = float(sentiment.get("neutral_value", 0.0))
        elif sentiment["type"] == "probabilistic":
            mode = "probability"
        else:
            raise ValueError("src.sentiment.type must be tanh or probabilistic.")
        sentimentDataPath = resolvePath(root, sentiment["sentiments_csv_path"])

    return ForecastingTrainingConfig(
        mode=mode,
        priceDataPath=resolvePath(root, inputData["price_data_path"]),
        outputDirectory=resolvePath(root, output["directory"]),
        inputSize=int(model["input_size"]),
        hiddenLayerSizes=tuple(int(value) for value in model["hidden_layer_sizes"]),
        numLayersPerBlock=int(model["num_layers_per_block"]),
        dropoutRate=float(model["dropout_rate"]),
        bidirectional=bool(model["bidirectional"]),
        windowSize=int(inputData["window_size"]),
        validationSize=int(inputData["validation_size"]),
        testSize=int(inputData["test_size"]),
        datasetDirectory=optionalPath(root, inputData.get("dataset_directory")),
        priceDateColumn=str(inputData.get("price_date_column", "data")),
        priceValueColumn=str(inputData.get("price_value_column", "preco")),
        dateFormat=str(inputData.get("date_format", "%Y-%m-%d")),
        sentimentDataPath=sentimentDataPath,
        sentimentColumn=sentimentColumn,
        neutralValue=neutralValue,
        optimizerName=str(training["optimizer"]),
        learningRate=float(training["learning_rate"]),
        weightDecay=float(training["weight_decay"]),
        useScheduler=bool(training.get("use_scheduler", False)),
        schedulerName=(
            None
            if training.get("scheduler_name") is None
            else str(training["scheduler_name"])
        ),
        schedulerParams=dict(training.get("scheduler_params", {})),
        numWarmupEpochs=int(training.get("num_warmup_epochs", 0)),
        batchSize=int(training["batch_size"]),
        numEpochs=int(training["num_epochs"]),
        patience=int(training["patience"]),
        gradientClipNorm=float(training.get("gradient_clip_norm", 1.0)),
        seed=int(data.get("seed", 42)),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


def buildForecastingTrainingData(config):

    if config["datasetDirectory"] is not None:
        return loadForecastingDataProfile(config["datasetDirectory"])

    priceFrame = pd.read_csv(config["priceDataPath"])
    priceFrame["data"] = pd.to_datetime(
        priceFrame[config["priceDateColumn"]],
        format=config["dateFormat"],
    )
    if config["mode"] == "price":
        return buildPriceForecastingData(
            priceFrame,
            validationSize=config["validationSize"],
            testSize=config["testSize"],
            windowSize=config["windowSize"],
            priceColumn=config["priceValueColumn"],
        )

    if config["sentimentDataPath"] is None:
        raise ValueError("sentiment_data_path is required for sentiment features.")
    sentimentFrame = pd.read_csv(config["sentimentDataPath"])
    sentimentFrame["data"] = pd.to_datetime(sentimentFrame["data"])
    if config["mode"] == "tanh":
        return buildScalarForecastingData(
            priceFrame,
            sentimentFrame,
            validationSize=config["validationSize"],
            testSize=config["testSize"],
            windowSize=config["windowSize"],
            priceColumn=config["priceValueColumn"],
            sentimentColumn=config["sentimentColumn"],
            neutralValue=config["neutralValue"],
        )
    return buildProbabilityForecastingData(
        priceFrame,
        sentimentFrame,
        validationSize=config["validationSize"],
        testSize=config["testSize"],
        windowSize=config["windowSize"],
        priceColumn=config["priceValueColumn"],
    )


def runForecastingTraining(
    config,
):

    setSeed(config["seed"])
    device = runtimeDevice(config["device"])
    data = buildForecastingTrainingData(config)
    trainLoader, validationLoader, testLoader = buildDataLoaders(
        data,
        batchSize=config["batchSize"],
        device=device,
    )
    model = buildModel(config).to(device)
    optimizer = buildOptimizer(model, config)
    scheduler = buildScheduler(optimizer, config)
    outputFormat = "price" if config["mode"] == "price" else "features"
    trainingResults = trainForecastingModel(
        model,
        trainLoader,
        validationLoader,
        optimizer,
        scheduler,
        config["numEpochs"],
        config["patience"],
        data["priceScaler"],
        numWarmupEpochs=config["numWarmupEpochs"],
        gradientClipNorm=config["gradientClipNorm"],
        device=device,
        outputFormat=outputFormat,
    )
    testMetrics = evaluateModel(
        model,
        testLoader,
        data["priceScaler"],
        "Test",
        device=device,
        outputFormat=outputFormat,
    )
    validationMetrics = evaluateModel(
        model,
        validationLoader,
        data["priceScaler"],
        "Validation",
        device=device,
        outputFormat=outputFormat,
    )
    outputPaths = saveForecastingOutputs(
        config["outputDirectory"],
        model,
        optimizer,
        data["priceScaler"],
        buildHyperparameters(config),
        trainingResults,
        testMetrics,
        validationMetrics,
        config["mode"],
    )
    outputPaths["plot"] = plotForecastingTrainingArtifact(
        trainingResults,
        testMetrics,
        config["outputDirectory"],
        config["mode"],
    )
    outputPaths["manifest"] = writeForecastingTrainingManifest(
        config,
        data,
        trainingResults,
        testMetrics,
        validationMetrics,
        outputPaths,
    )
    return ForecastingTrainingResult(
        model=model,
        optimizer=optimizer,
        data=data,
        trainingResults=trainingResults,
        testMetrics=testMetrics,
        validationMetrics=validationMetrics,
        outputPaths=outputPaths,
    )


def buildModel(config):

    return StackedLSTM(
        inputSize=config["inputSize"],
        hiddenLayerSizes=config["hiddenLayerSizes"],
        numLayersPerBlock=config["numLayersPerBlock"],
        dropoutRate=config["dropoutRate"],
        bidirectional=config["bidirectional"],
    )


def buildOptimizer(
    model,
    config,
):

    if config["optimizerName"] == "AdamW":
        return AdamW(
            model.parameters(),
            lr=config["learningRate"],
            weight_decay=config["weightDecay"],
        )
    if config["optimizerName"] == "SGD":
        return SGD(
            model.parameters(),
            lr=config["learningRate"],
            weight_decay=config["weightDecay"],
            momentum=0.9,
            nesterov=True,
        )
    if config["optimizerName"] == "RMSprop":
        return RMSprop(
            model.parameters(),
            lr=config["learningRate"],
            weight_decay=config["weightDecay"],
        )
    raise ValueError("optimizer must be AdamW, SGD, or RMSprop.")


def buildScheduler(
    optimizer,
    config,
):

    if not config["useScheduler"]:
        return None
    params = config["schedulerParams"] or {}
    if config["schedulerName"] == "ReduceLROnPlateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=str(params.get("mode", "min")),
            factor=float(params.get("factor", 0.5)),
            patience=int(params.get("patience", 3)),
        )
    if config["schedulerName"] == "StepLR":
        return StepLR(
            optimizer,
            step_size=int(params.get("step_size", 5)),
            gamma=float(params.get("gamma", 0.5)),
        )
    if config["schedulerName"] == "CosineAnnealing":
        return CosineAnnealingLR(optimizer, T_max=config["numEpochs"])
    return None


def buildDataLoaders(
    data,
    batchSize,
    device,
):

    pinMemory = device == "cuda"
    trainLoader = DataLoader(
        TensorDataset(data["train"]["inputs"], data["train"]["targets"]),
        batch_size=batchSize,
        shuffle=True,
        num_workers=0,
        pin_memory=pinMemory,
    )
    validationLoader = DataLoader(
        TensorDataset(data["validation"]["inputs"], data["validation"]["targets"]),
        batch_size=batchSize,
        shuffle=False,
        num_workers=0,
        pin_memory=pinMemory,
    )
    testLoader = DataLoader(
        TensorDataset(data["test"]["inputs"], data["test"]["targets"]),
        batch_size=batchSize,
        shuffle=False,
        num_workers=0,
        pin_memory=pinMemory,
    )
    return trainLoader, validationLoader, testLoader


def plotForecastingTrainingArtifact(
    trainingResults,
    testMetrics,
    outputDirectory,
    mode,
):

    from src.visualization.training_plots import plotForecastingTrainingResults

    trainHistory, validationHistory = plotHistories(mode, trainingResults)
    return plotForecastingTrainingResults(
        trainHistory,
        validationHistory,
        testMetrics,
        outputDirectory,
        mode,
        show=False,
    )


def buildForecastingTrainingManifest(
    config,
    data,
    trainingResults,
    testMetrics,
    validationMetrics,
    outputPaths,
):

    return {
        "perfil": config["mode"],
        "seed": config["seed"],
        "device": config["device"],
        "dados": {
            "precos": str(config["priceDataPath"]),
            "dataset": (
                None
                if config["datasetDirectory"] is None
                else str(config["datasetDirectory"])
            ),
            "sentimentos": (
                None
                if config["sentimentDataPath"] is None
                else str(config["sentimentDataPath"])
            ),
        },
        "colunas": {
            "data_preco": config["priceDateColumn"],
            "valor_preco": config["priceValueColumn"],
            "sentimento": config["sentimentColumn"],
        },
        "particoes_linhas": {
            "treino": int(len(data["train"]["frame"])),
            "validacao": int(len(data["validation"]["frame"])),
            "teste": int(len(data["test"]["frame"])),
        },
        "amostras": {
            "treino": int(data["train"]["inputs"].shape[0]),
            "validacao": int(data["validation"]["inputs"].shape[0]),
            "teste": int(data["test"]["inputs"].shape[0]),
        },
        "tensores": {
            "treino": tensorShapes(data["train"]["inputs"], data["train"]["targets"]),
            "validacao": tensorShapes(
                data["validation"]["inputs"],
                data["validation"]["targets"],
            ),
            "teste": tensorShapes(data["test"]["inputs"], data["test"]["targets"]),
        },
        "normalizacao": {
            "media_treino": jsonReady(data["priceScaler"].mean_),
            "escala_treino": jsonReady(data["priceScaler"].scale_),
        },
        "modelo": {
            "input_size": config["inputSize"],
            "hidden_layer_sizes": list(config["hiddenLayerSizes"]),
            "num_layers_per_block": config["numLayersPerBlock"],
            "dropout_rate": config["dropoutRate"],
            "bidirectional": config["bidirectional"],
        },
        "treinamento": {
            "optimizer": config["optimizerName"],
            "learning_rate": config["learningRate"],
            "weight_decay": config["weightDecay"],
            "use_scheduler": config["useScheduler"],
            "scheduler_name": config["schedulerName"],
            "scheduler_params": jsonReady(config["schedulerParams"] or {}),
            "num_warmup_epochs": config["numWarmupEpochs"],
            "batch_size": config["batchSize"],
            "num_epochs": config["numEpochs"],
            "patience": config["patience"],
            "gradient_clip_norm": config["gradientClipNorm"],
            "window_size": config["windowSize"],
            "validation_size": config["validationSize"],
            "test_size": config["testSize"],
        },
        "resultados": {
            "melhor_epoca": jsonReady(
                trainingValue(trainingResults, "melhorEpoca", "bestEpoch")
            ),
            "melhor_perda_validacao": jsonReady(
                trainingValue(
                    trainingResults,
                    "melhorPerdaValidacao",
                    "bestValidationLoss",
                )
            ),
            "melhor_mape_validacao": jsonReady(
                trainingValue(
                    trainingResults,
                    "melhorMapeValidacao",
                    "bestValidationMape",
                )
            ),
            "melhor_perda_treino": jsonReady(
                trainingValue(
                    trainingResults,
                    "melhorPerdaTreino",
                    "bestTrainingLoss",
                )
            ),
            "melhor_mape_treino": jsonReady(
                trainingValue(
                    trainingResults,
                    "melhorMapeTreino",
                    "bestTrainingMape",
                )
            ),
            "melhor_rmse_validacao": jsonReady(
                trainingValue(
                    trainingResults,
                    "melhorRmseValidacao",
                    "bestValidationRmse",
                )
            ),
            "melhor_mae_validacao": jsonReady(
                trainingValue(
                    trainingResults,
                    "melhorMaeValidacao",
                    "bestValidationMae",
                )
            ),
            "melhor_r2_validacao": jsonReady(
                trainingValue(
                    trainingResults,
                    "melhorR2Validacao",
                    "bestValidationR2",
                )
            ),
            "metricas_teste": sorted(testMetrics.keys()),
            "metricas_validacao": sorted(validationMetrics.keys()),
            "historicos": historyKeys(trainingResults),
        },
        "arquivos": {
            key: str(path)
            for key, path in sorted(outputPaths.items())
            if key != "manifest"
        },
    }


def writeForecastingTrainingManifest(
    config,
    data,
    trainingResults,
    testMetrics,
    validationMetrics,
    outputPaths,
):

    names = {
        "price": "manifesto_treinamento_lstm.json",
        "tanh": "manifesto_treinamento_lstm_tanh.json",
        "probability": "manifesto_treinamento_lstm_probabilidade.json",
    }
    path = config["outputDirectory"] / names[config["mode"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            buildForecastingTrainingManifest(
                config,
                data,
                trainingResults,
                testMetrics,
                validationMetrics,
                outputPaths,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def main(argv = None):

    parser = argparse.ArgumentParser(description="Train final LSTM forecasting model.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = runForecastingTraining(loadForecastingTrainingConfig(args.config))
    print(f"best_epoch: {bestEpoch(result['trainingResults'])}")
    print(f"checkpoint: {result['outputPaths']['checkpoint']}")
    return 0


def runtimeDevice(value):
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


def buildHyperparameters(config):
    if config["mode"] == "price":
        return {
            "windowSize": config["windowSize"],
            "hiddenLayerSizes": list(config["hiddenLayerSizes"]),
            "numLayersPerBlock": config["numLayersPerBlock"],
            "dropoutRate": config["dropoutRate"],
            "bidirectional": config["bidirectional"],
            "optimizer": config["optimizerName"],
            "learningRate": config["learningRate"],
            "weightDecay": config["weightDecay"],
            "useScheduler": config["useScheduler"],
            "schedulerName": config["schedulerName"],
            "numWarmupEpochs": config["numWarmupEpochs"],
            "batchSize": config["batchSize"],
            "numEpochs": config["numEpochs"],
            "patience": config["patience"],
        }
    values = {
        "windowSize": config["windowSize"],
        "hiddenSizes": list(config["hiddenLayerSizes"]),
        "numLayersPerBlock": config["numLayersPerBlock"],
        "dropoutRate": config["dropoutRate"],
        "bidirectional": config["bidirectional"],
        "optimizer": config["optimizerName"],
        "learningRate": config["learningRate"],
        "weightDecay": config["weightDecay"],
        "useScheduler": config["useScheduler"],
        "schedulerName": config["schedulerName"],
        "batchSize": config["batchSize"],
        "numEpochs": config["numEpochs"],
        "patience": config["patience"],
    }
    if config["mode"] == "tanh":
        values["numWarmupEpochs"] = config["numWarmupEpochs"]
    return values


def bestEpoch(trainingResults):
    if "melhorEpoca" in trainingResults:
        return int(trainingResults["melhorEpoca"])
    return int(trainingResults["bestEpoch"])


def plotHistories(
    mode,
    trainingResults,
):
    if mode == "price":
        return (
            pricePlotHistory(trainingResults["historicoTreino"]),
            pricePlotHistory(trainingResults["historicoValidacao"]),
        )
    return (
        trainingResults["trainHistory"],
        trainingResults["validationHistory"],
    )


def pricePlotHistory(history):
    if "perda" in history:
        return history
    return {
        "perda": history["loss"],
        "mape": history["mape"],
    }


def tensorShapes(inputs, targets):
    return {
        "entradas": [int(value) for value in inputs.shape],
        "alvos": [int(value) for value in targets.shape],
    }


def historyKeys(trainingResults):
    values = {}
    for key in (
        "historicoTreino",
        "historicoValidacao",
        "trainHistory",
        "validationHistory",
    ):
        history = trainingResults.get(key)
        if isinstance(history, dict):
            values[key] = sorted(str(item) for item in history)
    return values


def trainingValue(values, *names):
    for name in names:
        if name in values:
            return values[name]
    return None


