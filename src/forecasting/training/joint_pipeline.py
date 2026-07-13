import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim import SGD, AdamW, RMSprop
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader

from src.common.config.files import jsonReady, loadMapping as readMapping, resolvePath
from src.common.io.experiment_outputs import saveJointForecastingOutputs
from src.common.seed import setSeed
from src.datasets.news_dataset import TemporalNewsDataset, customCollateFn
from src.forecasting.models.end_to_end import (
    EndToEndProbabilisticPredictor,
    EndToEndTanhPredictor,
)
from src.forecasting.models.lstm import StackedLSTM
from src.forecasting.training.evaluator import evaluateEndToEndModel
from src.forecasting.training.schedulers import WarmupScheduler
from src.forecasting.training.trainer import trainEndToEndModel




JointForecastingTrainingConfig = dict
JointForecastingData = dict
JointForecastingTrainingResult = dict


def loadJointForecastingTrainingConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Joint forecasting configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    model = data["model"]
    lstm = model["lstm"]
    llm = model["llm"]
    training = data["training"]
    inputData = data["data"]
    checkpoints = data["checkpoints"]
    output = data["output"]
    sentimentType = str(model["sentiment_type"])
    if sentimentType == "tanh":
        mode = "tanh"
    elif sentimentType == "probabilistic":
        mode = "probability"
    else:
        raise ValueError("model.sentiment_type must be tanh or probabilistic.")

    return JointForecastingTrainingConfig(
        mode=mode,
        priceDataPath=resolvePath(root, inputData["price_data_path"]),
        newsDataPath=resolvePath(root, inputData["news_data_path"]),
        outputDirectory=resolvePath(root, output["directory"]),
        llmCheckpointPath=resolvePath(root, checkpoints["llm_checkpoint_path"]),
        lstmCheckpointPath=resolvePath(root, checkpoints["lstm_checkpoint_path"]),
        inputSize=int(lstm["input_size"]),
        hiddenLayerSizes=tuple(int(value) for value in lstm["hidden_layer_sizes"]),
        numLayersPerBlock=int(lstm["num_layers_per_block"]),
        dropoutRate=float(lstm["dropout_rate"]),
        bidirectional=bool(lstm["bidirectional"]),
        maxTokenLength=int(llm.get("max_token_length", 512)),
        unfreezeLastLayers=int(llm.get("unfreeze_last_layers", 2)),
        optimizerName=str(training["optimizer"]),
        learningRate=float(training["learning_rate"]),
        weightDecay=float(training["weight_decay"]),
        useWarmup=bool(training.get("use_warmup", False)),
        warmupType=str(training.get("warmup_type", "linear")),
        warmupRatio=float(training.get("warmup_ratio", 0.1)),
        useScheduler=bool(training.get("use_scheduler", False)),
        schedulerName=(
            None
            if training.get("scheduler_name") is None
            else str(training["scheduler_name"])
        ),
        schedulerParams=dict(training.get("scheduler_params", {})),
        batchSize=int(training["batch_size"]),
        numEpochs=int(training["num_epochs"]),
        patience=int(training["patience"]),
        gradientClipNorm=float(training.get("gradient_clip_norm", 1.0)),
        newsBatchSize=int(training.get("news_batch_size", 3)),
        maxNewsPerDay=int(training.get("max_news_per_day", 20)),
        windowSize=int(inputData["window_size"]),
        validationSize=int(inputData["validation_size"]),
        testSize=int(inputData["test_size"]),
        priceDateColumn=str(inputData.get("price_date_column", "data")),
        priceValueColumn=str(inputData.get("price_value_column", "preco")),
        priceDateFormat=str(inputData.get("date_format", "%Y-%m-%d")),
        newsDateColumn=str(inputData.get("news_date_column", "Data")),
        titleColumn=str(inputData.get("title_column", "Titulo")),
        contentColumn=str(inputData.get("content_column", "Conteudo")),
        newsDateFormat=str(
            inputData.get(
                "news_date_format",
                inputData.get("date_format", "%Y-%m-%d"),
            )
        ),
        bestValidationCheckpoint=str(
            output.get("best_validation_checkpoint", "checkpoint_melhor_validacao.pth")
        ),
        seed=int(data.get("seed", 42)),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


def runJointForecastingTraining(
    config,
):

    setSeed(config["seed"])
    device = runtimeDevice(config["device"])
    config["outputDirectory"].mkdir(parents=True, exist_ok=True)
    llmCheckpoint = loadCheckpoint(config["llmCheckpointPath"], device)
    lstmCheckpoint = loadCheckpoint(config["lstmCheckpointPath"], device)
    parameters = buildTrainingParameters(config, lstmCheckpoint)
    data = buildJointForecastingData(config, parameters)
    model, parameterCounts = buildJointModel(
        config,
        parameters,
        llmCheckpoint,
        lstmCheckpoint,
        device,
    )
    optimizer = buildJointOptimizer(model, parameters)
    scheduler = buildJointScheduler(
        optimizer,
        parameters,
        trainBatches=len(data["trainLoader"]),
        schedulerParams=config["schedulerParams"],
    )
    trainingResults = trainEndToEndModel(
        model,
        data["trainLoader"],
        data["validationLoader"],
        optimizer,
        scheduler,
        parameters["numeroEpocas"],
        parameters["paciencia"],
        data["priceScaler"],
        useWarmup=bool(parameters["usarWarmup"]),
        gradientClipNorm=config["gradientClipNorm"],
        checkpointPath=str(
            config["outputDirectory"] / config["bestValidationCheckpoint"]
        ),
        device=device,
    )
    testMetrics = evaluateEndToEndModel(
        model,
        data["testLoader"],
        data["priceScaler"],
        device=device,
    )
    validationMetrics = evaluateEndToEndModel(
        model,
        data["validationLoader"],
        data["priceScaler"],
        device=device,
    )
    plotPath = plotJointForecastingResults(
        trainingResults["historicoTreino"],
        trainingResults["historicoValidacao"],
        testMetrics,
        config["outputDirectory"],
        "joint_tanh" if config["mode"] == "tanh" else "joint_probability",
        show=False,
    )
    outputPaths = saveJointForecastingOutputs(
        config["outputDirectory"],
        model,
        optimizer,
        data["priceScaler"],
        parameters,
        trainingResults,
        testMetrics,
        validationMetrics,
        config["mode"],
        parameterCounts,
        componentMetrics(config, llmCheckpoint, lstmCheckpoint),
    )
    outputPaths["plot"] = plotPath
    outputPaths["manifest"] = writeJointForecastingTrainingManifest(
        config,
        data,
        parameters,
        parameterCounts,
        trainingResults,
        testMetrics,
        validationMetrics,
        outputPaths,
    )
    return JointForecastingTrainingResult(
        model=model,
        optimizer=optimizer,
        data=data,
        trainingResults=trainingResults,
        testMetrics=testMetrics,
        validationMetrics=validationMetrics,
        outputPaths=outputPaths,
    )


def buildTrainingParameters(
    config,
    lstmCheckpoint,
):

    saved = checkpointHyperparameters(lstmCheckpoint)
    warmupEpochs = int(pickValue(saved, "numWarmupEpochs", default=0))
    savedWarmup = pickValue(saved, "usarWarmup", default=None)
    useWarmup = bool(savedWarmup) if savedWarmup is not None else warmupEpochs > 0
    ratioDefault = (
        warmupEpochs / max(int(pickValue(saved, "numEpochs", default=config["numEpochs"])), 1)
        if warmupEpochs > 0
        else config["warmupRatio"]
    )
    hiddenSizes = pickValue(
        saved,
        "tamanhosOcultos",
        "hiddenSizes",
        "hiddenLayerSizes",
        default=list(config["hiddenLayerSizes"]),
    )
    return {
        "tamanhoJanela": int(pickValue(saved, "tamanhoJanela", "windowSize", default=config["windowSize"])),
        "tamanhosOcultos": [int(value) for value in hiddenSizes],
        "numCamadasPorBloco": int(
            pickValue(saved, "numCamadasPorBloco", "numLayersPerBlock", default=config["numLayersPerBlock"])
        ),
        "taxaDropout": float(pickValue(saved, "taxaDropout", "dropoutRate", default=config["dropoutRate"])),
        "bidirecional": bool(pickValue(saved, "bidirecional", "bidirectional", default=config["bidirectional"])),
        "otimizador": str(pickValue(saved, "otimizador", "optimizer", default=config["optimizerName"])),
        "taxaAprendizado": float(pickValue(saved, "taxaAprendizado", "learningRate", default=config["learningRate"])),
        "decaimentoPeso": float(pickValue(saved, "decaimentoPeso", "weightDecay", default=config["weightDecay"])),
        "usarWarmup": useWarmup,
        "tipoWarmup": str(pickValue(saved, "tipoWarmup", default=config["warmupType"])),
        "razaoWarmup": float(pickValue(saved, "razaoWarmup", default=ratioDefault)),
        "usarAgendador": bool(pickValue(saved, "usarAgendador", "useScheduler", default=config["useScheduler"])),
        "nomeAgendador": pickValue(saved, "nomeAgendador", "schedulerName", default=config["schedulerName"]),
        "tamanhoLote": int(pickValue(saved, "tamanhoLote", "batchSize", default=config["batchSize"])),
        "numeroEpocas": config["numEpochs"],
        "paciencia": config["patience"],
        "batchSizeNoticias": config["newsBatchSize"],
        "maxNoticias": config["maxNewsPerDay"],
    }


def buildJointForecastingData(
    config,
    parameters,
):

    fullFrame = buildPriceNewsFrame(config)
    trainFrame = fullFrame.iloc[: -config["testSize"] - config["validationSize"]].copy()
    validationFrame = fullFrame.iloc[
        -config["testSize"] - config["validationSize"] : -config["testSize"]
    ].copy()
    testFrame = fullFrame.iloc[-config["testSize"] :].copy()

    scaler = StandardScaler()
    scaler.fit(trainFrame[[config["priceValueColumn"]]].values)
    selectedNewsColumn = newsColumn(config["mode"])
    windowSize = int(parameters["tamanhoJanela"])
    batchSize = int(parameters["tamanhoLote"])
    pinMemory = config["device"] == "cuda"
    trainLoader = DataLoader(
        TemporalNewsDataset(
            trainFrame,
            windowSize,
            scaler,
            priceColumn=config["priceValueColumn"],
            newsColumn=selectedNewsColumn,
        ),
        batch_size=batchSize,
        shuffle=True,
        collate_fn=customCollateFn,
        num_workers=0,
        pin_memory=pinMemory,
    )
    validationLoader = DataLoader(
        TemporalNewsDataset(
            validationFrame,
            windowSize,
            scaler,
            priceColumn=config["priceValueColumn"],
            newsColumn=selectedNewsColumn,
        ),
        batch_size=batchSize,
        shuffle=False,
        collate_fn=customCollateFn,
        num_workers=0,
        pin_memory=pinMemory,
    )
    testLoader = DataLoader(
        TemporalNewsDataset(
            testFrame,
            windowSize,
            scaler,
            priceColumn=config["priceValueColumn"],
            newsColumn=selectedNewsColumn,
        ),
        batch_size=batchSize,
        shuffle=False,
        collate_fn=customCollateFn,
        num_workers=0,
        pin_memory=pinMemory,
    )
    return JointForecastingData(
        fullFrame=fullFrame,
        trainFrame=trainFrame,
        validationFrame=validationFrame,
        testFrame=testFrame,
        priceScaler=scaler,
        trainLoader=trainLoader,
        validationLoader=validationLoader,
        testLoader=testLoader,
    )


def buildPriceNewsFrame(config):

    priceFrame = pd.read_csv(config["priceDataPath"])
    priceFrame["data"] = pd.to_datetime(
        priceFrame[config["priceDateColumn"]],
        format=config["priceDateFormat"],
    )

    newsFrame = pd.read_csv(config["newsDataPath"])
    textColumn = "_texto"
    dateColumn = "_dataNoticia"
    newsFrame[textColumn] = (
        newsFrame[config["titleColumn"]].fillna("")
        + ". "
        + newsFrame[config["contentColumn"]].fillna("")
    )
    newsFrame = newsFrame[newsFrame[textColumn].str.strip() != ""].copy()
    newsFrame[dateColumn] = pd.to_datetime(
        newsFrame[config["newsDateColumn"]],
        format=config["newsDateFormat"],
    )

    newsByDay = newsFrame.groupby(dateColumn)[textColumn].apply(list).reset_index()
    newsByDay.sort_values(dateColumn, inplace=True)
    alignedNews = pd.merge_asof(
        newsByDay,
        priceFrame[["data"]],
        left_on=dateColumn,
        right_on="data",
        direction="backward",
    )
    dailyNews = alignedNews.groupby("data").agg({textColumn: "sum"}).reset_index()
    fullFrame = pd.merge(priceFrame, dailyNews, on="data", how="left")
    selectedNewsColumn = newsColumn(config["mode"])
    fullFrame.rename(columns={textColumn: selectedNewsColumn}, inplace=True)
    fullFrame[selectedNewsColumn] = fullFrame[selectedNewsColumn].apply(
        lambda value: value if isinstance(value, list) else []
    )
    return fullFrame


def buildJointModel(
    config,
    parameters,
    llmCheckpoint,
    lstmCheckpoint,
    device,
):

    llmModel, tokenizer = buildSentimentModelAndTokenizer(
        config["mode"],
        checkpointHyperparameters(llmCheckpoint),
    )
    loadSentimentState(llmModel, checkpointStateDict(llmCheckpoint), config["mode"])
    llmModel = llmModel.to(device)
    lstmModel = StackedLSTM(
        inputSize=config["inputSize"],
        hiddenLayerSizes=tuple(parameters["tamanhosOcultos"]),
        numLayersPerBlock=int(parameters["numCamadasPorBloco"]),
        dropoutRate=float(parameters["taxaDropout"]),
        bidirectional=bool(parameters["bidirecional"]),
    )
    loadLstmState(lstmModel, checkpointStateDict(lstmCheckpoint))
    lstmModel = lstmModel.to(device)

    if config["mode"] == "tanh":
        model = EndToEndTanhPredictor(
            llmModel,
            tokenizer,
            lstmModel,
            newsBatchSize=int(parameters["batchSizeNoticias"]),
            maxNews=int(parameters["maxNoticias"]),
            numUnfreezeLayers=config["unfreezeLastLayers"],
            maxTokenLength=config["maxTokenLength"],
            device=device,
        )
    else:
        model = EndToEndProbabilisticPredictor(
            llmModel,
            tokenizer,
            lstmModel,
            newsBatchSize=int(parameters["batchSizeNoticias"]),
            maxNews=int(parameters["maxNoticias"]),
            numUnfreezeLayers=config["unfreezeLastLayers"],
            maxTokenLength=config["maxTokenLength"],
            device=device,
        )
    model = model.to(device)
    counts = {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "llm": sum(
            parameter.numel()
            for parameter in model.llmModel.parameters()
            if parameter.requires_grad
        ),
        "lstm": sum(parameter.numel() for parameter in model.lstmModel.parameters()),
    }
    return model, counts


def buildJointOptimizer(
    model,
    parameters,
):

    trainable = [
        parameter
        for parameter in model.llmModel.parameters()
        if parameter.requires_grad
    ] + list(model.lstmModel.parameters())
    name = str(parameters["otimizador"])
    learningRate = float(parameters["taxaAprendizado"])
    weightDecay = float(parameters["decaimentoPeso"])
    if name == "AdamW":
        return AdamW(trainable, lr=learningRate, weight_decay=weightDecay)
    if name == "SGD":
        return SGD(
            trainable,
            lr=learningRate,
            weight_decay=weightDecay,
            momentum=0.9,
            nesterov=True,
        )
    if name == "RMSprop":
        return RMSprop(trainable, lr=learningRate, weight_decay=weightDecay)
    return AdamW(trainable, lr=learningRate, weight_decay=weightDecay)


def buildJointScheduler(
    optimizer,
    parameters,
    trainBatches,
    schedulerParams = None,
):

    if parameters["usarWarmup"]:
        totalSteps = int(parameters["numeroEpocas"]) * trainBatches
        warmupSteps = int(totalSteps * float(parameters["razaoWarmup"]))
        return WarmupScheduler(
            optimizer,
            warmupSteps,
            totalSteps,
            str(parameters["tipoWarmup"]),
        )
    if not parameters["usarAgendador"]:
        return None
    values = schedulerParams or {}
    name = parameters["nomeAgendador"]
    if name == "ReduceLROnPlateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=str(values.get("mode", "min")),
            factor=float(values.get("factor", 0.5)),
            patience=int(values.get("patience", 3)),
        )
    if name == "CosineAnnealing":
        return CosineAnnealingLR(optimizer, T_max=int(parameters["numeroEpocas"]))
    if name == "StepLR":
        return StepLR(
            optimizer,
            step_size=int(values.get("step_size", 5)),
            gamma=float(values.get("gamma", 0.5)),
        )
    return None


def buildSentimentModelAndTokenizer(
    mode,
    parameters,
):

    from src.sentiment.training.pipeline import buildModelAndTokenizer

    return buildModelAndTokenizer(mode, parameters)


def componentMetrics(
    config,
    llmCheckpoint,
    lstmCheckpoint,
):

    llmTest = checkpointMetrics(llmCheckpoint)
    lstmTest = checkpointMetrics(lstmCheckpoint)
    if config["mode"] == "tanh":
        return {
            "metricas_llm_original": {
                "acuracia": metricValue(llmTest, "acuracia", "accuracy"),
                "mse": metricValue(llmTest, "mse"),
                "rmse": metricValue(llmTest, "rmse"),
                "mae": metricValue(llmTest, "mae"),
            },
            "metricas_lstm_original": {
                "rmse": metricValue(lstmTest, "rmse"),
                "mape": metricValue(lstmTest, "mape"),
                "r2": metricValue(lstmTest, "r2"),
            },
        }
    return {
        "metricas_llm_original": {
            "acuracia": metricValue(llmTest, "acuracia", "accuracy"),
            "entropia_media": metricValue(llmTest, "entropia_media", "entropy"),
        },
        "metricas_lstm_llm4_original": {
            "rmse": metricValue(lstmTest, "rmse"),
            "mape": metricValue(lstmTest, "mape"),
            "r2": metricValue(lstmTest, "r2"),
        },
    }


def plotJointForecastingResults(
    trainHistory,
    validationHistory,
    testMetrics,
    outputDirectory,
    kind,
    *,
    show = False,
):

    from src.visualization.training_plots import plotForecastingTrainingResults

    return plotForecastingTrainingResults(
        trainHistory,
        validationHistory,
        testMetrics,
        outputDirectory,
        kind,
        show=show,
    )


def buildJointForecastingTrainingManifest(
    config,
    data,
    parameters,
    parameterCounts,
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
            "noticias": str(config["newsDataPath"]),
            "llm_checkpoint": str(config["llmCheckpointPath"]),
            "lstm_checkpoint": str(config["lstmCheckpointPath"]),
        },
        "colunas": {
            "data_preco": config["priceDateColumn"],
            "valor_preco": config["priceValueColumn"],
            "data_noticia": config["newsDateColumn"],
            "titulo": config["titleColumn"],
            "conteudo": config["contentColumn"],
            "noticias_agregadas": newsColumn(config["mode"]),
        },
        "formatos_data": {
            "precos": config["priceDateFormat"],
            "noticias": config["newsDateFormat"],
        },
        "particoes_linhas": {
            "completo": int(len(data["fullFrame"])),
            "treino": int(len(data["trainFrame"])),
            "validacao": int(len(data["validationFrame"])),
            "teste": int(len(data["testFrame"])),
        },
        "lotes": {
            "treino": int(data["trainLoader"].batch_size or 0),
            "validacao": int(data["validationLoader"].batch_size or 0),
            "teste": int(data["testLoader"].batch_size or 0),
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
            "max_token_length": config["maxTokenLength"],
            "unfreeze_last_layers": config["unfreezeLastLayers"],
            "parametros": jsonReady(parameterCounts),
        },
        "treinamento": {
            "optimizer": config["optimizerName"],
            "learning_rate": config["learningRate"],
            "weight_decay": config["weightDecay"],
            "use_warmup": config["useWarmup"],
            "warmup_type": config["warmupType"],
            "warmup_ratio": config["warmupRatio"],
            "use_scheduler": config["useScheduler"],
            "scheduler_name": config["schedulerName"],
            "scheduler_params": jsonReady(config["schedulerParams"]),
            "batch_size": config["batchSize"],
            "num_epochs": config["numEpochs"],
            "patience": config["patience"],
            "gradient_clip_norm": config["gradientClipNorm"],
            "news_batch_size": config["newsBatchSize"],
            "max_news_per_day": config["maxNewsPerDay"],
            "window_size": config["windowSize"],
            "validation_size": config["validationSize"],
            "test_size": config["testSize"],
            "parametros_checkpoint": jsonReady(parameters),
        },
        "resultados": {
            "melhor_epoca": jsonReady(trainingResults.get("melhorEpoca")),
            "melhor_perda_treino": jsonReady(
                trainingResults.get("melhorPerdaTreino")
            ),
            "melhor_mape_treino": jsonReady(
                trainingResults.get("melhorMapeTreino")
            ),
            "melhor_perda_validacao": jsonReady(
                trainingResults.get("melhorPerdaValidacao")
            ),
            "melhor_mape_validacao": jsonReady(
                trainingResults.get("melhorMapeValidacao")
            ),
            "melhor_rmse_validacao": jsonReady(
                trainingResults.get("melhorRmseValidacao")
            ),
            "melhor_mae_validacao": jsonReady(
                trainingResults.get("melhorMaeValidacao")
            ),
            "melhor_r2_validacao": jsonReady(
                trainingResults.get("melhorR2Validacao")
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


def writeJointForecastingTrainingManifest(
    config,
    data,
    parameters,
    parameterCounts,
    trainingResults,
    testMetrics,
    validationMetrics,
    outputPaths,
):

    names = {
        "tanh": "manifesto_treinamento_lstm_llm_tanh.json",
        "probability": "manifesto_treinamento_lstm_llm_probabilidade.json",
    }
    path = config["outputDirectory"] / names[config["mode"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            buildJointForecastingTrainingManifest(
                config,
                data,
                parameters,
                parameterCounts,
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

    parser = argparse.ArgumentParser(description="Train joint LSTM and LLM forecaster.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = runJointForecastingTraining(
        loadJointForecastingTrainingConfig(args.config)
    )
    print(f"best_epoch: {result['trainingResults']['melhorEpoca']}")
    print(f"checkpoint: {result['outputPaths']['checkpoint']}")
    return 0


def newsColumn(mode):
    return "news" if mode == "tanh" else "noticias"


def loadCheckpoint(path, device):
    return torch.load(
        availableCheckpointPath(path),
        map_location=device,
        weights_only=False,
    )


def availableCheckpointPath(path):
    if path.exists():
        return path
    pairs = {
        "checkpoint_completo.pth": "complete_checkpoint.pth",
        "complete_checkpoint.pth": "checkpoint_completo.pth",
    }
    pairedName = pairs.get(path.name)
    if pairedName is None:
        return path
    pairedPath = path.with_name(pairedName)
    return pairedPath if pairedPath.exists() else path


def checkpointHyperparameters(checkpoint):
    values = checkpoint.get("hiperparametros")
    if values is None:
        values = checkpoint.get("hyperparameters", {})
    return dict(values)


def checkpointStateDict(checkpoint):
    values = checkpoint.get("modelo_state_dict")
    if values is None:
        values = checkpoint.get("model_state_dict")
    if values is None:
        return checkpoint
    return dict(values)


def checkpointMetrics(checkpoint):
    values = checkpoint.get("metricas_teste")
    if values is None:
        values = checkpoint.get("test_metrics", {})
    return dict(values)


def loadSentimentState(
    model,
    state,
    mode,
):
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model.load_state_dict(renamedSentimentState(state, mode))


def renamedSentimentState(
    state,
    mode,
):
    hasExplicitSentimentHead = any(
        key.startswith(("sentimentHead.", "sentiment_head."))
        for key in state
    )
    renamed = {}
    for key, value in state.items():
        name = key
        if name.startswith("base_model."):
            name = "baseModel." + name.removeprefix("base_model.")
        if name.startswith("attentionPool."):
            name = "attentionPooling." + name.removeprefix("attentionPool.")
        elif name.startswith("attention_pooling."):
            name = "attentionPooling." + name.removeprefix("attention_pooling.")
        if mode == "tanh" and name.startswith("featureLayer."):
            name = "classifier." + name.removeprefix("featureLayer.")
        elif mode == "probability":
            if name.startswith("featureLayer."):
                name = "classifier." + name.removeprefix("featureLayer.")
            elif name.startswith("classifier.") and not hasExplicitSentimentHead:
                name = "sentimentHead." + name.removeprefix("classifier.")
        if name.startswith("sentiment_head."):
            name = "sentimentHead." + name.removeprefix("sentiment_head.")
        renamed[name] = value
    return renamed


def loadLstmState(model, state):
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model.load_state_dict(renamedLstmState(state))


def renamedLstmState(state):
    replacements = (
        ("lstm_layers.", "lstmLayers."),
        ("lstmBlocks.", "lstmLayers."),
        ("dropout_layers.", "dropoutLayers."),
        ("blockDropouts.", "dropoutLayers."),
        ("final_dropout.", "finalDropout."),
        ("output_layer.", "outputLayer."),
    )
    renamed = {}
    for key, value in state.items():
        name = key
        for start, target in replacements:
            if name.startswith(start):
                name = target + name.removeprefix(start)
                break
        renamed[name] = value
    return renamed


def metricValue(metrics, *names):
    for name in names:
        if name in metrics:
            return float(metrics[name])
    return float("nan")


def pickValue(values, *names, default):
    for name in names:
        if name in values:
            return values[name]
    return default


def runtimeDevice(value):
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


def historyKeys(trainingResults):
    values = {}
    for key in ("historicoTreino", "historicoValidacao"):
        history = trainingResults.get(key)
        if isinstance(history, dict):
            values[key] = sorted(str(item) for item in history)
    return values


