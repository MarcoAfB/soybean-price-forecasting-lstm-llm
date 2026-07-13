import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common.config.files import loadMapping as readMapping, resolvePath
from src.common.io.runtime import trialAttr
from src.common.io.study_outputs import saveForecastingStudyOutputs
from src.datasets.forecasting import (
    ForecastingData,
    buildPriceForecastingData,
    buildProbabilityForecastingData,
    buildScalarForecastingData,
)
from src.forecasting.models.lstm import StackedLSTM
from src.forecasting.training.trainer import trainForecastingModelAmp
from src.optimization.optuna.objective import makeObjective
from src.optimization.optuna.study_factory import (
    createStudy,
    makeProgressCallback,
    runOptimization,
)
from src.optimization.search_spaces.lstm_llm_prob_space import LSTMLLMProbSearchSpace
from src.optimization.search_spaces.lstm_llm_tanh_space import LSTMLLMTanhSearchSpace
from src.optimization.search_spaces.lstm_space import LSTMSearchSpace




LSTMOptimizationConfig = dict
LSTMOptimizationResult = dict


def loadLstmOptimizationConfig(
    configPath,
    profile,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "LSTM optimization configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    profileData = data["profiles"][profile]
    inputData = data["data"]
    training = data["training"]
    optimization = data["optimization"]
    pruner = data["pruner"]
    sampler = data["sampler"]
    sentiment = profileData.get("sentiment", {})
    outputDirectory = resolvePath(
        root,
        profileData.get(
            "output_directory",
            data.get("output", {}).get("directory", "outputs/optimization/lstm"),
        ),
    )
    return LSTMOptimizationConfig(
        profile=profile,
        studyName=str(profileData.get("study_name", data["study"]["name"])),
        direction=str(data["study"].get("direction", "minimize")),
        samplerSeed=int(sampler.get("seed", data.get("seed", 42))),
        nStartupTrials=int(pruner.get("n_startup_trials", 5)),
        nWarmupSteps=int(pruner.get("n_warmup_steps", 5)),
        intervalSteps=int(pruner.get("interval_steps", 1)),
        totalTrials=int(optimization.get("total_trials", 500)),
        timeout=(
            None
            if optimization.get("timeout") is None
            else float(optimization["timeout"])
        ),
        gcAfterTrial=bool(optimization.get("gc_after_trial", True)),
        numEpochs=int(training.get("num_epochs", 20)),
        patience=int(training.get("patience", 3)),
        gradientClipNorm=float(training.get("gradient_clip_norm", 1.0)),
        priceDataPath=resolvePath(root, inputData["price_data_path"]),
        priceDateColumn=str(inputData.get("price_date_column", "data")),
        priceValueColumn=str(inputData.get("price_value_column", "preco")),
        dateFormat=str(inputData.get("date_format", "%Y-%m-%d")),
        validationSize=int(inputData.get("validation_size", 490)),
        testSize=int(inputData.get("test_size", 490)),
        sentimentDataPath=(
            None
            if "sentiments_csv_path" not in sentiment
            else resolvePath(root, sentiment["sentiments_csv_path"])
        ),
        sentimentColumn=str(sentiment.get("sentiment_column", "sentimento")),
        neutralValue=float(sentiment.get("neutral_value", 0.0)),
        outputDirectory=outputDirectory,
        seed=int(data.get("seed", 42)),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


def runLstmOptimization(config):

    dataFactory, scaler = buildDataLoaderFactory(config)
    objective = makeObjective(
        buildSearchSpace(config["profile"]),
        buildModelFromParams,
        buildTrainer(config),
        dataFactory,
        scaler,
        {
            "numEpochs": config["numEpochs"],
            "patience": config["patience"],
            "baseSeed": config["seed"],
            "device": config["device"],
        },
    )
    study = createStudy(
        config["studyName"],
        seed=config["samplerSeed"],
        direction=config["direction"],
        nStartupTrials=config["nStartupTrials"],
        nWarmupSteps=config["nWarmupSteps"],
        intervalSteps=config["intervalSteps"],
    )
    runOptimization(
        study,
        objective,
        nTrials=config["totalTrials"],
        timeout=config["timeout"],
        gcAfterTrial=config["gcAfterTrial"],
        callbacks=[makeProgressCallback(config["totalTrials"])],
    )
    outputPaths = saveForecastingStudyOutputs(
        study,
        config["outputDirectory"],
        config["profile"],
    )
    outputPaths["manifest"] = writeLstmStudyManifest(config, study, outputPaths)
    return LSTMOptimizationResult(study=study, outputPaths=outputPaths)


def buildSearchSpace(profile):

    if profile == "price":
        return LSTMSearchSpace()
    if profile == "tanh":
        return LSTMLLMTanhSearchSpace()
    if profile == "probability":
        return LSTMLLMProbSearchSpace()
    raise ValueError("profile must be price, tanh, or probability.")


def buildModelFromParams(params):

    return StackedLSTM(
        inputSize=int(params["input_size"]),
        hiddenLayerSizes=tuple(int(value) for value in params["hidden_sizes"]),
        numLayersPerBlock=int(params["num_layers_per_block"]),
        dropoutRate=float(params["dropout"]),
        bidirectional=bool(params["bidirectional"]),
    )


def buildDataLoaderFactory(
    config,
):

    priceFrame = readPriceFrame(config)
    sentimentFrame = readSentimentFrame(config)
    baseData = buildData(config, priceFrame, sentimentFrame, windowSize=5)

    def dataLoaderFactory(params, device):
        data = buildData(
            config,
            priceFrame,
            sentimentFrame,
            windowSize=int(params["window_size"]),
        )
        pinMemory = device == "cuda"
        trainLoader = DataLoader(
            TensorDataset(data["train"]["inputs"], data["train"]["targets"]),
            batch_size=int(params["batch_size"]),
            shuffle=True,
            pin_memory=pinMemory,
        )
        validationLoader = DataLoader(
            TensorDataset(data["validation"]["inputs"], data["validation"]["targets"]),
            batch_size=int(params["batch_size"]),
            shuffle=False,
            pin_memory=pinMemory,
        )
        return trainLoader, validationLoader

    return dataLoaderFactory, baseData["priceScaler"]


def buildLstmStudyManifest(
    config,
    study,
    outputPaths,
):

    bestTrial = study.best_trial
    return {
        "perfil": config["profile"],
        "estudo": config["studyName"],
        "direcao": config["direction"],
        "seed_amostrador": config["samplerSeed"],
        "seed_base": config["seed"],
        "tentativas_planejadas": config["totalTrials"],
        "tentativas_executadas": len(study.trials),
        "melhor_tentativa": int(bestTrial.number),
        "melhor_valor": float(study.best_value),
        "melhor_perda_treino": trialAttr(bestTrial, "bestTrainingLoss"),
        "melhor_mape_treino": trialAttr(bestTrial, "bestTrainingMape"),
        "melhor_rmse_treino": trialAttr(bestTrial, "bestTrainingRmse"),
        "melhor_mae_treino": trialAttr(bestTrial, "bestTrainingMae"),
        "melhor_r2_treino": trialAttr(bestTrial, "bestTrainingR2"),
        "melhor_perda_validacao": trialAttr(
            bestTrial,
            "bestValidationLoss",
            default=study.best_value,
        ),
        "melhor_mape_validacao": float(
            bestTrial.user_attrs.get("bestValidationMape", 0)
        ),
        "melhor_rmse_validacao": trialAttr(bestTrial, "bestValidationRmse"),
        "melhor_mae_validacao": trialAttr(bestTrial, "bestValidationMae"),
        "melhor_r2_validacao": trialAttr(bestTrial, "bestValidationR2"),
        "dados": {
            "precos": str(config["priceDataPath"]),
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
        "particoes": {
            "validacao": config["validationSize"],
            "teste": config["testSize"],
        },
        "treinamento": {
            "num_epochs": config["numEpochs"],
            "patience": config["patience"],
            "gradient_clip_norm": config["gradientClipNorm"],
        },
        "execucao": {
            "date_format": config["dateFormat"],
            "n_startup_trials": config["nStartupTrials"],
            "n_warmup_steps": config["nWarmupSteps"],
            "interval_steps": config["intervalSteps"],
            "gc_after_trial": config["gcAfterTrial"],
            "device": config["device"],
        },
        "arquivos": {
            key: str(path)
            for key, path in sorted(outputPaths.items())
            if key != "manifest"
        },
    }


def writeLstmStudyManifest(
    config,
    study,
    outputPaths,
):

    names = {
        "price": "manifesto_otimizacao_lstm.json",
        "tanh": "manifesto_otimizacao_lstm_tanh.json",
        "probability": "manifesto_otimizacao_lstm_probabilidade.json",
    }
    path = config["outputDirectory"] / names[config["profile"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            buildLstmStudyManifest(config, study, outputPaths),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def main(argv = None):

    parser = argparse.ArgumentParser(description="Run LSTM forecasting optimization.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=("price", "tanh", "probability"))
    args = parser.parse_args(argv)

    result = runLstmOptimization(
        loadLstmOptimizationConfig(args.config, args.profile)
    )
    print(f"best_value: {result['study'].best_value:.12g}")
    print(f"summary: {result['outputPaths']['summary']}")
    return 0


def buildTrainer(config):
    def trainer(
        model,
        trainLoader,
        validationLoader,
        optimizer,
        scheduler,
        numEpochs,
        patience,
        scaler,
        *,
        trialNumber = 0,
        numWarmupEpochs = 0,
        trial = None,
    ):
        return trainForecastingModelAmp(
            model,
            trainLoader,
            validationLoader,
            optimizer,
            scheduler,
            numEpochs,
            patience,
            scaler,
            trialNumber=trialNumber,
            numWarmupEpochs=numWarmupEpochs,
            gradientClipNorm=config["gradientClipNorm"],
            trial=trial,
            device=config["device"],
            verbose=False,
        )

    return trainer


def buildData(
    config,
    priceFrame,
    sentimentFrame,
    windowSize,
):
    if config["profile"] == "price":
        return buildPriceForecastingData(
            priceFrame,
            validationSize=config["validationSize"],
            testSize=config["testSize"],
            windowSize=windowSize,
            priceColumn=config["priceValueColumn"],
        )
    if sentimentFrame is None:
        raise ValueError("sentiment data is required for this profile.")
    if config["profile"] == "tanh":
        return buildScalarForecastingData(
            priceFrame,
            sentimentFrame,
            validationSize=config["validationSize"],
            testSize=config["testSize"],
            windowSize=windowSize,
            priceColumn=config["priceValueColumn"],
            sentimentColumn=config["sentimentColumn"],
            neutralValue=config["neutralValue"],
        )
    return buildProbabilityForecastingData(
        priceFrame,
        sentimentFrame,
        validationSize=config["validationSize"],
        testSize=config["testSize"],
        windowSize=windowSize,
        priceColumn=config["priceValueColumn"],
    )


def readPriceFrame(config):
    frame = pd.read_csv(config["priceDataPath"])
    frame["data"] = pd.to_datetime(
        frame[config["priceDateColumn"]],
        format=config["dateFormat"],
    )
    return frame


def readSentimentFrame(config):
    if config["sentimentDataPath"] is None:
        return None
    frame = pd.read_csv(config["sentimentDataPath"])
    frame["data"] = pd.to_datetime(frame["data"])
    return frame


