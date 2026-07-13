import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.common.config.files import jsonReady, loadMapping as readMapping, resolvePath
from src.common.io.experiment_outputs import (
    saveProbabilitySentimentOutputs,
    saveTanhSentimentOutputs,
)
from src.common.seed import setSeed as setGlobalSeed
from src.common.transformers_compat import disableTransformersTorchvision
from src.datasets.sentiment import TextSentimentDataset, collateSentimentBatch
from src.optimization.sentiment import buildOptimizer, buildScheduler
from src.sentiment.training.trainer import (
    evaluateProbabilisticSentimentModel,
    evaluateTanhSentimentModel,
    trainProbabilisticSentimentModel,
    trainTanhSentimentModel,
)
from src.visualization.training_plots import (
    plotProbabilitySentimentTrainingResults,
    plotTanhSentimentTrainingResults,
)


disableTransformersTorchvision()



SentimentTrainingConfig = dict
SentimentTrainingResult = dict


class ScalarSentimentModel(nn.Module):

    def __init__(
        self,
        modelName,
        freezingStrategy,
        dropoutRate,
        hiddenSize,
        activationName,
    ):
        super().__init__()
        self.modelName = modelName
        self.isGpt2 = "gpt2" in modelName.lower()
        self.baseModel = loadBaseModel(modelName, self.isGpt2)
        if hasattr(self.baseModel, "config"):
            self.baseModel.config.use_cache = False
            if self.isGpt2 and not hasattr(self.baseModel.config, "pad_token_id"):
                self.baseModel.config.pad_token_id = self.baseModel.config.eos_token_id

        applyFreezingStrategy(self.baseModel, self.isGpt2, freezingStrategy)
        if hasattr(self.baseModel, "gradient_checkpointing_enable"):
            self.baseModel.gradient_checkpointing_enable()

        config = self.baseModel.config
        self.dropout = nn.Dropout(dropoutRate)
        if not self.isGpt2:
            self.attentionPooling = nn.Linear(config.hidden_size, 1)
        self.classifier = nn.Linear(config.hidden_size, hiddenSize)
        self.activation = buildActivation(activationName)
        self.sentimentHead = nn.Linear(hiddenSize, 1)
        self.tanh = nn.Tanh()

    def forward(
        self,
        inputIds,
        attentionMask,
        **kwargs,
    ):
        del kwargs
        pooled = poolTransformerOutputs(self.baseModel, self.isGpt2, self, inputIds, attentionMask)
        pooled = self.dropout(pooled)
        features = self.classifier(pooled)
        features = self.activation(features)
        features = self.dropout(features)
        return self.tanh(self.sentimentHead(features))

    def predictSentiment(
        self,
        inputIds,
        attentionMask,
        **kwargs,
    ):
        return self.forward(inputIds, attentionMask, **kwargs)


class ClassSentimentModel(nn.Module):

    def __init__(
        self,
        modelName,
        freezingStrategy,
        dropoutRate,
        hiddenSize,
        activationName,
    ):
        super().__init__()
        self.modelName = modelName
        self.isGpt2 = "gpt2" in modelName.lower()
        self.baseModel = loadBaseModel(modelName, self.isGpt2)
        applyFreezingStrategy(self.baseModel, self.isGpt2, freezingStrategy)
        if hasattr(self.baseModel, "config"):
            self.baseModel.config.use_cache = False
            if self.isGpt2 and not hasattr(self.baseModel.config, "pad_token_id"):
                self.baseModel.config.pad_token_id = self.baseModel.config.eos_token_id

        if hasattr(self.baseModel, "gradient_checkpointing_enable"):
            self.baseModel.gradient_checkpointing_enable()

        config = self.baseModel.config
        self.dropout = nn.Dropout(dropoutRate)
        if not self.isGpt2:
            self.attentionPooling = nn.Linear(config.hidden_size, 1)
        self.classifier = nn.Linear(config.hidden_size, hiddenSize)
        self.activation = buildActivation(activationName)
        self.sentimentHead = nn.Linear(hiddenSize, 3)
        nn.init.xavier_uniform_(self.sentimentHead.weight)
        nn.init.zeros_(self.sentimentHead.bias)

    def forward(
        self,
        inputIds,
        attentionMask,
        **kwargs,
    ):
        del kwargs
        pooled = poolTransformerOutputs(self.baseModel, self.isGpt2, self, inputIds, attentionMask)
        pooled = self.dropout(pooled)
        features = self.classifier(pooled)
        features = self.activation(features)
        features = self.dropout(features)
        return self.sentimentHead(features)

    def predictProbabilities(
        self,
        inputIds,
        attentionMask,
        **kwargs,
    ):
        logits = self.forward(inputIds, attentionMask, **kwargs)
        return torch.softmax(logits, dim=-1)


def loadSentimentTrainingConfig(
    configPath,
    profile,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Sentiment training configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    profileData = data["profiles"][profile]
    inputData = profileData["data"]
    training = data.get("training", {})
    runtime = data.get("runtime", {})
    parameterPath = profileData.get("parameter_path")

    return SentimentTrainingConfig(
        profile=profile,
        trainDataPath=resolvePath(root, inputData["train"]),
        validationDataPath=resolvePath(root, inputData["validation"]),
        testDataPath=resolvePath(root, inputData["test"]),
        outputDirectory=resolvePath(root, profileData["output_directory"]),
        parameterValues=profileData.get("parameter_values"),
        parameterPath=(
            None if parameterPath is None else resolvePath(root, parameterPath)
        ),
        parameterKeys=tuple(profileData.get("parameter_keys", ())),
        textColumn=str(inputData.get("text_column", "texto")),
        labelColumn=str(inputData.get("label_column", "sentimento")),
        numEpochs=int(training.get("num_epochs", 100)),
        patience=int(training.get("patience", 10)),
        maxLength=int(training.get("max_length", 512)),
        gradientClipNorm=float(training.get("gradient_clip_norm", 1.0)),
        writePlots=bool(training.get("write_plots", True)),
        verbose=bool(runtime.get("verbose", True)),
        seed=int(data.get("seed", 42)),
        device=runtimeDevice(str(runtime.get("device", "auto"))),
        encoding=str(data.get("encoding", "utf-8")),
    )


def runSentimentTraining(
    config,
):

    setGlobalSeed(config["seed"])
    params = loadParameterValues(config)
    trainFrame = readFrame(config["trainDataPath"], config["encoding"])
    validationFrame = readFrame(config["validationDataPath"], config["encoding"])
    testFrame = readFrame(config["testDataPath"], config["encoding"])
    trainLoader, validationLoader, testLoader = buildDataLoaders(
        config,
        params,
        trainFrame,
        validationFrame,
        testFrame,
    )
    model, tokenizer = buildModelAndTokenizer(config["profile"], params)
    model = model.to(config["device"])
    optimizer = buildOptimizer(model, params)
    scheduler = buildScheduler(config["profile"], optimizer, params, config["numEpochs"])

    if config["profile"] == "tanh":
        trainingResults = trainTanhSentimentModel(
            model,
            tokenizer,
            trainLoader,
            validationLoader,
            optimizer,
            scheduler,
            config["numEpochs"],
            config["patience"],
            useAmp=bool(params["usarEscalonador"]),
            maxLength=config["maxLength"],
            gradientClipNorm=config["gradientClipNorm"],
            device=config["device"],
            verbose=config["verbose"],
        )
        testMetrics = evaluateTanhSentimentModel(
            model,
            tokenizer,
            testLoader,
            useAmp=bool(params["usarEscalonador"]),
            maxLength=config["maxLength"],
            device=config["device"],
            verbose=config["verbose"],
        )
        validationMetrics = evaluateTanhSentimentModel(
            model,
            tokenizer,
            validationLoader,
            useAmp=bool(params["usarEscalonador"]),
            maxLength=config["maxLength"],
            device=config["device"],
            verbose=config["verbose"],
        )
        if config["writePlots"]:
            plotTanhSentimentTrainingResults(
                trainingResults["trainHistory"],
                trainingResults["validationHistory"],
                testMetrics,
                config["outputDirectory"],
                show=False,
            )
        outputPaths = saveTanhSentimentOutputs(
            config["outputDirectory"],
            model,
            optimizer,
            params,
            trainingResults,
            testMetrics,
            validationMetrics,
        )
    else:
        trainingResults = trainProbabilisticSentimentModel(
            model,
            tokenizer,
            trainLoader,
            validationLoader,
            optimizer,
            scheduler,
            config["numEpochs"],
            config["patience"],
            useAmp=bool(params["usarEscalonador"]),
            maxLength=config["maxLength"],
            gradientClipNorm=config["gradientClipNorm"],
            device=config["device"],
            verbose=config["verbose"],
        )
        testMetrics = evaluateProbabilisticSentimentModel(
            model,
            tokenizer,
            testLoader,
            useAmp=bool(params["usarEscalonador"]),
            maxLength=config["maxLength"],
            device=config["device"],
            verbose=config["verbose"],
        )
        validationMetrics = evaluateProbabilisticSentimentModel(
            model,
            tokenizer,
            validationLoader,
            useAmp=bool(params["usarEscalonador"]),
            maxLength=config["maxLength"],
            device=config["device"],
            verbose=config["verbose"],
        )
        if config["writePlots"]:
            plotProbabilitySentimentTrainingResults(
                trainingResults["trainHistory"],
                trainingResults["validationHistory"],
                config["outputDirectory"],
                show=False,
            )
        outputPaths = saveProbabilitySentimentOutputs(
            config["outputDirectory"],
            model,
            optimizer,
            params,
            trainingResults,
            testMetrics,
            validationMetrics,
            {
                "train": labelDistribution(trainFrame[config["labelColumn"]]),
                "validation": labelDistribution(validationFrame[config["labelColumn"]]),
                "test": labelDistribution(testFrame[config["labelColumn"]]),
            },
        )

    outputPaths["manifest"] = writeSentimentTrainingManifest(
        config,
        params,
        trainFrame,
        validationFrame,
        testFrame,
        trainingResults,
        testMetrics,
        validationMetrics,
        outputPaths,
    )
    return SentimentTrainingResult(
        outputPaths=outputPaths,
        trainingResults=trainingResults,
        testMetrics=testMetrics,
        validationMetrics=validationMetrics,
    )


def loadParameterValues(config):

    if config["parameterValues"] is not None:
        return dict(config["parameterValues"])
    if config["parameterPath"] is None:
        raise ValueError("parameter_path or parameter_values is required.")
    data = readMapping(
        config["parameterPath"],
        "Sentiment training configuration must parse to a mapping.",
    )
    for key in config["parameterKeys"]:
        value = data.get(key)
        if isinstance(value, dict):
            return dict(value)
    raise KeyError("Selected parameter block was not found.")


def buildDataLoaders(
    config,
    params,
    trainFrame,
    validationFrame,
    testFrame,
):

    outputType = "tanh" if config["profile"] == "tanh" else "probability"
    batchSize = int(params["tamanhoLote"])
    pinMemory = config["device"] == "cuda"
    trainDataset = TextSentimentDataset(
        trainFrame[config["textColumn"]].tolist(),
        trainFrame[config["labelColumn"]].to_numpy(),
        outputType,
    )
    validationDataset = TextSentimentDataset(
        validationFrame[config["textColumn"]].tolist(),
        validationFrame[config["labelColumn"]].to_numpy(),
        outputType,
    )
    testDataset = TextSentimentDataset(
        testFrame[config["textColumn"]].tolist(),
        testFrame[config["labelColumn"]].to_numpy(),
        outputType,
    )
    return (
        DataLoader(
            trainDataset,
            batch_size=batchSize,
            shuffle=True,
            collate_fn=collateSentimentBatch,
            num_workers=0,
            pin_memory=pinMemory,
            drop_last=True,
        ),
        DataLoader(
            validationDataset,
            batch_size=batchSize,
            shuffle=False,
            collate_fn=collateSentimentBatch,
            num_workers=0,
            pin_memory=pinMemory,
        ),
        DataLoader(
            testDataset,
            batch_size=batchSize,
            shuffle=False,
            collate_fn=collateSentimentBatch,
            num_workers=0,
            pin_memory=pinMemory,
        ),
    )


def buildModelAndTokenizer(
    profile,
    params,
):

    if profile == "tanh":
        model = ScalarSentimentModel(
            modelName=str(params["nomeModelo"]),
            freezingStrategy=str(params["estrategiaCongelamento"]),
            dropoutRate=float(params["taxaDropout"]),
            hiddenSize=int(params["tamanhoOculto"]),
            activationName=str(params["ativacao"]),
        )
    else:
        model = ClassSentimentModel(
            modelName=str(params["nomeModelo"]),
            freezingStrategy=str(params.get("estrategiaCongelamento", "none")),
            dropoutRate=float(params["taxaDropout"]),
            hiddenSize=int(params["tamanhoOculto"]),
            activationName=str(params["ativacao"]),
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(params["nomeModelo"]),
        trust_remote_code=True,
    )
    if "gpt2" in str(params["nomeModelo"]).lower():
        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def labelDistribution(labels):

    values = np.asarray(labels)
    return {
        "total": int(len(values)),
        "negative": int((values == -1).sum()),
        "neutral": int((values == 0).sum()),
        "positive": int((values == 1).sum()),
    }


def buildSentimentTrainingManifest(
    config,
    params,
    trainFrame,
    validationFrame,
    testFrame,
    trainingResults,
    testMetrics,
    validationMetrics,
    outputPaths,
):

    return {
        "perfil": config["profile"],
        "seed": config["seed"],
        "device": config["device"],
        "dados": {
            "treino": str(config["trainDataPath"]),
            "validacao": str(config["validationDataPath"]),
            "teste": str(config["testDataPath"]),
        },
        "linhas_dados": {
            "treino": int(len(trainFrame)),
            "validacao": int(len(validationFrame)),
            "teste": int(len(testFrame)),
        },
        "colunas": {
            "texto": config["textColumn"],
            "rotulo": config["labelColumn"],
        },
        "treinamento": {
            "num_epochs": config["numEpochs"],
            "patience": config["patience"],
            "max_length": config["maxLength"],
            "gradient_clip_norm": config["gradientClipNorm"],
            "write_plots": config["writePlots"],
            "verbose": config["verbose"],
        },
        "parametros": jsonReady(params),
        "resultados": {
            "melhor_epoca": jsonReady(trainingResults.get("bestEpoch")),
            "melhor_perda_validacao": jsonReady(
                trainingResults.get("bestValidationLoss")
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


def writeSentimentTrainingManifest(
    config,
    params,
    trainFrame,
    validationFrame,
    testFrame,
    trainingResults,
    testMetrics,
    validationMetrics,
    outputPaths,
):

    names = {
        "tanh": "manifesto_treinamento_tanh.json",
        "probability": "manifesto_treinamento_probabilidade.json",
    }
    path = config["outputDirectory"] / names[config["profile"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            buildSentimentTrainingManifest(
                config,
                params,
                trainFrame,
                validationFrame,
                testFrame,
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

    parser = argparse.ArgumentParser(description="Run final LLM sentiment training.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=("tanh", "probability"))
    args = parser.parse_args(argv)

    config = loadSentimentTrainingConfig(args.config, args.profile)
    result = runSentimentTraining(config)
    print(f"weights: {result['outputPaths']['weights']}")
    print(f"checkpoint: {result['outputPaths']['checkpoint']}")
    print(f"results: {result['outputPaths']['results']}")
    return 0


def loadBaseModel(modelName, isGpt2):
    try:
        if isGpt2:
            from transformers import GPT2Model

            return GPT2Model.from_pretrained(modelName)
        from transformers import AutoModel

        return AutoModel.from_pretrained(modelName, trust_remote_code=True)
    except Exception:
        from transformers import AutoModel

        return AutoModel.from_pretrained("neuralmind/bert-base-portuguese-cased")


def applyFreezingStrategy(
    baseModel,
    isGpt2,
    strategy,
):
    if strategy == "none":
        return
    if isGpt2:
        if hasattr(baseModel, "wte"):
            if strategy in (
                "embeddings",
                "bottom_4",
                "bottom_8",
                "bottom_10",
                "all_except_last_2",
            ):
                for parameter in baseModel.wte.parameters():
                    parameter.requires_grad = False
                if hasattr(baseModel, "wpe"):
                    for parameter in baseModel.wpe.parameters():
                        parameter.requires_grad = False
        if hasattr(baseModel, "h"):
            count = len(baseModel.h)
            until = {
                "bottom_4": 4,
                "bottom_8": 8,
                "bottom_10": 10,
                "all_except_last_2": max(0, count - 2),
            }.get(strategy, 0)
            for index in range(min(until, count)):
                for parameter in baseModel.h[index].parameters():
                    parameter.requires_grad = False
        return

    if hasattr(baseModel, "embeddings"):
        if strategy in (
            "embeddings",
            "bottom_4",
            "bottom_8",
            "bottom_10",
            "all_except_last_2",
        ):
            for parameter in baseModel.embeddings.parameters():
                parameter.requires_grad = False
    if hasattr(baseModel, "encoder") and hasattr(baseModel.encoder, "layer"):
        count = len(baseModel.encoder.layer)
        until = {
            "bottom_4": 4,
            "bottom_8": 8,
            "bottom_10": 10,
            "all_except_last_2": count - 2,
        }.get(strategy, 0)
        for index in range(min(until, count)):
            for parameter in baseModel.encoder.layer[index].parameters():
                parameter.requires_grad = False


def poolTransformerOutputs(
    baseModel,
    isGpt2,
    owner,
    inputIds,
    attentionMask,
):
    outputs = baseModel(
        input_ids=inputIds,
        attention_mask=attentionMask,
        return_dict=True,
    )
    hiddenStates = outputs.last_hidden_state
    if isGpt2:
        batchSize = hiddenStates.size(0)
        sequenceLengths = attentionMask.sum(dim=1) - 1
        return hiddenStates[
            torch.arange(batchSize, device=hiddenStates.device),
            sequenceLengths,
        ]
    attentionWeights = torch.softmax(owner.attentionPooling(hiddenStates), dim=1)
    return torch.sum(hiddenStates * attentionWeights, dim=1)


def buildActivation(name):
    activations = {
        "ReLU": nn.ReLU(),
        "GELU": nn.GELU(),
        "Tanh": nn.Tanh(),
        "LeakyReLU": nn.LeakyReLU(0.1),
        "ELU": nn.ELU(),
        "SiLU": nn.SiLU(),
    }
    return activations.get(name, nn.ReLU())


def runtimeDevice(value):
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


def readFrame(path, encoding):
    return pd.read_csv(path, encoding=encoding)


def historyKeys(trainingResults):
    values = {}
    for key in ("trainHistory", "validationHistory"):
        history = trainingResults.get(key)
        if isinstance(history, dict):
            values[key] = sorted(str(item) for item in history)
    return values


