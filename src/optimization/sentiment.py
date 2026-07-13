import argparse
import gc
import json
import logging
from functools import partial
from pathlib import Path

import optuna
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW, RMSprop, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    StepLR,
)
from torch.utils.data import DataLoader

from src.common.config.files import loadMapping as readMapping, resolvePath
from src.common.io.study_outputs import (
    saveProbabilityStudyOutputs,
    saveTanhStudyOutputs,
)
from src.common.seed import setSeed as setGlobalSeed
from src.common.transformers_compat import disableTransformersTorchvision
from src.datasets.sentiment import (
    TextSentimentDataset,
    TokenizedSentimentDataset,
    collateSentimentBatch,
    collateTokenizedSentimentBatch,
)
from src.optimization.optuna.study_factory import (
    createStudy,
    makeProgressCallback,
    runOptimization,
)
from src.optimization.search_spaces.llm_prob_space import ProbabilisticLLMSearchSpace
from src.optimization.search_spaces.llm_tanh_space import TanhLLMSearchSpace
from src.sentiment.models.probabilistic_encoder import ProbabilisticSentimentEncoder
from src.sentiment.models.tanh_encoder import TanhSentimentEncoder
from src.sentiment.training.trainer import (
    trainProbabilisticSentimentModel,
    trainTanhSentimentModel,
)


logger = logging.getLogger(__name__)
disableTransformersTorchvision()



def SentimentOptimizationConfig(**values):
    defaults = {
        "pretokenize": False,
        "clearCudaCache": True,
        "gradientCheckpointing": True,
    }
    return dict(**{**defaults, **values})


SentimentOptimizationResult = dict


def loadSentimentOptimizationConfig(
    configPath,
    profile,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "LLM sentiment optimization configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    profileData = data["profiles"][profile]
    inputData = profileData["data"]
    training = data["training"]
    study = data["study"]
    optimization = data["optimization"]
    pruner = data["pruner"]
    sampler = data["sampler"]
    output = data.get("output", {})

    return SentimentOptimizationConfig(
        profile=profile,
        studyName=str(profileData["study_name"]),
        direction=str(study.get("direction", "minimize")),
        samplerSeed=int(sampler.get("seed", data.get("seed", 42))),
        nStartupTrials=int(pruner.get("n_startup_trials", 5)),
        nWarmupSteps=int(pruner.get("n_warmup_steps", 5)),
        intervalSteps=int(pruner.get("interval_steps", 1)),
        totalTrials=int(optimization.get("total_trials", 300)),
        timeout=(
            None
            if optimization.get("timeout") is None
            else float(optimization["timeout"])
        ),
        gcAfterTrial=bool(optimization.get("gc_after_trial", True)),
        trainDataPath=resolvePath(root, inputData["train"]),
        validationDataPath=resolvePath(root, inputData["validation"]),
        testDataPath=resolvePath(root, inputData["test"]),
        textColumn=str(inputData.get("text_column", "texto")),
        labelColumn=str(inputData.get("label_column", "sentimento")),
        maxLength=int(training.get("max_length", 512)),
        gradientClipNorm=float(training.get("gradient_clip_norm", 1.0)),
        outputDirectory=resolvePath(
            root,
            profileData.get(
                "output_directory",
                output.get("directory", "outputs/optimization/llm"),
            ),
        ),
        includeVisualizations=bool(output.get("include_visualizations", True)),
        seed=int(data.get("seed", 42)),
        device="cuda" if torch.cuda.is_available() else "cpu",
        pretokenize=bool(training.get("pretokenize", True)),
        clearCudaCache=bool(training.get("clear_cuda_cache", True)),
        gradientCheckpointing=bool(training.get("gradient_checkpointing", True)),
    )


def runSentimentOptimization(
    config,
):

    trainFrame = readFrame(config["trainDataPath"])
    validationFrame = readFrame(config["validationDataPath"])
    testFrame = readFrame(config["testDataPath"])
    objective = makeSentimentObjective(config, trainFrame, validationFrame)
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
    outputPaths = saveSentimentStudyOutputs(
        config,
        study,
        trainFrame,
        testFrame,
    )
    outputPaths["manifest"] = writeSentimentStudyManifest(
        config,
        study,
        outputPaths,
    )
    return SentimentOptimizationResult(study=study, outputPaths=outputPaths)


def makeSentimentObjective(
    config,
    trainFrame,
    validationFrame,
):

    searchSpace = buildSearchSpace(config["profile"])
    tokenizedCache = {}
    tokenizerCache = {}

    def objective(trial):
        setGlobalSeed(config["seed"] + trial.number)
        params = None
        phase = "sampling"
        trainLoader = None
        validationLoader = None
        model = None
        tokenizer = None
        optimizer = None
        scheduler = None

        try:
            params = searchSpace.sample(trial)
            phase = "model_and_tokenizer"
            model, tokenizer = buildModelAndTokenizer(
                config["profile"],
                params,
                useGradientCheckpointing=config["gradientCheckpointing"],
                tokenizerCache=tokenizerCache,
            )
            phase = "data_loaders"
            trainLoader, validationLoader = buildDataLoaders(
                config,
                params,
                trainFrame,
                validationFrame,
                tokenizer=tokenizer,
                tokenizedCache=tokenizedCache,
            )
            phase = "move_model_to_device"
            model = model.to(config["device"])
            phase = "optimizer"
            optimizer = buildOptimizer(model, params)
            phase = "scheduler"
            scheduler = buildScheduler(
                config["profile"],
                optimizer,
                params,
                int(params["numeroEpocas"]),
            )
            phase = "training"
            if config["profile"] == "tanh":
                result = trainTanhSentimentModel(
                    model,
                    tokenizer,
                    trainLoader,
                    validationLoader,
                    optimizer,
                    scheduler,
                    int(params["numeroEpocas"]),
                    int(params["paciencia"]),
                    useAmp=bool(params["usarEscalonador"]),
                    maxLength=config["maxLength"],
                    gradientClipNorm=config["gradientClipNorm"],
                    device=config["device"],
                    verbose=False,
                    trial=trial,
                    clearCudaCache=config["clearCudaCache"],
                )
                return float(result["bestValidationLoss"])

            result = trainProbabilisticSentimentModel(
                model,
                tokenizer,
                trainLoader,
                validationLoader,
                optimizer,
                scheduler,
                int(params["numeroEpocas"]),
                int(params["paciencia"]),
                useAmp=bool(params["usarEscalonador"]),
                maxLength=config["maxLength"],
                gradientClipNorm=config["gradientClipNorm"],
                device=config["device"],
                verbose=False,
                trial=trial,
                clearCudaCache=config["clearCudaCache"],
            )
            trial.set_user_attr(
                "melhorAcuraciaValidacao",
                float(result["bestValidationAccuracy"]),
            )
            return float(result["bestValidationLoss"])
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            trial.set_user_attr("failurePhase", phase)
            trial.set_user_attr("failureType", type(exc).__name__)
            trial.set_user_attr("failureMessage", truncateText(exc))
            logger.exception(
                "Trial #%d failed during %s. Parameters: %s",
                trial.number,
                phase,
                params,
            )
            return float("inf")
        finally:
            del model, tokenizer, optimizer, scheduler, trainLoader, validationLoader
            if config["clearCudaCache"]:
                gc.collect()
            if config["clearCudaCache"] and config["device"] == "cuda":
                torch.cuda.empty_cache()

    return objective


def saveSentimentStudyOutputs(
    config,
    study,
    trainFrame,
    testFrame,
):

    if config["profile"] == "tanh":
        return saveTanhStudyOutputs(
            study,
            config["outputDirectory"],
            includeVisualizations=config["includeVisualizations"],
        )
    return saveProbabilityStudyOutputs(
        study,
        config["outputDirectory"],
        trainFrame[config["labelColumn"]].to_numpy(),
        testFrame[config["labelColumn"]].to_numpy(),
        includeVisualizations=config["includeVisualizations"],
    )


def buildSentimentStudyManifest(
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
        "dados": {
            "treino": str(config["trainDataPath"]),
            "validacao": str(config["validationDataPath"]),
            "teste": str(config["testDataPath"]),
        },
        "colunas": {
            "texto": config["textColumn"],
            "rotulo": config["labelColumn"],
        },
        "execucao": {
            "max_length": config["maxLength"],
            "gradient_clip_norm": config["gradientClipNorm"],
            "pretokenize": config["pretokenize"],
            "clear_cuda_cache": config["clearCudaCache"],
            "gradient_checkpointing": config["gradientCheckpointing"],
            "n_startup_trials": config["nStartupTrials"],
            "n_warmup_steps": config["nWarmupSteps"],
            "interval_steps": config["intervalSteps"],
            "gc_after_trial": config["gcAfterTrial"],
            "include_visualizations": config["includeVisualizations"],
            "device": config["device"],
        },
        "arquivos": {
            key: str(path)
            for key, path in sorted(outputPaths.items())
            if key != "manifest"
        },
    }


def writeSentimentStudyManifest(
    config,
    study,
    outputPaths,
):

    names = {
        "tanh": "manifesto_otimizacao_tanh.json",
        "probability": "manifesto_otimizacao_probabilidade.json",
    }
    path = config["outputDirectory"] / names[config["profile"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            buildSentimentStudyManifest(config, study, outputPaths),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def buildSearchSpace(profile):

    if profile == "tanh":
        return TanhLLMSearchSpace()
    if profile == "probability":
        return ProbabilisticLLMSearchSpace()
    raise ValueError("profile must be tanh or probability.")


def buildDataLoaders(
    config,
    params,
    trainFrame,
    validationFrame,
    *,
    tokenizer = None,
    tokenizedCache = None,
):

    outputType = "tanh" if config["profile"] == "tanh" else "probability"
    if config["pretokenize"] and tokenizer is not None:
        modelName = str(params["nomeModelo"])
        trainDataset = cachedTokenizedDataset(
            tokenizedCache,
            modelName,
            "train",
            config,
            trainFrame,
            outputType,
            tokenizer,
        )
        validationDataset = cachedTokenizedDataset(
            tokenizedCache,
            modelName,
            "validation",
            config,
            validationFrame,
            outputType,
            tokenizer,
        )
        collateFn = partial(
            collateTokenizedSentimentBatch,
            pad_token_id=padTokenId(tokenizer),
        )
    else:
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
        collateFn = collateSentimentBatch
    pinMemory = config["device"] == "cuda"
    return (
        DataLoader(
            trainDataset,
            batch_size=int(params["tamanhoLote"]),
            shuffle=True,
            collate_fn=collateFn,
            num_workers=0,
            pin_memory=pinMemory,
            drop_last=True,
        ),
        DataLoader(
            validationDataset,
            batch_size=int(params["tamanhoLote"]),
            shuffle=False,
            collate_fn=collateFn,
            num_workers=0,
            pin_memory=pinMemory,
        ),
    )


def buildModelAndTokenizer(
    profile,
    params,
    *,
    useGradientCheckpointing = True,
    tokenizerCache = None,
):

    if profile == "tanh":
        model = TanhSentimentEncoder(
            modelName=str(params["nomeModelo"]),
            freezingStrategy=str(params["estrategiaCongelamento"]),
            dropoutRate=float(params["taxaDropout"]),
            hiddenSize=int(params["tamanhoOculto"]),
            activationName=str(params["ativacao"]),
            useGradientCheckpointing=useGradientCheckpointing,
        )
    else:
        model = ProbabilisticSentimentEncoder(
            modelName=str(params["nomeModelo"]),
            freezingStrategy=str(params["estrategiaCongelamento"]),
            dropoutRate=float(params["taxaDropout"]),
            hiddenSize=int(params["tamanhoOculto"]),
            activationName=str(params["ativacao"]),
            useGradientCheckpointing=useGradientCheckpointing,
        )

    tokenizer = cachedTokenizer(str(params["nomeModelo"]), tokenizerCache)
    if "gpt2" in str(params["nomeModelo"]).lower():
        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def cachedTokenizedDataset(
    cache,
    modelName,
    splitName,
    config,
    frame,
    outputType,
    tokenizer,
):
    key = (modelName, splitName, config["maxLength"], outputType)
    if cache is not None and key in cache:
        return cache[key]

    encodings = tokenizer(
        frame[config["textColumn"]].tolist(),
        padding=False,
        truncation=True,
        return_attention_mask=True,
        max_length=config["maxLength"],
    )
    dataset = TokenizedSentimentDataset(
        {
            name: values
            for name, values in encodings.items()
            if isinstance(values, list) and len(values) == len(frame)
        },
        frame[config["labelColumn"]].to_numpy(),
        outputType,
    )
    if cache is not None:
        cache[key] = dataset
    return dataset


def cachedTokenizer(modelName, cache):
    if cache is not None and modelName in cache:
        return cache[modelName]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        modelName,
        trust_remote_code=True,
    )
    if cache is not None:
        cache[modelName] = tokenizer
    return tokenizer


def padTokenId(tokenizer):
    value = getattr(tokenizer, "pad_token_id", None)
    return 0 if value is None else int(value)


def buildOptimizer(
    model,
    params,
):

    name = str(params["otimizador"])
    learningRate = float(params["taxaAprendizado"])
    weightDecay = float(params["decaimentoPeso"])
    if name == "AdamW":
        return AdamW(
            model.parameters(),
            lr=learningRate,
            weight_decay=weightDecay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    if name == "SGD":
        return SGD(
            model.parameters(),
            lr=learningRate,
            weight_decay=weightDecay,
            momentum=0.9,
            nesterov=True,
        )
    if name == "RMSprop":
        return RMSprop(
            model.parameters(),
            lr=learningRate,
            weight_decay=weightDecay,
            alpha=0.99,
            eps=1e-8,
        )
    return AdamW(model.parameters(), lr=learningRate, weight_decay=weightDecay)


def buildScheduler(
    profile,
    optimizer,
    params,
    numEpochs,
):

    if not bool(params["usarAgendador"]):
        return None
    name = params.get("agendador")
    if name == "ReduceLROnPlateau":
        if profile == "tanh":
            return ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=3,
                min_lr=1e-7,
            )
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )
    if name == "CosineAnnealing":
        if profile == "tanh":
            return CosineAnnealingLR(
                optimizer,
                T_max=numEpochs,
                eta_min=1e-7,
            )
        return CosineAnnealingLR(optimizer, T_max=numEpochs)
    if name == "StepLR":
        return StepLR(optimizer, step_size=5, gamma=0.5)
    return None


def main(argv = None):

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run LLM sentiment optimization.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=("tanh", "probability"))
    args = parser.parse_args(argv)

    result = runSentimentOptimization(
        loadSentimentOptimizationConfig(args.config, args.profile)
    )
    print(f"best_value: {result['study'].best_value:.12g}")
    print(f"summary: {result['outputPaths']['summary']}")
    return 0


def readFrame(path):
    return pd.read_csv(path)


def truncateText(value, limit = 1000):
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
