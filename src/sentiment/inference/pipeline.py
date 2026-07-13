import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor, nn

from src.common.config.files import loadMapping as readMapping, resolvePath, writeJson
from src.common.transformers_compat import disableTransformersTorchvision
from src.preprocessing.sentiment_alignment import mergeNewsByPeriod
from src.sentiment.inference.extractor import (
    extractProbabilisticSentiments,
    extractTanhSentiments,
)
from src.sentiment.selection import SELECTION_POLICY, selectDailyArticles


disableTransformersTorchvision()


def NewsColumns(date, title, content):

    return dict(date=date, title=title, content=content)


def DailySentimentConfig(**values):
    defaults = {
        "validationSize": 490,
        "testSize": 490,
        "priceDateColumn": "data",
        "priceDateFormat": "%Y-%m-%d",
        "newsDateFormat": "%d/%m/%Y",
        "batchSize": 8,
        "maxItemsPerDay": 20,
        "maxLength": 512,
        "device": "auto",
        "sentimentColumn": "sentimento",
        "probabilityColumns": ("prob_neg", "prob_neu", "prob_pos"),
        "neutralValue": 0.0,
        "neutralProbabilities": (0.33, 0.34, 0.33),
        "alignedNewsPath": None,
        "summaryPath": None,
        "encoding": "utf-8",
    }
    return dict(**{**defaults, **values})


def prepareDailyNewsFrame(
    priceFrame,
    articleFrame,
    config,
):

    prices = priceFrame.copy()
    prices["data"] = pd.to_datetime(
        prices[config["priceDateColumn"]],
        format=config["priceDateFormat"],
    )

    articles = articleFrame.copy()
    articles["texto"] = (
        articles[config["columns"]["title"]].fillna("")
        + ". "
        + articles[config["columns"]["content"]].fillna("")
    )
    articles = articles[articles["texto"].str.strip() != ""].copy()
    articles["dataNoticia"] = pd.to_datetime(
        articles[config["columns"]["date"]],
        format=config["newsDateFormat"],
    )

    byDay = articles.groupby("dataNoticia")["texto"].apply(list).reset_index()
    byDay.sort_values("dataNoticia", inplace=True)

    # Align once over the complete chronology.  This maps non-trading-day news
    # to the preceding trading day without duplicating or leaking articles at
    # train/validation/test boundaries.
    aligned = mergeNewsByPeriod(prices, byDay).reset_index(drop=True)
    aligned["selected_news"] = aligned["news"].apply(
        lambda items: selectDailyArticles(items, config["maxItemsPerDay"])
    )
    return aligned


def buildDailySentimentFrame(
    alignedFrame,
    model,
    tokenizer,
    config,
):

    if config["mode"] == "tanh":
        values = extractTanhSentiments(
            model=model,
            tokenizer=tokenizer,
            newsTextsPerDay=alignedFrame["selected_news"].tolist(),
            batchSize=config["batchSize"],
            maxNews=config["maxItemsPerDay"],
            maxLength=config["maxLength"],
            device=runtimeDevice(config["device"]),
            neutralValue=config["neutralValue"],
        )
        return pd.DataFrame(
            {
                "data": alignedFrame["data"].dt.strftime("%Y-%m-%d").values,
                config["sentimentColumn"]: values,
            }
        )

    values = extractProbabilisticSentiments(
        model=model,
        tokenizer=tokenizer,
        newsTextsPerDay=alignedFrame["selected_news"].tolist(),
        batchSize=config["batchSize"],
        maxNews=config["maxItemsPerDay"],
        maxLength=config["maxLength"],
        device=runtimeDevice(config["device"]),
        neutralProbabilities=config["neutralProbabilities"],
    )
    return pd.DataFrame(
        {
            "data": alignedFrame["data"].dt.strftime("%Y-%m-%d").values,
            config["probabilityColumns"][0]: values[:, 0],
            config["probabilityColumns"][1]: values[:, 1],
            config["probabilityColumns"][2]: values[:, 2],
        }
    )


def generateDailySentimentCsv(
    config,
    model,
    tokenizer,
):

    priceFrame = pd.read_csv(config["priceDataPath"], encoding=config["encoding"])
    articleFrame = pd.read_csv(config["newsDataPath"], encoding=config["encoding"])
    aligned = prepareDailyNewsFrame(priceFrame, articleFrame, config)
    output = buildDailySentimentFrame(aligned, model, tokenizer, config)
    config["outputPath"].parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(config["outputPath"], index=False, encoding=config["encoding"])
    alignment = buildDailyAlignmentFrame(aligned, config)
    if config["alignedNewsPath"] is not None:
        config["alignedNewsPath"].parent.mkdir(parents=True, exist_ok=True)
        alignment.to_csv(
            config["alignedNewsPath"],
            index=False,
            encoding=config["encoding"],
        )
    if config["summaryPath"] is not None:
        config["summaryPath"].parent.mkdir(parents=True, exist_ok=True)
        writeJson(
            config["summaryPath"],
            buildDailySentimentSummary(output, alignment, config),
        )
    return output


def buildDailyAlignmentFrame(
    alignedFrame,
    config,
):

    totalRows = len(alignedFrame)
    trainEnd = totalRows - config["validationSize"] - config["testSize"]
    validationEnd = totalRows - config["testSize"]
    partitions = (
        ["train"] * trainEnd
        + ["validation"] * config["validationSize"]
        + ["test"] * config["testSize"]
    )
    newsCounts = alignedFrame["news"].apply(len).astype(int)
    selectedCounts = alignedFrame["selected_news"].apply(len).astype(int)
    return pd.DataFrame(
        {
            "data": alignedFrame["data"].dt.strftime("%Y-%m-%d").values,
            "particao": partitions,
            "total_noticias": newsCounts.values,
            "noticias_usadas": selectedCounts.values,
        }
    )


def buildDailySentimentSummary(
    outputFrame,
    alignmentFrame,
    config,
):

    partitionCounts = alignmentFrame["particao"].value_counts(sort=False)
    return {
        "modo": config["mode"],
        "linhas": int(len(outputFrame)),
        "colunas": list(outputFrame.columns),
        "politica_selecao": SELECTION_POLICY,
        "maximo_noticias_por_dia": int(config["maxItemsPerDay"]),
        "dias_sem_noticias": int((alignmentFrame["total_noticias"] == 0).sum()),
        "particoes": {
            str(partition): int(count)
            for partition, count in partitionCounts.items()
        },
    }


class TanhSentimentModel(nn.Module):

    def __init__(
        self,
        modelName,
        dropoutRate,
        hiddenSize,
        activation,
    ):
        super().__init__()
        from transformers import AutoModel

        self.baseModel = AutoModel.from_pretrained(modelName, trust_remote_code=True)
        if hasattr(self.baseModel, "config"):
            for parameter in self.baseModel.parameters():
                parameter.requires_grad = False

        config = self.baseModel.config
        self.dropout = nn.Dropout(dropoutRate)
        self.attentionPooling = nn.Linear(config.hidden_size, 1)
        self.classifier = nn.Linear(config.hidden_size, hiddenSize)
        self.activation = buildActivation(activation)
        self.sentimentHead = nn.Linear(hiddenSize, 1)

        nn.init.xavier_uniform_(self.sentimentHead.weight)
        nn.init.zeros_(self.sentimentHead.bias)

    def forward(self, inputIds, attentionMask, **kwargs):
        del kwargs
        outputs = self.baseModel(
            input_ids=inputIds,
            attention_mask=attentionMask,
            return_dict=True,
        )
        hiddenStates = outputs.last_hidden_state
        attentionWeights = torch.softmax(self.attentionPooling(hiddenStates), dim=1)
        pooled = torch.sum(hiddenStates * attentionWeights, dim=1)

        pooled = self.dropout(pooled)
        features = self.classifier(pooled)
        features = self.activation(features)
        features = self.dropout(features)
        return self.sentimentHead(features)

    def predictSentiment(
        self,
        inputIds,
        attentionMask,
        **kwargs,
    ):
        logits = self.forward(inputIds, attentionMask, **kwargs)
        return torch.tanh(logits)


class ProbabilisticSentimentModel(nn.Module):

    def __init__(
        self,
        modelName,
        dropoutRate,
        hiddenSize,
        activation,
    ):
        super().__init__()
        from transformers import AutoModel

        self.baseModel = AutoModel.from_pretrained(modelName, trust_remote_code=True)
        if hasattr(self.baseModel, "config"):
            for parameter in self.baseModel.parameters():
                parameter.requires_grad = False

        config = self.baseModel.config
        self.dropout = nn.Dropout(dropoutRate)
        self.attentionPooling = nn.Linear(config.hidden_size, 1)
        self.classifier = nn.Linear(config.hidden_size, hiddenSize)
        self.activation = buildActivation(activation)
        self.sentimentHead = nn.Linear(hiddenSize, 3)

        nn.init.xavier_uniform_(self.sentimentHead.weight)
        nn.init.zeros_(self.sentimentHead.bias)

    def forward(self, inputIds, attentionMask, **kwargs):
        del kwargs
        outputs = self.baseModel(
            input_ids=inputIds,
            attention_mask=attentionMask,
            return_dict=True,
        )
        hiddenStates = outputs.last_hidden_state
        attentionWeights = torch.softmax(self.attentionPooling(hiddenStates), dim=1)
        pooled = torch.sum(hiddenStates * attentionWeights, dim=1)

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


def loadSentimentRuntime(
    config,
):

    from transformers import AutoTokenizer

    device = runtimeDevice(config["device"])
    checkpoint = torch.load(
        config["checkpointPath"],
        map_location=device,
        weights_only=False,
    )
    params = checkpointParameters(checkpoint)
    modelArgs = {
        "modelName": params["nomeModelo"],
        "dropoutRate": params["taxaDropout"],
        "hiddenSize": params["tamanhoOculto"],
        "activation": params["ativacao"],
    }
    if config["mode"] == "tanh":
        model = TanhSentimentModel(**modelArgs).to(device)
    else:
        model = ProbabilisticSentimentModel(**modelArgs).to(device)

    model.load_state_dict(checkpointStateDict(checkpoint))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    tokenizer = AutoTokenizer.from_pretrained(
        params["nomeModelo"],
        trust_remote_code=True,
    )
    return model, tokenizer


def checkpointParameters(checkpoint):
    if "hiperparametros" in checkpoint:
        return checkpoint["hiperparametros"]
    return checkpoint["hyperparameters"]


def checkpointStateDict(checkpoint):
    if "modelo_state_dict" in checkpoint:
        return checkpoint["modelo_state_dict"]
    return checkpoint["model_state_dict"]


def loadDailySentimentConfig(
    configPath,
    mode,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Daily sentiment config must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    inputData = data["input"]
    runtime = data.get("runtime", {})
    splitData = data.get("split", {})
    outputData = data["outputs"][mode]

    return DailySentimentConfig(
        priceDataPath=resolvePath(root, inputData["price_data_path"]),
        newsDataPath=resolvePath(root, inputData["news_data_path"]),
        outputPath=resolvePath(root, outputData["output_path"]),
        checkpointPath=resolvePath(root, outputData["checkpoint_path"]),
        mode=mode,
        columns=NewsColumns(
            date=str(inputData["news_date_column"]),
            title=str(inputData["title_column"]),
            content=str(inputData["content_column"]),
        ),
        validationSize=int(splitData.get("validation_size", 490)),
        testSize=int(splitData.get("test_size", 490)),
        priceDateColumn=str(inputData.get("price_date_column", "data")),
        priceDateFormat=str(inputData.get("price_date_format", "%Y-%m-%d")),
        newsDateFormat=str(inputData.get("news_date_format", "%d/%m/%Y")),
        batchSize=int(runtime.get("batch_size", 8)),
        maxItemsPerDay=int(runtime.get("max_items_per_day", 20)),
        maxLength=int(runtime.get("max_length", 512)),
        device=str(runtime.get("device", "auto")),
        sentimentColumn=str(outputData.get("sentiment_column", "sentimento")),
        probabilityColumns=tuple(outputData.get("probability_columns", ("prob_neg", "prob_neu", "prob_pos"))),  # type: ignore[arg-type]
        neutralValue=float(outputData.get("neutral_value", 0.0)),
        neutralProbabilities=tuple(outputData.get("neutral_probabilities", (0.33, 0.34, 0.33))),  # type: ignore[arg-type]
        alignedNewsPath=(
            None
            if outputData.get("aligned_news_path") is None
            else resolvePath(root, outputData["aligned_news_path"])
        ),
        summaryPath=(
            None
            if outputData.get("summary_path") is None
            else resolvePath(root, outputData["summary_path"])
        ),
        encoding=str(data.get("encoding", "utf-8")),
    )


def main(argv = None):

    parser = argparse.ArgumentParser(description="Generate daily sentiment CSVs.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("tanh", "probability"))
    args = parser.parse_args(argv)

    config = loadDailySentimentConfig(args.config, args.mode)
    model, tokenizer = loadSentimentRuntime(config)
    output = generateDailySentimentCsv(config, model, tokenizer)
    print(f"rows: {len(output)}")
    print(f"output: {config['outputPath']}")
    return 0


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


