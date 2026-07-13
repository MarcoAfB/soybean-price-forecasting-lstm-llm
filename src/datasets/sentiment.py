import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src.common.config.files import loadMapping as readMapping, resolvePath


SentimentColumns = dict
SentimentOutputPaths = dict


def SentimentDatasetConfig(**values):
    defaults = {
        "randomSeed": 42,
        "temporaryFraction": 0.3,
        "testFractionOfTemporary": 0.5,
        "encoding": "utf-8",
        "expectedRows": None,
        "allowedLabels": (-1, 0, 1),
    }
    return dict(**{**defaults, **values})


SentimentSplits = dict


class TextSentimentDataset(Dataset):  # type: ignore[type-arg]

    def __init__(
        self,
        texts,
        labels,
        outputType,
    ):
        self.texts = texts
        if outputType == "tanh":
            self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
        elif outputType == "probability":
            labelIndices = np.asarray(labels) + 1
            self.labels = torch.tensor(labelIndices, dtype=torch.long)
        else:
            raise ValueError("output_type must be 'tanh' or 'probability'.")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], self.labels[index]


class TokenizedSentimentDataset(Dataset):  # type: ignore[type-arg]

    def __init__(
        self,
        encodings,
        labels,
        outputType,
    ):
        self.encodings = {
            key: [torch.tensor(value, dtype=torch.long) for value in values]
            for key, values in encodings.items()
        }
        if outputType == "tanh":
            self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
        elif outputType == "probability":
            labelIndices = np.asarray(labels) + 1
            self.labels = torch.tensor(labelIndices, dtype=torch.long)
        else:
            raise ValueError("output_type must be 'tanh' or 'probability'.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            {key: values[index] for key, values in self.encodings.items()},
            self.labels[index],
        )


def collateSentimentBatch(
    batch,
):
    texts = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])
    return texts, labels


def collateTokenizedSentimentBatch(
    batch,
    *,
    pad_token_id = 0,
):

    encodings = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])
    keys = tuple(encodings[0])
    maxLength = max(
        int(values[key].numel())
        for values in encodings
        for key in ("input_ids",)
    )
    padded = {}
    for key in keys:
        padValue = pad_token_id if key == "input_ids" else 0
        padded[key] = torch.stack(
            [
                pad1dTensor(values[key], maxLength, padValue)
                for values in encodings
            ]
        )
    return padded, labels


def pad1dTensor(value, length, padValue):
    if value.numel() >= length:
        return value
    padding = torch.full(
        (length - int(value.numel()),),
        padValue,
        dtype=value.dtype,
    )
    return torch.cat((value, padding), dim=0)


def buildSentimentSplits(
    dataframe,
    columns,
    randomSeed = 42,
    temporaryFraction = 0.3,
    testFractionOfTemporary = 0.5,
):

    frame = dataframe.copy()
    frame["full_text"] = (
        frame[columns["title"]].fillna("")
        + ". "
        + frame[columns["text"]].fillna("")
    )
    frame = frame[frame["full_text"].str.strip() != ""].copy()

    trainTexts, temporaryTexts, trainLabels, temporaryLabels = train_test_split(
        frame["full_text"].values,
        frame[columns["label"]].values,
        test_size=temporaryFraction,
        random_state=randomSeed,
        stratify=frame[columns["label"]].values,
    )
    validationTexts, testTexts, validationLabels, testLabels = train_test_split(
        temporaryTexts,
        temporaryLabels,
        test_size=testFractionOfTemporary,
        random_state=randomSeed,
        stratify=temporaryLabels,
    )

    return SentimentSplits(
        train=toTrainingFrame(trainTexts, trainLabels),
        validation=toTrainingFrame(validationTexts, validationLabels),
        test=toTrainingFrame(testTexts, testLabels),
    )


def processSentimentDataset(config):

    dataframe = pd.read_csv(config["inputPath"], encoding=config["encoding"])
    validateSentimentSource(dataframe, config)
    splits = buildSentimentSplits(
        dataframe,
        columns=config["columns"],
        randomSeed=config["randomSeed"],
        temporaryFraction=config["temporaryFraction"],
        testFractionOfTemporary=config["testFractionOfTemporary"],
    )

    for output in config["outputs"]:
        writeFrame(splits["train"], output["train"], config["encoding"])
        writeFrame(splits["validation"], output["validation"], config["encoding"])
        writeFrame(splits["test"], output["test"], config["encoding"])

    return splits


def validateSentimentSource(dataframe, config):
    expectedRows = config.get("expectedRows")
    if expectedRows is not None and len(dataframe) != expectedRows:
        raise ValueError(
            f"Expected {expectedRows} labeled articles, found {len(dataframe)}. "
            "Provide the canonical author-held fine-tuning dataset."
        )
    labelColumn = config["columns"]["label"]
    labels = set(pd.to_numeric(dataframe[labelColumn], errors="raise").astype(int))
    allowed = set(config.get("allowedLabels", (-1, 0, 1)))
    if not labels.issubset(allowed):
        raise ValueError(f"Unexpected sentiment labels: {sorted(labels - allowed)}")


def loadSentimentDatasetConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Sentiment dataset config must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    inputData = data["input"]
    splitData = data.get("split", {})

    outputs = tuple(
        SentimentOutputPaths(
            name=str(name),
            train=resolvePath(root, paths["train"]),
            validation=resolvePath(root, paths["validation"]),
            test=resolvePath(root, paths["test"]),
        )
        for name, paths in data["outputs"].items()
    )

    return SentimentDatasetConfig(
        inputPath=resolvePath(root, inputData["path"]),
        columns=SentimentColumns(
            title=str(inputData["title_column"]),
            text=str(inputData["text_column"]),
            label=str(inputData["label_column"]),
        ),
        outputs=outputs,
        randomSeed=int(splitData.get("random_seed", 42)),
        temporaryFraction=float(splitData.get("temporary_fraction", 0.3)),
        testFractionOfTemporary=float(
            splitData.get("test_fraction_of_temporary", 0.5)
        ),
        encoding=str(data.get("encoding", "utf-8")),
        expectedRows=(
            None
            if inputData.get("expected_rows") is None
            else int(inputData["expected_rows"])
        ),
        allowedLabels=tuple(
            int(value) for value in inputData.get("allowed_labels", (-1, 0, 1))
        ),
    )


def main(argv = None):

    parser = argparse.ArgumentParser(description="Build labeled sentiment datasets.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)

    config = loadSentimentDatasetConfig(args.config)
    splits = processSentimentDataset(config)
    print(f"train: {len(splits['train'])} samples")
    print(f"validation: {len(splits['validation'])} samples")
    print(f"test: {len(splits['test'])} samples")
    return 0


def toTrainingFrame(texts, labels):
    return pd.DataFrame({"texto": texts, "sentimento": labels})


def writeFrame(dataframe, path, encoding):
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=False, encoding=encoding)
