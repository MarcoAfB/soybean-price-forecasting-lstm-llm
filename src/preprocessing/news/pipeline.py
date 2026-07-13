import argparse
from pathlib import Path

import pandas as pd

from src.common.config.files import (
    loadMapping as readMapping,
    optionalPath,
    resolvePath,
)
from src.preprocessing.news.cleaning import (
    newsColumns,
    cleanNewsArticles,
)


dateStringOrder = "date_string"
chronologicalOrder = "chronological"


def NewsSourceConfig(**values):
    defaults = {"cleanedOutputPath": None}
    return dict(**{**defaults, **values})


def NewsProcessingConfig(**values):
    defaults = {
        "combinedOutputPath": None,
        "ordering": dateStringOrder,
        "encoding": "utf-8",
        "writeCombinedIndex": True,
    }
    return dict(**{**defaults, **values})


NewsProcessingResult = dict


def combineNewsCorpora(
    corpora,
    ordering = dateStringOrder,
):

    if not corpora:
        return pd.DataFrame(columns=list(newsColumns))

    combined = pd.concat(corpora, axis=0, ignore_index=False)

    if ordering == dateStringOrder:
        # String ordering keeps article order deterministic within each date.
        return combined.sort_values("Data", kind="quicksort")

    if ordering == chronologicalOrder:
        parsedDates = pd.to_datetime(
            combined["Data"],
            format="%d/%m/%Y",
            errors="raise",
        )
        return (
            combined.assign(publicationDate=parsedDates)
            .sort_values("publicationDate", kind="stable")
            .drop(columns="publicationDate")
        )

    raise ValueError(
        f"Unsupported news ordering '{ordering}'. Expected "
        f"'{dateStringOrder}' or '{chronologicalOrder}'."
    )


def processNewsCorpus(config):

    cleanedSources = {}
    orderedCorpora = []

    for source in config["sources"]:
        rawNews = pd.read_csv(source["inputPath"], encoding=config["encoding"])
        cleaned = cleanNewsArticles(rawNews)
        cleanedSources[source["name"]] = cleaned
        orderedCorpora.append(cleaned)

        if source["cleanedOutputPath"] is not None:
            source["cleanedOutputPath"].parent.mkdir(parents=True, exist_ok=True)
            cleaned.to_csv(
                source["cleanedOutputPath"],
                index=False,
                encoding=config["encoding"],
            )

    combined = combineNewsCorpora(orderedCorpora, ordering=config["ordering"])
    if config["combinedOutputPath"] is not None:
        config["combinedOutputPath"].parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(
            config["combinedOutputPath"],
            index=config["writeCombinedIndex"],
            encoding=config["encoding"],
        )

    return NewsProcessingResult(
        cleanedSources=cleanedSources,
        combinedCorpus=combined,
    )


def loadNewsProcessingConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "News processing config must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()

    sources = tuple(
        NewsSourceConfig(
            name=str(source["name"]),
            inputPath=resolvePath(root, source["input_path"]),
            cleanedOutputPath=optionalPath(
                root,
                source.get("cleaned_output_path"),
            ),
        )
        for source in data["sources"]
    )

    output = data.get("combined_output", {})
    return NewsProcessingConfig(
        sources=sources,
        combinedOutputPath=optionalPath(root, output.get("path")),
        ordering=str(data.get("ordering", dateStringOrder)),
        encoding=str(data.get("encoding", "utf-8")),
        writeCombinedIndex=bool(output.get("write_index", True)),
    )


def main(argv = None):

    parser = argparse.ArgumentParser(description="Process the soybean news corpus.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)

    config = loadNewsProcessingConfig(args.config)
    result = processNewsCorpus(config)
    for sourceName, dataframe in result["cleanedSources"].items():
        print(f"{sourceName}: {len(dataframe)} cleaned articles")
    print(f"combined: {len(result['combinedCorpus'])} articles")
    return 0
