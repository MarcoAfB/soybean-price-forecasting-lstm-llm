import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.acquisition.news.canal_rural import CanalRuralScraper
from src.acquisition.news.globo_rural import GloboRuralScraper
from src.acquisition.news.noticias_agricolas import NoticiasAgricolasScraper
from src.acquisition.news.scraper_base import NewsScraper, ScraperConfig
from src.common.config.files import loadMapping as readMapping, resolvePath


def NewsCollectionSource(**values):
    defaults = {
        "delaySeconds": 0.5,
        "retryCount": 3,
        "retryDelaySeconds": 2.0,
    }
    return dict(**{**defaults, **values})


def NewsCollectionConfig(**values):
    defaults = {"headers": None, "summaryPath": None}
    return dict(**{**defaults, **values})


scraperFactories = {
    "noticias_agricolas": NoticiasAgricolasScraper,
    "canal_rural": CanalRuralScraper,
    "globo_rural": GloboRuralScraper,
}


def loadNewsCollectionConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "News collection config must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    sources = tuple(
        NewsCollectionSource(
            name=str(source["name"]),
            startPage=int(source["start_page"]),
            endPage=int(source["end_page"]),
            outputPath=resolvePath(root, source["output_path"]),
            delaySeconds=float(source.get("delay_seconds", data.get("delay_seconds", 0.5))),
            retryCount=int(source.get("retry_count", data.get("retry_count", 3))),
            retryDelaySeconds=float(
                source.get("retry_delay_seconds", data.get("retry_delay_seconds", 2.0))
            ),
        )
        for source in data["sources"]
    )
    headers = data.get("headers")
    return NewsCollectionConfig(
        sources=sources,
        headers=None if headers is None else dict(headers),
        summaryPath=(
            None
            if data.get("summary_path") is None
            else resolvePath(root, data["summary_path"])
        ),
    )


def collectNewsSources(
    config,
    factories = None,
):

    resolvedFactories = factories or scraperFactories
    outputPaths = {}
    sourceSummaries = {}
    for source in config["sources"]:
        scraperConfig = ScraperConfig(
            startPage=source["startPage"],
            endPage=source["endPage"],
            outputPath=source["outputPath"],
            delaySeconds=source["delaySeconds"],
            retryCount=source["retryCount"],
            retryDelaySeconds=source["retryDelaySeconds"],
        )
        if config["headers"] is not None:
            scraperConfig["headers"] = dict(config["headers"])
        scraper = resolvedFactories[source["name"]](scraperConfig)
        outputPaths[source["name"]] = scraper.scrapeAndSave()
        sourceSummaries[source["name"]] = buildCollectionSummary(
            source,
            outputPaths[source["name"]],
        )
    if config["summaryPath"] is not None:
        saveCollectionSummary(config["summaryPath"], sourceSummaries)
    return {
        "outputPaths": outputPaths,
        "sourceSummaries": sourceSummaries,
        "summaryPath": config["summaryPath"],
    }


def buildCollectionSummary(
    source,
    outputPath,
):

    path = Path(outputPath)
    summary = {
        "fonte": source["name"],
        "pagina_inicial": source["startPage"],
        "pagina_final": source["endPage"],
        "arquivo": str(path),
        "existe": path.exists(),
        "linhas": readCsvRowCount(path),
        "atraso_segundos": source["delaySeconds"],
        "tentativas": source["retryCount"],
        "atraso_tentativa_segundos": source["retryDelaySeconds"],
    }
    return summary


def saveCollectionSummary(
    summaryPath,
    sourceSummaries,
):

    path = Path(summaryPath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"fontes": sourceSummaries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def main(argv = None):

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Collect soybean news sources.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = collectNewsSources(loadNewsCollectionConfig(args.config))
    for sourceName, outputPath in result["outputPaths"].items():
        print(f"{sourceName}: {outputPath}")
    if result["summaryPath"] is not None:
        print(f"summary: {result['summaryPath']}")
    return 0


def readCsvRowCount(path):
    if not path.exists():
        return 0
    try:
        return int(pd.read_csv(path).shape[0])
    except pd.errors.EmptyDataError:
        return 0
