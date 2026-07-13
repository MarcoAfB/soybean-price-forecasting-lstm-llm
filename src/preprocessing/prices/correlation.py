import argparse
from pathlib import Path

import pandas as pd

from src.common.config.files import loadMapping as readMapping, resolvePath, writeJson
from src.preprocessing.prices.parsing import parseLocalizedNumber


def PriceCorrelationConfig(**values):
    defaults = {
        "outputPath": None,
        "dateColumn": "Data",
        "brazilPriceColumn": "Último",
        "externalPriceColumn": "Último",
    }
    return dict(**{**defaults, **values})


PriceCorrelationResult = dict


def calculatePriceCorrelation(
    config,
):
    brazil = pd.read_csv(config["brazilPricesPath"])
    external = pd.read_csv(config["externalPricesPath"])

    brazil = brazil.rename(columns={config["brazilPriceColumn"]: "preco"})
    external = external.rename(columns={config["externalPriceColumn"]: "preco"})
    brazil["preco"] = brazil["preco"].map(
        lambda value: parseLocalizedNumber(value, decimalSeparator=",")
    )
    external["preco"] = external["preco"].map(
        lambda value: parseLocalizedNumber(
            value,
            decimalSeparator=",",
            thousandsSeparator=".",
        )
    )

    overlap = pd.merge(brazil, external, on=config["dateColumn"], how="inner")
    correlation = overlap[["preco_x", "preco_y"]].corr()
    return PriceCorrelationResult(
        overlappingPrices=overlap,
        correlationMatrix=correlation,
    )


def writePriceCorrelationOutput(
    result,
    config,
    path,
):

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "paths": {
            "brazil_prices": str(config["brazilPricesPath"]),
            "external_prices": str(config["externalPricesPath"]),
        },
        "columns": {
            "date": config["dateColumn"],
            "brazil_price": config["brazilPriceColumn"],
            "external_price": config["externalPriceColumn"],
        },
        "overlap_rows": int(len(result["overlappingPrices"])),
        "matrix": floatTable(result["correlationMatrix"]),
    }
    writeJson(path, payload)
    return path


def loadPriceCorrelationConfig(
    configPath,
    projectRoot = None,
):
    data = readMapping(
        configPath,
        "Price configuration must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    sources = data["raw_sources"]
    brazil = sources["brazil_soybean"]
    external = sources["external_soybean"]
    output = data.get("output", {})
    outputPath = output.get("correlation_path")
    return PriceCorrelationConfig(
        brazilPricesPath=resolvePath(root, brazil["path"]),
        externalPricesPath=resolvePath(root, external["path"]),
        outputPath=(
            None if outputPath is None else resolvePath(root, outputPath)
        ),
        dateColumn=str(brazil.get("date_column", "Data")),
        brazilPriceColumn=str(brazil.get("price_column", "Último")),
        externalPriceColumn=str(external.get("price_column", "Último")),
    )


def main(argv = None):
    parser = argparse.ArgumentParser(description="Calculate soybean price correlation.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    config = loadPriceCorrelationConfig(args.config)
    result = calculatePriceCorrelation(config)
    if config["outputPath"] is not None:
        writePriceCorrelationOutput(result, config, config["outputPath"])
    print(result["correlationMatrix"])
    return 0


def floatTable(dataframe):
    return {
        str(column): {
            str(index): float(value)
            for index, value in dataframe[column].items()
        }
        for column in dataframe.columns
    }
