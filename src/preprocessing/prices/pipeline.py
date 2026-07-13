import argparse
from pathlib import Path

import pandas as pd

from src.common.config.files import (
    loadMapping as readMapping,
    optionalPath,
    resolvePath,
)
from src.preprocessing.prices.imputation import imputeBrazilPricesFromExternalAndCalendar
from src.preprocessing.prices.parsing import (
    filterDateRange,
    loadPriceCsv,
    toForecastingPriceSchema,
)
from src.datasets.temporal_splits import splitTrainValidationTestTail


def PriceProcessingConfig(**values):
    defaults = {
        "outputPath": None,
        "calendarStartDate": "2012-06-12",
        "calendarEndDate": "2025-07-19",
        "dateColumn": "date",
        "priceColumn": "price",
        "trainingSize": 2281,
        "validationSize": 490,
        "testSize": 490,
        "splitDates": None,
    }
    return dict(**{**defaults, **values})


def processSoybeanPrices(config):

    externalPrices = loadPriceCsv(
        config["externalPricesPath"],
        thousandsSeparator=".",
        decimalSeparator=",",
    )
    brazilPrices = loadPriceCsv(
        config["brazilPricesPath"],
        thousandsSeparator=None,
        decimalSeparator=",",
    )
    calendar = loadPriceCsv(
        config["calendarPath"],
        thousandsSeparator=".",
        decimalSeparator=",",
    )
    calendar = filterDateRange(
        calendar,
        startDate=config["calendarStartDate"],
        endDate=config["calendarEndDate"],
        dateColumn=config["dateColumn"],
    )

    processed = imputeBrazilPricesFromExternalAndCalendar(
        externalPrices=externalPrices,
        brazilPrices=brazilPrices,
        calendar=calendar,
        dateColumn=config["dateColumn"],
        priceColumn=config["priceColumn"],
    )
    forecasting = toForecastingPriceSchema(
        processed,
        dateColumn=config["dateColumn"],
        priceColumn=config["priceColumn"],
    )
    validatePaperPriceContract(forecasting, config)

    if config["outputPath"] is not None:
        config["outputPath"].parent.mkdir(parents=True, exist_ok=True)
        forecasting.to_csv(config["outputPath"], index=False)

    return {
        "processedPrices": processed,
        "forecastingPrices": forecasting,
    }


def validatePaperPriceContract(frame, config):
    expected = config["trainingSize"] + config["validationSize"] + config["testSize"]
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} price records, found {len(frame)}.")
    if frame["data"].duplicated().any() or not frame["data"].is_monotonic_increasing:
        raise ValueError("Price dates must be unique and chronologically increasing.")
    if (pd.to_datetime(frame["data"]).dt.dayofweek >= 5).any():
        raise ValueError("Weekend dates are not trading observations in the paper contract.")
    parts = splitTrainValidationTestTail(
        frame,
        validationSize=config["validationSize"],
        testSize=config["testSize"],
    )
    if len(parts["train"]) != config["trainingSize"]:
        raise ValueError("Training partition size does not match the paper contract.")
    boundaries = config.get("splitDates") or {}
    checks = {
        "training_start": parts["train"]["data"].iloc[0],
        "training_end": parts["train"]["data"].iloc[-1],
        "validation_start": parts["validation"]["data"].iloc[0],
        "validation_end": parts["validation"]["data"].iloc[-1],
        "test_start": parts["test"]["data"].iloc[0],
        "test_end": parts["test"]["data"].iloc[-1],
    }
    for name, actual in checks.items():
        expectedDate = boundaries.get(name)
        if expectedDate is not None and pd.Timestamp(actual) != pd.Timestamp(expectedDate):
            raise ValueError(f"{name} must be {expectedDate}, found {pd.Timestamp(actual).date()}.")


def loadPriceProcessingConfig(
    configPath,
    projectRoot = None,
):

    data = readMapping(
        configPath,
        "Price processing config must parse to a mapping.",
    )
    root = (projectRoot or Path.cwd()).resolve()
    sources = data["raw_sources"]
    dateRange = data.get("calendar_date_range", {})
    output = data.get("output", {})
    splits = data.get("splits", {})

    return PriceProcessingConfig(
        externalPricesPath=resolvePath(root, sources["external_soybean"]["path"]),
        brazilPricesPath=resolvePath(root, sources["brazil_soybean"]["path"]),
        calendarPath=resolvePath(root, sources["market_calendar"]["path"]),
        outputPath=optionalPath(root, output.get("path")),
        calendarStartDate=str(dateRange.get("start", "2012-06-12")),
        calendarEndDate=str(dateRange.get("end", "2025-07-19")),
        trainingSize=int(splits.get("training_size", 2281)),
        validationSize=int(splits.get("validation_size", 490)),
        testSize=int(splits.get("test_size", 490)),
        splitDates={
            key: str(splits[key])
            for key in (
                "training_start", "training_end", "validation_start",
                "validation_end", "test_start", "test_end",
            )
            if key in splits
        },
    )


def main(argv = None):

    parser = argparse.ArgumentParser(description="Process soybean price data.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)

    config = loadPriceProcessingConfig(args.config)
    result = processSoybeanPrices(config)
    print(f"processed: {len(result['processedPrices'])} price observations")
    if config["outputPath"] is not None:
        print(f"output: {config['outputPath']}")
    return 0
