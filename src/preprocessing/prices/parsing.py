from pathlib import Path

import numpy as np
import pandas as pd


def parseLocalizedNumber(
    value,
    decimalSeparator = ",",
    thousandsSeparator = None,
):

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if isinstance(value, (int, float, np.number)):
        return float(value)

    normalized = str(value).strip()
    if not normalized:
        return float("nan")
    if thousandsSeparator:
        normalized = normalized.replace(thousandsSeparator, "")
    if decimalSeparator != ".":
        normalized = normalized.replace(decimalSeparator, ".")
    return float(normalized)


def loadPriceCsv(
    path,
    *,
    rawDateColumn = "Data",
    rawPriceColumn = "Último",
    dateFormat = "%d.%m.%Y",
    decimalSeparator = ",",
    thousandsSeparator = None,
    outputDateColumn = "date",
    outputPriceColumn = "price",
):

    dataframe = pd.read_csv(path, usecols=[rawDateColumn, rawPriceColumn])
    dataframe = dataframe.rename(
        columns={
            rawDateColumn: outputDateColumn,
            rawPriceColumn: outputPriceColumn,
        }
    )
    dataframe[outputDateColumn] = pd.to_datetime(
        dataframe[outputDateColumn],
        format=dateFormat,
    )
    dataframe[outputPriceColumn] = dataframe[outputPriceColumn].map(
        lambda value: parseLocalizedNumber(
            value,
            decimalSeparator=decimalSeparator,
            thousandsSeparator=thousandsSeparator,
        )
    )
    return sortPriceSeries(
        dataframe,
        dateColumn=outputDateColumn,
    )


def sortPriceSeries(dataframe, dateColumn = "date"):

    return dataframe.sort_values(dateColumn).copy()


def filterDateRange(
    dataframe,
    startDate,
    endDate,
    dateColumn = "date",
):

    start = pd.to_datetime(startDate)
    end = pd.to_datetime(endDate)
    filtered = dataframe[
        (pd.to_datetime(dataframe[dateColumn]) >= start)
        & (pd.to_datetime(dataframe[dateColumn]) <= end)
    ].copy()
    return filtered.reset_index(drop=True)


def toForecastingPriceSchema(
    dataframe,
    dateColumn = "date",
    priceColumn = "price",
    outputDateColumn = "data",
    outputPriceColumn = "preco",
):

    output = dataframe[[dateColumn, priceColumn]].copy()
    return output.rename(
        columns={
            dateColumn: outputDateColumn,
            priceColumn: outputPriceColumn,
        }
    )
