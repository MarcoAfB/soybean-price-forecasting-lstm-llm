import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


class LinearPriceMapping:

    def __init__(self, coefficient, intercept):
        self.coefficient = coefficient
        self.intercept = intercept

    def predict(self, values):

        return self.coefficient * np.asarray(values, dtype=float).reshape(-1) + self.intercept


def fitLinearPriceMapping(
    externalPrices,
    targetPrices,
):

    xValues = np.asarray(externalPrices, dtype=float).reshape(-1)
    yValues = np.asarray(targetPrices, dtype=float).reshape(-1)
    if xValues.shape != yValues.shape:
        raise ValueError("external_prices and target_prices must have the same shape.")
    if xValues.size == 0:
        raise ValueError("At least one observation is required to fit the mapping.")

    estimator = LinearRegression()
    estimator.fit(xValues.reshape(-1, 1), yValues.reshape(-1, 1))
    coefficient = float(estimator.coef_[0, 0])
    intercept = float(estimator.intercept_[0])
    return LinearPriceMapping(coefficient=coefficient, intercept=intercept)


def fitMappingFromOverlap(
    externalPrices,
    targetPrices,
    dateColumn = "date",
    priceColumn = "price",
):

    external = externalPrices[[dateColumn, priceColumn]].rename(
        columns={priceColumn: "external_price"}
    )
    target = targetPrices[[dateColumn, priceColumn]].rename(
        columns={priceColumn: "target_price"}
    )
    overlap = external.merge(target, on=dateColumn, how="inner")
    return fitLinearPriceMapping(
        overlap["external_price"].to_numpy(),
        overlap["target_price"].to_numpy(),
    )


def interpolateMissingDate(
    dataframe,
    date,
    priceColumn,
    dateColumn = "date",
):

    timestamp = pd.to_datetime(date)
    dates = pd.to_datetime(dataframe[dateColumn])
    if timestamp in set(dates):
        raise ValueError(
            f"The date {timestamp.date()} already exists in the dataframe."
        )

    before = dataframe[dates < timestamp]
    after = dataframe[dates > timestamp]
    if before.empty or after.empty:
        return None

    priceBefore = float(before.iloc[-1][priceColumn])
    priceAfter = float(after.iloc[0][priceColumn])
    return (priceBefore + priceAfter) / 2.0


def imputeMissingDates(
    dataframe,
    missingDates,
    priceColumn,
    dateColumn = "date",
):

    newRows = []
    for date in missingDates:
        value = interpolateMissingDate(dataframe, pd.to_datetime(date), priceColumn, dateColumn)
        if value is not None:
            newRows.append({dateColumn: pd.to_datetime(date), priceColumn: value})

    if not newRows:
        return dataframe.copy()

    return (
        pd.concat([dataframe, pd.DataFrame(newRows)], axis=0, ignore_index=True)
        .sort_values(dateColumn)
        .reset_index(drop=True)
    )


def imputeBrazilPricesFromExternalAndCalendar(
    externalPrices,
    brazilPrices,
    calendar,
    dateColumn = "date",
    priceColumn = "price",
):

    mapping = fitMappingFromOverlap(
        externalPrices=externalPrices,
        targetPrices=brazilPrices,
        dateColumn=dateColumn,
        priceColumn=priceColumn,
    )

    external = externalPrices[[dateColumn, priceColumn]].rename(
        columns={priceColumn: "external_price"}
    )
    brazil = brazilPrices[[dateColumn, priceColumn]].rename(
        columns={priceColumn: "brazil_price"}
    )
    calendarDates = calendar[[dateColumn]].drop_duplicates()

    externalMissingBrazil = external.merge(
        brazil,
        on=dateColumn,
        how="left",
        indicator=True,
    )
    externalMissingBrazil = externalMissingBrazil[
        externalMissingBrazil["_merge"] == "left_only"
    ]
    predictionCandidates = externalMissingBrazil.merge(calendarDates, on=dateColumn)
    predicted = pd.DataFrame(
        {
            dateColumn: predictionCandidates[dateColumn],
            priceColumn: mapping.predict(predictionCandidates["external_price"].to_numpy()),
        }
    )

    imputed = (
        pd.concat(
            [brazilPrices[[dateColumn, priceColumn]], predicted],
            axis=0,
            ignore_index=True,
        )
        .sort_values(dateColumn)
        .reset_index(drop=True)
    )

    calendarMissingExternal = calendarDates.merge(
        external,
        on=dateColumn,
        how="left",
        indicator=True,
    )
    calendarMissingExternal = calendarMissingExternal[
        calendarMissingExternal["_merge"] == "left_only"
    ][[dateColumn]]
    calendarMissingExternalAndBrazil = calendarMissingExternal.merge(
        brazil,
        on=dateColumn,
        how="left",
        indicator=True,
    )
    missingDates = calendarMissingExternalAndBrazil[
        calendarMissingExternalAndBrazil["_merge"] == "left_only"
    ][dateColumn].to_list()

    return imputeMissingDates(
        imputed,
        missingDates=missingDates,
        priceColumn=priceColumn,
        dateColumn=dateColumn,
    )
