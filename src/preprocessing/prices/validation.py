import pandas as pd


def validateChronology(
    dataframe,
    dateColumn,
    ascending = True,
):

    dates = pd.to_datetime(dataframe[dateColumn])
    return bool(dates.is_monotonic_increasing if ascending else dates.is_monotonic_decreasing)


def findMissingDates(
    dataframe,
    dateColumn,
    frequency = "D",
):

    dates = pd.to_datetime(dataframe[dateColumn]).dropna().sort_values()
    if dates.empty:
        return pd.DatetimeIndex([])
    expected = pd.date_range(dates.iloc[0], dates.iloc[-1], freq=frequency)
    return expected.difference(pd.DatetimeIndex(dates))


def findDuplicateRecords(
    dataframe,
    subset,
):

    return dataframe[dataframe.duplicated(subset=list(subset), keep=False)].copy()


def findInvalidNumericValues(
    dataframe,
    valueColumns,
):

    numeric = dataframe.loc[:, list(valueColumns)].apply(pd.to_numeric, errors="coerce")
    invalidMask = numeric.isna().any(axis=1)
    return dataframe[invalidMask].copy()
