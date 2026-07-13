import pandas as pd


def aggregateScalarSentimentByDay(
    dataframe,
    dateColumn = "data",
    sentimentColumn = "sentimento",
):

    frame = dataframe.copy()
    frame[dateColumn] = pd.to_datetime(frame[dateColumn]).dt.date
    return (
        frame.groupby(dateColumn, as_index=False)[sentimentColumn]
        .mean()
        .sort_values(dateColumn)
        .reset_index(drop=True)
    )


def aggregateProbabilitySentimentByDay(
    dataframe,
    dateColumn = "data",
    probabilityColumns = ("prob_neg", "prob_neu", "prob_pos"),
):

    frame = dataframe.copy()
    frame[dateColumn] = pd.to_datetime(frame[dateColumn]).dt.date
    return (
        frame.groupby(dateColumn, as_index=False)[list(probabilityColumns)]
        .mean()
        .sort_values(dateColumn)
        .reset_index(drop=True)
    )
