import numpy as np
import pandas as pd


def mergeNewsByPeriod(
    priceDf,
    newsByDay,
):
    mergedDf = pd.merge_asof(
        newsByDay,
        priceDf[["data"]],
        left_on="dataNoticia",
        right_on="data",
        direction="backward",
    )
    aggregatedNews = mergedDf.groupby("data").agg({"texto": "sum"}).reset_index()
    df = pd.merge(priceDf, aggregatedNews, on="data", how="left")
    df.rename(columns={"texto": "news"}, inplace=True)
    df["news"] = df["news"].apply(lambda x: x if isinstance(x, list) else [])
    return df


def mergeProbabilisticSentimentsByPeriod(
    priceDf,
    sentimentsDf,
):
    sortedSentiments = (
        sentimentsDf[["data", "prob_neg", "prob_neu", "prob_pos"]]
        .sort_values("data")
        .copy()
    )
    sortedPrices = priceDf[["data"]].sort_values("data").copy()

    mergedDf = pd.merge_asof(
        sortedPrices,
        sortedSentiments,
        on="data",
        direction="backward",
    )

    finalDf = pd.merge(priceDf[["data"]], mergedDf, on="data", how="left")

    finalDf["prob_neg"] = finalDf["prob_neg"].fillna(0.33)
    finalDf["prob_neu"] = finalDf["prob_neu"].fillna(0.34)
    finalDf["prob_pos"] = finalDf["prob_pos"].fillna(0.33)

    return finalDf[["prob_neg", "prob_neu", "prob_pos"]].values


def mergeScalarSentimentsByPeriod(
    priceDf,
    sentimentsDf,
    sentimentColumn = "sentimento",
    neutralValue = 0.0,
):
    sortedSentiments = (
        sentimentsDf[["data", sentimentColumn]]
        .sort_values("data")
        .copy()
    )
    sortedPrices = priceDf[["data"]].sort_values("data").copy()

    mergedDf = pd.merge_asof(
        sortedPrices,
        sortedSentiments,
        on="data",
        direction="backward",
    )

    finalDf = pd.merge(priceDf[["data"]], mergedDf, on="data", how="left")
    finalDf[sentimentColumn] = finalDf[sentimentColumn].fillna(neutralValue)

    return finalDf[sentimentColumn].values
