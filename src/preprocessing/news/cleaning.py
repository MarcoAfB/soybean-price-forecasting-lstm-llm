import re

import pandas as pd


whitespaceRe = re.compile(r"\s+")

newsColumns = (
    "Data",
    "Titulo",
    "Jornal",
    "Conteudo",
)

standardToNewsColumns = {
    "Date": "Data",
    "Title": "Titulo",
    "Source": "Jornal",
    "Content": "Conteudo",
}


def normalizeNewsText(text):

    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return whitespaceRe.sub(" ", str(text)).strip()


def removeDuplicateArticles(
    dataframe,
    subset = ("Data", "Titulo", "Jornal", "Conteudo"),
):

    existingSubset = [column for column in subset if column in dataframe.columns]
    if not existingSubset:
        return dataframe.copy()
    return dataframe.drop_duplicates(subset=existingSubset, keep="first").copy()


def toNewsSchema(dataframe):

    news = dataframe.drop(
        columns=[
            column
            for column in dataframe.columns
            if str(column).startswith("Unnamed:")
        ],
        errors="ignore",
    ).rename(columns=standardToNewsColumns)

    missing = [column for column in newsColumns if column not in news]
    if missing:
        raise ValueError(f"News dataframe is missing required columns: {missing}.")

    return news.loc[:, list(newsColumns)].copy()


def cleanNewsArticles(dataframe):

    news = toNewsSchema(dataframe)
    news = news.dropna(subset=list(newsColumns))
    news = news.drop_duplicates(subset=["Titulo"], keep="first")
    return news.reset_index(drop=True)
