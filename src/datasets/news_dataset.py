import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


class TemporalNewsDataset(Dataset):  # type: ignore[type-arg]

    def __init__(
        self,
        dataframe,
        windowSize,
        scaler,
        priceColumn = "preco",
        newsColumn = "noticias",
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.windowSize = windowSize
        self.scaler = scaler
        self.newsColumn = newsColumn

        prices = dataframe[priceColumn].values.reshape(-1, 1)
        self.normalizedPrices = scaler.transform(prices).flatten()
        self.validIndices = list(range(windowSize, len(dataframe)))

    def __len__(self):
        return len(self.validIndices)

    def __getitem__(
        self, index
    ):
        realIndex = self.validIndices[index]

        priceWindow = self.normalizedPrices[
            realIndex - self.windowSize : realIndex
        ]
        priceWindow = priceWindow.reshape(-1, 1)

        newsWindow = []
        for i in range(realIndex - self.windowSize, realIndex):
            dailyNews = self.dataframe.iloc[i][self.newsColumn]
            newsWindow.append(dailyNews if isinstance(dailyNews, list) else [])

        targetPrice = self.normalizedPrices[realIndex]

        return (
            torch.tensor(priceWindow, dtype=torch.float32),
            newsWindow,
            torch.tensor([targetPrice], dtype=torch.float32),
        )


def customCollateFn(
    batch,
):
    prices = torch.stack([item[0] for item in batch])
    news = [item[1] for item in batch]
    targets = torch.stack([item[2] for item in batch])
    return prices, news, targets
