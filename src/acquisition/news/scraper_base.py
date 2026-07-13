import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Standard HTTP headers to avoid bot detection.
defaultHeaders = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/115.0.0.0 Safari/537.36"
    )
}

# Standardized column names for the news corpus.
newsColumns = ("Date", "Title", "Source", "Content")


def ArticleRecord(date, title, source, content):

    return dict(date=date, title=title, source=source, content=content)


def ScraperConfig(**values):

    defaults = {
        "startPage": 2,
        "endPage": 500,
        "outputPath": Path("data/raw/news/scraped_articles.csv"),
        "delaySeconds": 0.5,
        "headers": dict(defaultHeaders),
        "retryCount": 3,
        "retryDelaySeconds": 2.0,
    }
    return dict(**{**defaults, **values})


class NewsScraper(ABC):

    def __init__(self, config = None):
        self.config = config or ScraperConfig()

    @property
    @abstractmethod
    def sourceName(self):
        pass

    @abstractmethod
    def scrapePage(self, pageNumber):
        pass

    def scrapeAll(self):

        allArticles = []

        logger.info("Starting scraping")
        logger.info("Scraping site %s", self.sourceName)

        for page in range(self.config["startPage"], self.config["endPage"]):
            logger.info("Scraping page %d", page)

            for attempt in range(1, self.config["retryCount"] + 1):
                try:
                    articles = self.scrapePage(page)
                    allArticles.extend(articles)
                    break
                except Exception:
                    logger.warning(
                        "Attempt %d of %d failed on page %d of site %s",
                        attempt,
                        self.config["retryCount"],
                        page,
                        self.sourceName,
                        exc_info=True,
                    )
                    if attempt < self.config["retryCount"]:
                        time.sleep(self.config["retryDelaySeconds"])
                    else:
                        logger.error(
                            "All attempts failed on page %d of site %s",
                            page,
                            self.sourceName,
                        )

            if self.config["delaySeconds"] > 0:
                time.sleep(self.config["delaySeconds"])

        df = pd.DataFrame(
            [
                {
                    "Date": article["date"],
                    "Title": article["title"],
                    "Source": article["source"],
                    "Content": article["content"],
                }
                for article in allArticles
            ],
            columns=list(newsColumns),
        )

        logger.info(
            "Collection finished with %d articles from site %s", len(df), self.sourceName
        )
        return df

    def scrapeAndSave(self):

        df = self.scrapeAll()
        outputPath = Path(self.config["outputPath"])
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(outputPath, index=False, encoding="utf-8-sig")
        logger.info("File saved with %d articles", len(df))
        return outputPath
