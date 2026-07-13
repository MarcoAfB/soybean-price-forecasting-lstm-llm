import logging

import requests
from bs4 import BeautifulSoup

from src.acquisition.news.scraper_base import (
    ArticleRecord,
    NewsScraper,
)

logger = logging.getLogger(__name__)


class CanalRuralScraper(NewsScraper):

    listingUrl = (
        "https://www.canalrural.com.br/agricultura/projeto-soja-brasil/page/"
    )

    @property
    def sourceName(self):
        return "canal rural"

    def scrapePage(self, pageNumber):
        articles = []
        listingUrl = f"{self.listingUrl}{pageNumber}/"

        response = requests.get(
            listingUrl, headers=self.config["headers"], timeout=30
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        for linkTag in soup.find_all("a", "feed-link hover gap-0"):
            href = linkTag.get("href")
            if not href:
                continue

            try:
                article = self.scrapeArticle(href)
                if article is not None:
                    articles.append(article)
            except Exception:
                logger.warning(
                    "Failed to scrape article", exc_info=True
                )

        return articles

    def scrapeArticle(self, url):
        response = requests.get(url, headers=self.config["headers"], timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        titleTag = soup.find(
            "h1", class_="content-title text-gray-700 m-0"
        )
        if titleTag is None:
            return None
        title = " ".join(titleTag.text.split())

        timeTag = soup.find(
            "time",
            class_="text-gray-500 content-infopost mb-0 d-flex "
            "align-items-center gap-1 me-3",
        )
        if timeTag is None:
            return None
        date = timeTag.text.split()[0]

        content = ""
        contentDivs = soup.find_all("div", class_="single-content")
        for contentDiv in contentDivs:
            for paragraph in contentDiv.find_all("p"):
                content += " " + paragraph.text

        return ArticleRecord(
            date=date,
            title=title,
            source=self.sourceName,
            content=content.strip(),
        )
