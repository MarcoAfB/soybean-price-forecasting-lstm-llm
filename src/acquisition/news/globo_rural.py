import logging

import requests
from bs4 import BeautifulSoup

from src.acquisition.news.scraper_base import (
    ArticleRecord,
    NewsScraper,
)

logger = logging.getLogger(__name__)


class GloboRuralScraper(NewsScraper):

    listingUrl = (
        "https://globorural.globo.com/agricultura/soja/index/feed/pagina-"
    )

    @property
    def sourceName(self):
        return "globo rural"

    def scrapePage(self, pageNumber):
        articles = []
        listingUrl = f"{self.listingUrl}{pageNumber}"

        response = requests.get(
            listingUrl, headers=self.config["headers"], timeout=30
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        for linkTag in soup.find_all("a", class_="feed-post-link"):
            href = linkTag.get("href")
            if not href:
                continue

            try:
                article = self.scrapeArticle(href)
                if article is not None:
                    articles.append(article)
            except Exception:
                logger.warning(
                    "Failed to scrape article %s", href, exc_info=True
                )

        return articles

    def scrapeArticle(self, url):
        response = requests.get(url, headers=self.config["headers"], timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        titleTag = soup.find("h1", class_="content-head__title")
        if titleTag is None:
            return None
        title = titleTag.text.strip()

        dateTag = soup.find("p", class_="content-publication-data__updated")
        if dateTag is None:
            return None
        timeTag = dateTag.find("time")
        if timeTag is None:
            return None
        date = timeTag.text.split()[0]

        content = ""
        for paragraph in soup.find_all("p", class_="content-text__container"):
            classes = paragraph.get("class", [])
            if len(classes) != 1:
                continue

            rawTokens = str(paragraph).split()
            if len(rawTokens) < 2:
                continue
            bracketCount = sum(1 for char in rawTokens[1] if char == "<")
            if bracketCount == 0:
                content += " " + paragraph.text

        return ArticleRecord(
            date=date,
            title=title,
            source=self.sourceName,
            content=content.strip(),
        )
