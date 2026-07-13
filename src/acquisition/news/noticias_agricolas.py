import logging

import requests
from bs4 import BeautifulSoup

from src.acquisition.news.scraper_base import (
    ArticleRecord,
    NewsScraper,
)

logger = logging.getLogger(__name__)


class NoticiasAgricolasScraper(NewsScraper):

    baseUrl = "https://www.noticiasagricolas.com.br"
    listingUrl = (
        "https://www.noticiasagricolas.com.br/noticias/soja/?page="
    )

    @property
    def sourceName(self):
        return "notícias agrícolas"

    def scrapePage(self, pageNumber):

        articles = []
        listingUrl = f"{self.listingUrl}{pageNumber}"

        response = requests.get(
            listingUrl, headers=self.config["headers"], timeout=30
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        wrapper = soup.find("div", class_="lista-wrapper middle")
        if wrapper is None:
            logger.warning("News list not found on page %d", pageNumber)
            return articles

        for linkTag in wrapper.find_all("a"):
            href = linkTag.get("href")
            if not href:
                continue

            articleUrl = self.baseUrl + href
            try:
                article = self.scrapeArticle(articleUrl)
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

        titleTag = soup.find("h1", class_="page-title")
        if titleTag is None:
            return None
        title = titleTag.text.strip()

        dateTag = soup.find("div", class_="datas")
        if dateTag is None:
            return None
        date = dateTag.text.split()[2]

        content = ""
        materia = soup.find("div", class_="materia")
        if materia is not None:
            for paragraph in materia.find_all("p"):
                # Count '<' in the first raw HTML token to skip embedded tags.
                firstToken = str(paragraph).split()[0] if str(paragraph).split() else ""
                bracketCount = sum(1 for char in firstToken if char == "<")
                if bracketCount == 1:
                    content += " " + paragraph.text

        return ArticleRecord(
            date=date,
            title=title,
            source=self.sourceName,
            content=content.strip(),
        )
