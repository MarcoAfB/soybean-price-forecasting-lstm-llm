# Data acquisition

The article's price series and news corpus are not distributed in this
repository. They are subject to third-party copyright, database, and website
terms. The labeled 1,000-article fine-tuning set is also author-held.

## Price inputs

Obtain the source exports manually:

- [International soybean series](https://br.investing.com/commodities/us-soybeans)
- [Brazilian soybean series](https://br.investing.com/commodities/us-soybeans-opinion/23?cid=964523)

Place CSV exports at:

```text
data/raw/external_soybean_prices.csv
data/raw/brazil_soybean_prices.csv
data/raw/market_calendar.csv
```

The canonical configuration expects `Data` and `Último`, dates formatted as
`DD.MM.YYYY`, and localized decimal values. `market_calendar.csv` must contain
the trading dates used in the study in the same CSV schema; weekends and
holidays must not be introduced as observations. The code does not download
these files.

## Ibovespa calendar for missing-day checks

Use the daily [Ibovespa historical-data export](https://br.investing.com/indices/bovespa-historical-data)
as the reference for `data/raw/market_calendar.csv`. Save it as
`data/raw/Ibovespa.csv`, retaining the `Data` column in `DD.MM.YYYY` format.
Only the dates are used; the IBOV is not an additional price input to the
model.

Compare the dates in both files after each update. Within the downloaded date
range, a date missing from the Ibovespa reference is a non-trading day, not a
soybean-data gap; a reference trading date absent from a soybean series is a
candidate for missing-value handling. Do not add weekend or holiday rows to the
calendar.

Run:

```shell
python -m src.scripts.run_price_pipeline --config configs/datasets/prices/soybean_prices.yaml
python -m src.scripts.run_price_correlation --config configs/datasets/prices/soybean_prices.yaml
```

The expected paper dataset has 3,261 daily trading records from 2012-06-12
through 2025-07-19. It contains 2,281 training, 490 validation, and 490 test
records. The published preprocessing used 1,265 regression imputations from the
CBOT series, 24 linear interpolations, and 1,289 imputations in total. The
reported correlation was 0.9948 and the imputation regression test R² was
0.9924. Only one imputation fell in the final test set.

The local processed artifact currently present in this workspace contains a
duplicate 2025-04-04 record and a Saturday 2025-07-19 record. The canonical
validator rejects duplicate and weekend observations. Resolving this while
retaining all published counts and split boundaries requires corrected source
data or an authoritative calendar/imputation artifact from the authors.

## News inputs

Collection code exists for Canal Rural, Notícias Agrícolas, and Globo Rural:

```shell
python -m src.scripts.run_news_collection --config configs/datasets/news/soybean_news_collection.yaml
python -m src.scripts.run_news_pipeline --config configs/datasets/news/soybean_news.yaml
```

The checked-in collection configuration is deliberately small (pages 2–9) and
is suitable for operational checking, not corpus reconstruction. The published
corpus contains 27,024 articles: 11,182 Canal Rural (2012-06-29–2025-08-01),
13,521 Notícias Agrícolas (2015-01-02–2025-07-31), and 2,321 Globo Rural
(2022-10-03–2025-08-08).

Website HTML, pagination, selectors, blocking mechanisms, and policies may have
changed since the original collection. The scripts may require updates; their
presence does not guarantee exact reconstruction. Historical articles may no
longer be available. Users must comply with each site's terms, `robots.txt`,
rate limits, and copyright. Never assume that running the scraper reproduces the
published corpus.

## Labeled sentiment input

Place the author-held file at:

```text
data/raw/sentiment/money_times_labeled_news.csv
```

Despite the historical filename, the canonical input is the study's 1,000
Brazilian agribusiness articles, sampled without replacement only from the
training period, with labels -1, 0, and 1. The pipeline rejects a different row
count rather than silently treating it as the published dataset. 
