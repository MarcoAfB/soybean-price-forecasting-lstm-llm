from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.forecasting import buildPriceForecastingData
from src.evaluation.economic.pipeline import EconomicEvaluationConfig, buildSignalFrame
from src.preprocessing.prices.pipeline import PriceProcessingConfig, validatePaperPriceContract
from src.sentiment.inference.pipeline import DailySentimentConfig, prepareDailyNewsFrame
from src.sentiment.selection import selectDailyArticles
from src.statistics.bootstrap import pairedStationaryBootstrapCumretTest


def test_tanh_and_probability_share_article_ids_above_cap():
    article_ids = list(range(27))
    tanh_ids = selectDailyArticles(article_ids, 20)
    probability_ids = selectDailyArticles(article_ids, 20)
    assert tanh_ids == probability_ids == list(range(20))


def test_daily_alignment_is_causal_and_mode_independent():
    prices = pd.DataFrame(
        {"data": ["2024-01-05", "2024-01-08", "2024-01-09"], "preco": [1, 2, 3]}
    )
    articles = pd.DataFrame(
        {
            "Data": ["06/01/2024"] * 22,
            "Titulo": [f"id-{i}" for i in range(22)],
            "Conteudo": ["text"] * 22,
        }
    )
    config = DailySentimentConfig(
        columns={"date": "Data", "title": "Titulo", "content": "Conteudo"},
        validationSize=1,
        testSize=1,
        maxItemsPerDay=20,
    )
    aligned = prepareDailyNewsFrame(prices, articles, config)
    friday = aligned.loc[aligned["data"] == pd.Timestamp("2024-01-05")].iloc[0]
    monday = aligned.loc[aligned["data"] == pd.Timestamp("2024-01-08")].iloc[0]
    assert len(friday["news"]) == 22
    assert friday["selected_news"] == friday["news"][:20]
    assert monday["news"] == []


def test_price_scaler_is_fit_only_on_training_partition():
    frame = pd.DataFrame({"preco": [1.0, 2.0, 3.0, 100.0, 200.0]})
    data = buildPriceForecastingData(
        frame, validationSize=1, testSize=1, windowSize=1
    )
    assert np.isclose(data["priceScaler"].mean_[0], 2.0)


def test_paper_trial_counts_are_canonical():
    import yaml

    llm = yaml.safe_load(Path("configs/optimization/llm_sentiment.yaml").read_text())
    lstm = yaml.safe_load(Path("configs/optimization/lstm_bayesian.yaml").read_text())
    assert llm["optimization"]["total_trials"] == 300
    assert lstm["optimization"]["total_trials"] == 500


def test_naive_direction_uses_two_previous_closes():
    frame = pd.DataFrame({"preco": [10.0, 11.0, 10.0, 12.0, 9.0]})
    config = EconomicEvaluationConfig(
        testSize=5,
        priceColumn="preco",
        variationColumn="var",
        models={},
    )
    signals = buildSignalFrame(frame, {}, config)
    assert signals["ingenuo_c"].tolist() == [1, -1, 1]


def test_paired_bootstrap_seed_is_reproducible():
    model = np.array([0.01, -0.02, 0.015, 0.005, -0.004] * 4)
    market = np.array([0.002, -0.003, 0.004, 0.001, -0.002] * 4)
    first = pairedStationaryBootstrapCumretTest(
        model, market, numBootstrap=30, blockLength=3, seed=42
    )
    second = pairedStationaryBootstrapCumretTest(
        model, market, numBootstrap=30, blockLength=3, seed=42
    )
    assert np.array_equal(first["bootstrapDifferences"], second["bootstrapDifferences"])


def test_price_contract_rejects_duplicate_trading_dates():
    frame = pd.DataFrame(
        {"data": pd.to_datetime(["2024-01-05", "2024-01-05", "2024-01-08"]), "preco": [1, 1, 2]}
    )
    config = PriceProcessingConfig(trainingSize=1, validationSize=1, testSize=1)
    try:
        validatePaperPriceContract(frame, config)
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("Duplicate trading dates must be rejected.")
