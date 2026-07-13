import logging

import numpy as np
import torch
from torch import nn

from src.sentiment.selection import selectDailyArticles


logger = logging.getLogger(__name__)


def extractTanhSentiments(
    model,
    tokenizer,
    newsTextsPerDay,
    *,
    batchSize = 8,
    maxNews = 20,
    maxLength = 512,
    device = "cpu",
    neutralValue = 0.0,
):
    model.eval()
    sentiments = []

    for dayIdx, dayNews in enumerate(newsTextsPerDay):
        if not dayNews or len(dayNews) == 0:
            sentiments.append(neutralValue)
            continue

        dayNews = selectDailyArticles(dayNews, maxNews)

        dayScores = []

        for startIdx in range(0, len(dayNews), batchSize):
            chunk = dayNews[startIdx : startIdx + batchSize]

            encoded = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=maxLength,
            ).to(device)

            with torch.no_grad():
                scores = predictScalar(model, encoded)

            dayScores.extend(scores.cpu().numpy().flatten().tolist())
            del encoded

        sentiments.append(float(np.mean(dayScores)))

        if (dayIdx + 1) % 100 == 0:
            logger.info("Processed sentiments for %d/%d days", dayIdx + 1, len(newsTextsPerDay))

    return np.array(sentiments, dtype=np.float64)


def extractProbabilisticSentiments(
    model,
    tokenizer,
    newsTextsPerDay,
    *,
    batchSize = 8,
    maxNews = 20,
    maxLength = 512,
    device = "cpu",
    neutralProbabilities = (0.33, 0.34, 0.33),
):
    model.eval()
    allProbabilities = []
    neutral = np.array(neutralProbabilities, dtype=np.float64)

    for dayIdx, dayNews in enumerate(newsTextsPerDay):
        if not dayNews or len(dayNews) == 0:
            allProbabilities.append(neutral)
            continue

        dayNews = selectDailyArticles(dayNews, maxNews)
        dayProbs = []

        for startIdx in range(0, len(dayNews), batchSize):
            chunk = dayNews[startIdx : startIdx + batchSize]

            encoded = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=maxLength,
            ).to(device)

            with torch.no_grad():
                probs = predictProbabilities(model, encoded)

            dayProbs.append(probs.cpu().numpy())
            del encoded

        dayProbsArr = np.concatenate(dayProbs, axis=0)
        avgProbs = np.mean(dayProbsArr, axis=0)
        allProbabilities.append(avgProbs)

        if (dayIdx + 1) % 100 == 0:
            logger.info("Processed probabilities for %d/%d days", dayIdx + 1, len(newsTextsPerDay))

    return np.array(allProbabilities, dtype=np.float64)


def predictScalar(model, encoded):
    predictor = getattr(model, "predict_sentiment", None)
    if predictor is not None:
        return callPredictor(predictor, encoded)
    predictor = getattr(model, "predictSentiment")
    return callPredictor(predictor, encoded)


def predictProbabilities(model, encoded):
    predictor = getattr(model, "predict_probabilities", None)
    if predictor is not None:
        return callPredictor(predictor, encoded)
    predictor = getattr(model, "predictProbabilities")
    return callPredictor(predictor, encoded)


def callPredictor(predictor, encoded):
    try:
        return predictor(
            inputIds=encoded["input_ids"],
            attentionMask=encoded["attention_mask"],
        )
    except TypeError:
        return predictor(**encoded)
