import numpy as np


def cumulativeReturn(returns):

    return float(np.prod(1.0 + np.asarray(returns, dtype=float)) - 1.0)


def maximumDrawdown(returns):

    cumulative = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    peaks = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - peaks) / peaks
    return float(np.min(drawdowns))


def sharpeRatio(returns, annualization = 252):

    values = np.asarray(returns, dtype=float)
    std = np.std(values, ddof=1)
    if std == 0:
        return 0.0
    return float(
        (np.mean(values) * annualization)
        / (std * np.sqrt(annualization))
    )
