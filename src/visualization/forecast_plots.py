from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plotForecastComparison(
    actual,
    predicted,
    outputPath,
    title = "Forecast vs Actual",
    dpi = 300,
    show = False,
):
    fig, ax = plt.subplots(figsize=(14, 6))

    index = np.arange(len(actual))
    ax.plot(index, actual, label="Actual", linewidth=2, color="blue")
    ax.plot(
        index,
        predicted,
        label="Predicted",
        linewidth=2,
        alpha=0.7,
        color="orange",
    )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Price", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    path = Path(outputPath)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return path


def plotModelComparison(
    modelPredictions,
    actual,
    outputPath,
    title = "Model Comparison",
    dpi = 300,
    show = False,
):
    fig, ax = plt.subplots(figsize=(16, 8))

    index = np.arange(len(actual))
    ax.plot(index, actual, label="Actual", linewidth=2.5, color="black", zorder=10)

    colors = plt.cm.Set2(np.linspace(0, 1, len(modelPredictions)))
    for (modelName, predictions), color in zip(
        modelPredictions.items(), colors
    ):
        ax.plot(
            index[: len(predictions)],
            predictions,
            label=modelName,
            linewidth=1.5,
            alpha=0.7,
            color=color,
        )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Price", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    path = Path(outputPath)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return path
