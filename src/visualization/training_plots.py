from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix




def plotForecastingTrainingResults(
    trainHistory,
    validationHistory,
    testMetrics,
    outputDirectory,
    kind,
    *,
    show = True,
):
    outputPath = Path(outputDirectory) / "resultados_treinamento.png"
    if kind in {"joint_tanh", "joint_probability"}:
        plotJointForecasting(
            trainHistory,
            validationHistory,
            testMetrics,
            outputPath,
            kind,
        )
    else:
        plotFeatureForecasting(
            trainHistory,
            validationHistory,
            testMetrics,
            outputPath,
            kind,
        )
    if show:
        plt.show()
    else:
        plt.close()
    return outputPath


def plotTrainingResults(
    trainHistory,
    validationHistory,
    testMetrics,
    outputDir,
    filename = "training_results.png",
    dpi = 300,
    show = False,
):
    outputPath = Path(outputDir) / filename
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    figure = plotStyledForecasting(
        trainHistory,
        validationHistory,
        testMetrics,
        outputPath,
        f"Predictions vs Real Values (Test)\nR² = {testMetrics.get('r2', 0.0):.4f}",
        "Time Series — Test",
        dpi,
    )
    if show:
        plt.show()
    else:
        plt.close(figure)
    return outputPath


def plotTanhSentimentTrainingResults(
    trainHistory,
    validationHistory,
    testMetrics,
    outputDirectory,
    *,
    show = True,
):
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))

    axes[0, 0].plot(trainHistory["loss"], label="Train", linewidth=2, color="blue")
    axes[0, 0].plot(
        validationHistory["loss"],
        label="Validation",
        linewidth=2,
        color="orange",
    )
    axes[0, 0].set_xlabel("Epoch", fontsize=12)
    axes[0, 0].set_ylabel("Loss (MSE)", fontsize=12)
    axes[0, 0].set_title("Loss History", fontsize=14, fontweight="bold")
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(trainHistory["mae"], label="Train", linewidth=2, color="blue")
    axes[0, 1].plot(
        validationHistory["mae"],
        label="Validation",
        linewidth=2,
        color="orange",
    )
    axes[0, 1].set_xlabel("Epoch", fontsize=12)
    axes[0, 1].set_ylabel("MAE", fontsize=12)
    axes[0, 1].set_title("MAE History", fontsize=14, fontweight="bold")
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(
        trainHistory["accuracy"], label="Train", linewidth=2, color="blue"
    )
    axes[0, 2].plot(
        validationHistory["accuracy"],
        label="Validation",
        linewidth=2,
        color="orange",
    )
    axes[0, 2].set_xlabel("Epoch", fontsize=12)
    axes[0, 2].set_ylabel("Accuracy", fontsize=12)
    axes[0, 2].set_title("Accuracy History", fontsize=14, fontweight="bold")
    axes[0, 2].legend(fontsize=10)
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 0].axis("off")

    axes[1, 1].scatter(
        testMetrics["continuous_labels"],
        testMetrics["continuous_predictions"],
        alpha=0.5,
        s=20,
        color="purple",
    )
    axes[1, 1].plot(
        [-1, 1], [-1, 1], "r--", linewidth=2, label="Perfect Prediction"
    )
    axes[1, 1].set_xlabel("True Values", fontsize=12)
    axes[1, 1].set_ylabel("Predictions", fontsize=12)
    axes[1, 1].set_title(
        "Predictions vs True (Test)", fontsize=14, fontweight="bold"
    )
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)

    confusion = confusion_matrix(
        testMetrics["class_labels"], testMetrics["class_predictions"]
    )
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Neutral", "Positive"],
        yticklabels=["Negative", "Neutral", "Positive"],
        ax=axes[1, 2],
        cbar_kws={"label": "Count"},
    )
    axes[1, 2].set_xlabel("Predicted", fontsize=12)
    axes[1, 2].set_ylabel("True", fontsize=12)
    axes[1, 2].set_title("Confusion Matrix", fontsize=14, fontweight="bold")

    errorDistribution = (
        testMetrics["continuous_labels"]
        - testMetrics["continuous_predictions"]
    )
    axes[2, 0].hist(
        errorDistribution,
        bins=50,
        alpha=0.7,
        color="green",
        edgecolor="black",
    )
    axes[2, 0].axvline(
        0, color="red", linestyle="--", linewidth=2, label="Zero Error"
    )
    axes[2, 0].set_xlabel("Error (True - Predicted)", fontsize=12)
    axes[2, 0].set_ylabel("Frequency", fontsize=12)
    axes[2, 0].set_title("Error Distribution", fontsize=14, fontweight="bold")
    axes[2, 0].legend(fontsize=10)
    axes[2, 0].grid(True, alpha=0.3)

    classAccuracies = []
    classNames = ["Negative", "Neutral", "Positive"]
    for classIndex, className in zip([-1, 0, 1], classNames):
        classMask = testMetrics["class_labels"] == classIndex
        if classMask.any():
            classAccuracy = np.mean(
                testMetrics["class_predictions"][classMask] == classIndex
            )
        else:
            classAccuracy = 0.0
        classAccuracies.append(classAccuracy)

    positions = np.arange(len(classNames))
    axes[2, 1].bar(
        positions,
        classAccuracies,
        width=0.6,
        color=["#4C78A8", "#F58518", "#54A24B"],
    )
    axes[2, 1].set_xlabel("Class", fontsize=12)
    axes[2, 1].set_ylabel("Per-Class Accuracy", fontsize=12)
    axes[2, 1].set_title("Per-Class Accuracy", fontsize=14, fontweight="bold")
    axes[2, 1].set_xticks(positions)
    axes[2, 1].set_xticklabels(classNames)
    axes[2, 1].set_ylim([0, 1.1])
    axes[2, 1].grid(True, alpha=0.3, axis="y")

    normalizedConfusion = (
        confusion.astype("float") / confusion.sum(axis=1)[:, np.newaxis]
    )
    sns.heatmap(
        normalizedConfusion,
        annot=True,
        fmt=".2%",
        cmap="YlOrRd",
        xticklabels=["Negative", "Neutral", "Positive"],
        yticklabels=["Negative", "Neutral", "Positive"],
        ax=axes[2, 2],
        cbar_kws={"label": "Proportion"},
    )
    axes[2, 2].set_xlabel("Predicted", fontsize=12)
    axes[2, 2].set_ylabel("True", fontsize=12)
    axes[2, 2].set_title(
        "Normalized Confusion Matrix", fontsize=14, fontweight="bold"
    )

    plt.tight_layout()
    outputPath = Path(outputDirectory) / "training_results.png"
    plt.savefig(outputPath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return outputPath


def plotProbabilitySentimentTrainingResults(
    trainHistory,
    validationHistory,
    outputDirectory,
    *,
    show = True,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(trainHistory["loss"], label="Train", linewidth=2, color="blue")
    axes[0].plot(
        validationHistory["loss"],
        label="Validation",
        linewidth=2,
        color="orange",
    )
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss (CrossEntropy)", fontsize=12)
    axes[0].set_title("Loss History", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        trainHistory["accuracy"], label="Train", linewidth=2, color="blue"
    )
    axes[1].plot(
        validationHistory["accuracy"],
        label="Validation",
        linewidth=2,
        color="orange",
    )
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].set_title("Accuracy History", fontsize=14, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    outputPath = Path(outputDirectory) / "training_results.png"
    plt.savefig(outputPath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return outputPath


def plotFeatureForecasting(
    trainHistory,
    validationHistory,
    testMetrics,
    outputPath,
    kind,
):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    lossKey = "perda" if kind == "price" else "loss"
    realKey = "valores_reais" if kind == "price" else "realValues"
    predictionKey = "predicoes" if kind == "price" else "predictions"

    axes[0, 0].plot(trainHistory[lossKey], label="Train", linewidth=2)
    axes[0, 0].plot(
        validationHistory[lossKey], label="Validation", linewidth=2
    )
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss (MSE)")
    axes[0, 0].set_title("Loss History")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(trainHistory["mape"], label="Train", linewidth=2)
    axes[0, 1].plot(
        validationHistory["mape"], label="Validation", linewidth=2
    )
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MAPE (%)")
    axes[0, 1].set_title("MAPE History")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].scatter(
        testMetrics[realKey], testMetrics[predictionKey], alpha=0.5
    )
    axes[1, 0].plot(
        [testMetrics[realKey].min(), testMetrics[realKey].max()],
        [testMetrics[realKey].min(), testMetrics[realKey].max()],
        "r--",
        linewidth=2,
        label="Perfect Prediction",
    )
    axes[1, 0].set_xlabel("Real Values")
    axes[1, 0].set_ylabel("Predictions")
    axes[1, 0].set_title(
        f'Predictions vs Real (Test)\nR² = {testMetrics["r2"]:.4f}'
    )
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    indices = np.arange(len(testMetrics[realKey]))
    axes[1, 1].plot(
        indices, testMetrics[realKey], label="Real", linewidth=2
    )
    axes[1, 1].plot(
        indices,
        testMetrics[predictionKey],
        label="Predicted",
        linewidth=2,
        alpha=0.7,
    )
    axes[1, 1].set_xlabel("Index")
    axes[1, 1].set_ylabel("Price")
    timeTitle = "Temporal Series - Test" if kind == "tanh" else "Time Series - Test"
    axes[1, 1].set_title(timeTitle)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outputPath, dpi=300, bbox_inches="tight")


def plotJointForecasting(
    trainHistory,
    validationHistory,
    testMetrics,
    outputPath,
    kind,
):
    titlePrefix = (
        "Predictions vs Real (Test)"
        if kind == "joint_tanh"
        else "Predictions vs Real Values (Test)"
    )
    plotStyledForecasting(
        trainHistory,
        validationHistory,
        testMetrics,
        outputPath,
        f"{titlePrefix}\nR2 = {testMetrics['r2']:.4f}",
        "Time Series - Test",
        300,
    )


def plotStyledForecasting(
    trainHistory,
    validationHistory,
    testMetrics,
    outputPath,
    scatterTitle,
    timeTitle,
    dpi,
):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].plot(
        trainHistory["perda"], label="Train", linewidth=2, color="blue"
    )
    axes[0, 0].plot(
        validationHistory["perda"],
        label="Validation",
        linewidth=2,
        color="orange",
    )
    axes[0, 0].set_xlabel("Epoch", fontsize=12)
    axes[0, 0].set_ylabel("Loss (MSE)", fontsize=12)
    axes[0, 0].set_title("Loss History", fontsize=14, fontweight="bold")
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(
        trainHistory["mape"], label="Train", linewidth=2, color="blue"
    )
    axes[0, 1].plot(
        validationHistory["mape"],
        label="Validation",
        linewidth=2,
        color="orange",
    )
    axes[0, 1].set_xlabel("Epoch", fontsize=12)
    axes[0, 1].set_ylabel("MAPE (%)", fontsize=12)
    axes[0, 1].set_title("MAPE History", fontsize=14, fontweight="bold")
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].scatter(
        testMetrics["valores_reais"],
        testMetrics["predicoes"],
        alpha=0.5,
        s=20,
        c="blue",
        edgecolors="black",
        linewidth=0.5,
    )
    axes[1, 0].plot(
        [testMetrics["valores_reais"].min(), testMetrics["valores_reais"].max()],
        [testMetrics["valores_reais"].min(), testMetrics["valores_reais"].max()],
        "r--",
        linewidth=2,
        label="Perfect Prediction",
    )
    axes[1, 0].set_xlabel("Real Values", fontsize=12)
    axes[1, 0].set_ylabel("Predictions", fontsize=12)
    axes[1, 0].set_title(
        scatterTitle,
        fontsize=14,
        fontweight="bold",
    )
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)

    indices = np.arange(len(testMetrics["valores_reais"]))
    axes[1, 1].plot(
        indices,
        testMetrics["valores_reais"],
        label="Real",
        linewidth=2,
        color="blue",
    )
    axes[1, 1].plot(
        indices,
        testMetrics["predicoes"],
        label="Predicted",
        linewidth=2,
        alpha=0.7,
        color="orange",
    )
    axes[1, 1].set_xlabel("Index", fontsize=12)
    axes[1, 1].set_ylabel("Price", fontsize=12)
    axes[1, 1].set_title(timeTitle, fontsize=14, fontweight="bold")
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outputPath, dpi=dpi, bbox_inches="tight")
    return fig
