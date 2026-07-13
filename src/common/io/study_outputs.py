

import joblib
import numpy as np
import optuna

from src.common.config.files import writeJson
from src.common.io.runtime import currentTimestamp, prepareDirectory, trialAttr




def saveForecastingStudyOutputs(
    study,
    outputDirectory,
    kind,
    *,
    timestamp = None,
):
    names = {
        "price": "lstm_optimization_results.json",
        "tanh": "lstm_llm_tanh_optimization_results.json",
        "probability": "lstm_llm_probability_optimization_results.json",
    }
    strategies = {
        "price": "LSTM - Bayesian Optimization",
        "tanh": (
            "LSTM with PRE-COMPUTED SENTIMENTS (TANH) - "
            "Bayesian Optimization"
        ),
        "probability": (
            "LSTM with PRE-COMPUTED PROBABILITIES (SOFTMAX) - "
            "Bayesian Optimization"
        ),
    }
    output = prepareDirectory(outputDirectory)
    path = output / names[kind]
    bestTrial = study.best_trial
    bestMetrics = forecastTrialMetrics(bestTrial)
    value = {
        "bestValue": float(study.best_value),
        "bestMape": float(bestTrial.user_attrs.get("bestValidationMape", 0)),
        "bestMetrics": bestMetrics,
        "bestTrial": int(bestTrial.number),
        "bestParameters": bestTrial.params,
        "numTrials": len(study.trials),
        "dateTime": timestamp or currentTimestamp(),
        "strategy": strategies[kind],
    }
    writeJson(path, value, ensureAscii=True)
    return {"summary": path}


def saveTanhStudyOutputs(
    study,
    outputDirectory,
    *,
    timestamp = None,
    includeVisualizations = True,
):
    output = prepareDirectory(outputDirectory)
    bestTrial = study.best_trial
    summaryPath = output / "optimization_results_pt.json"
    studyPath = output / "optuna_study_pt.pkl"
    trialsPath = output / "all_trials_pt.csv"
    value = {
        "best_value": float(study.best_value),
        "best_trial": int(bestTrial.number),
        "best_parameters": bestTrial.params,
        "num_trials": len(study.trials),
        "splits": {
            "train": "tanh_train.csv",
            "validation": "tanh_validation.csv",
            "test": "tanh_test.csv",
        },
        "timestamp": timestamp or currentTimestamp(),
    }
    writeJson(summaryPath, value, ensureAscii=True)
    joblib.dump(study, studyPath)
    study.trials_dataframe().to_csv(trialsPath, index=False)
    paths = {
        "summary": summaryPath,
        "study": studyPath,
        "trials": trialsPath,
    }
    if includeVisualizations:
        paths.update(
            writeVisualizations(
                study,
                output / "optimization_history_pt.html",
                output / "param_importances_pt.html",
            )
        )
    return paths


def saveProbabilityStudyOutputs(
    study,
    outputDirectory,
    trainLabels,
    testLabels,
    *,
    timestamp = None,
    includeVisualizations = True,
):
    output = prepareDirectory(outputDirectory)
    bestTrial = study.best_trial
    summaryPath = output / "llm_probabilidade_optimization_results.json"
    studyPath = output / "llm_probabilidade_optuna_study.pkl"
    trialsPath = output / "llm_probabilidade_all_trials.csv"
    trainDistribution = labelDistribution(trainLabels)
    testDistribution = labelDistribution(testLabels)
    value = {
        "bestValue": float(study.best_value),
        "bestAccuracy": float(
            bestTrial.user_attrs.get("melhorAcuraciaValidacao", 0)
        ),
        "bestTrial": int(bestTrial.number),
        "bestParameters": bestTrial.params,
        "numTrials": len(study.trials),
        "dateTime": timestamp or currentTimestamp(),
        "outputType": "probabilistic_softmax",
        "lossFunction": "CrossEntropyLoss",
        "testSet": {
            "totalSamples": len(testLabels),
            "distribution": {
                "negative": testDistribution["negative"],
                "neutral": testDistribution["neutral"],
                "positive": testDistribution["positive"],
            },
            "file": "probability_test.csv",
        },
        "splits": {
            "train": "probability_train.csv",
            "validation": "probability_validation.csv",
            "test": "probability_test.csv",
        },
        "trainDistribution": {
            "original": trainDistribution,
            "usedInTraining": {
                "strategy": "no_oversample",
                **trainDistribution,
            },
        },
    }
    writeJson(summaryPath, value, ensureAscii=False)
    joblib.dump(study, studyPath)
    study.trials_dataframe().to_csv(trialsPath, index=False)
    paths = {
        "summary": summaryPath,
        "study": studyPath,
        "trials": trialsPath,
    }
    if includeVisualizations:
        paths.update(
            writeVisualizations(
                study,
                output / "llm_probabilidade_optimization_history.html",
                output / "llm_probabilidade_param_importances.html",
            )
        )
    return paths


def labelDistribution(labels):
    values = np.asarray(labels)
    return {
        "total": len(values),
        "negative": int((values == -1).sum()),
        "neutral": int((values == 0).sum()),
        "positive": int((values == 1).sum()),
    }


def writeVisualizations(
    study,
    historyPath,
    importancePath,
):
    try:
        from optuna.visualization import (
            plot_optimization_history,
            plot_param_importances,
        )

        plot_optimization_history(study).write_html(historyPath)
        plot_param_importances(study).write_html(importancePath)
    except Exception:
        return {}
    return {"history": historyPath, "importance": importancePath}


def forecastTrialMetrics(trial):
    return {
        "train_loss": trialAttr(trial, "bestTrainingLoss"),
        "train_mape": trialAttr(trial, "bestTrainingMape"),
        "train_rmse": trialAttr(trial, "bestTrainingRmse"),
        "train_mae": trialAttr(trial, "bestTrainingMae"),
        "train_r2": trialAttr(trial, "bestTrainingR2"),
        "validation_loss": trialAttr(trial, "bestValidationLoss", default=trial.value),
        "validation_mape": trialAttr(trial, "bestValidationMape"),
        "validation_rmse": trialAttr(trial, "bestValidationRmse"),
        "validation_mae": trialAttr(trial, "bestValidationMae"),
        "validation_r2": trialAttr(trial, "bestValidationR2"),
    }

