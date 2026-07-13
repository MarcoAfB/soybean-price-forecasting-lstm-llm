import optuna


def createStudy(
    studyName,
    *,
    seed = 42,
    direction = "minimize",
    nStartupTrials = 5,
    nWarmupSteps = 5,
    intervalSteps = 1,
    storage = None,
    loadIfExists = False,
):

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=nStartupTrials,
        n_warmup_steps=nWarmupSteps,
        interval_steps=intervalSteps,
    )

    study = optuna.create_study(
        study_name=studyName,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=loadIfExists,
    )
    return study


def makeProgressCallback(
    totalTrials,
):

    def studyCallback(
        study, trial
    ):
        if len(study.trials) > 0:
            trialText = formatTrialMetrics(trial)
            bestText = formatTrialMetrics(study.best_trial)
            print(
                f"[{len(study.trials)}/{totalTrials}] "
                f"Trial #{trial.number}{trialText} | "
                f"Best #{study.best_trial.number}{bestText}"
            )

    return studyCallback


def formatTrialMetrics(trial):
    attrs = trial.user_attrs
    validationLoss = metricValue(attrs, "bestValidationLoss")
    if validationLoss is None and trial.value is not None:
        validationLoss = float(trial.value)
    values = [
        ("val_loss", validationLoss, "{:.6f}"),
        ("val_mape", metricValue(attrs, "bestValidationMape"), "{:.2f}%"),
        ("train_loss", metricValue(attrs, "bestTrainingLoss"), "{:.6f}"),
        ("train_mape", metricValue(attrs, "bestTrainingMape"), "{:.2f}%"),
        ("val_rmse", metricValue(attrs, "bestValidationRmse"), "{:.4f}"),
        ("val_mae", metricValue(attrs, "bestValidationMae"), "{:.4f}"),
    ]
    text = [
        f"{name}={formatter.format(value)}"
        for name, value, formatter in values
        if value is not None
    ]
    return "" if not text else " " + " ".join(text)


def metricValue(attrs, name):
    value = attrs.get(name)
    if value is None:
        return None
    return float(value)


def runOptimization(
    study,
    objective,
    *,
    nTrials = 500,
    timeout = None,
    gcAfterTrial = True,
    callbacks = None,
):

    study.optimize(
        objective,
        n_trials=nTrials,
        timeout=timeout,
        gc_after_trial=gcAfterTrial,
        show_progress_bar=False,
        callbacks=list(callbacks) if callbacks else None,
    )
    return study
