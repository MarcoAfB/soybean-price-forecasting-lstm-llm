import gc
import logging

import optuna
import torch
from torch.optim import SGD, AdamW, RMSprop
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    StepLR,
)

from src.common.seed import setSeed

logger = logging.getLogger(__name__)


def buildOptimizer(
    model,
    params,
):

    name = params["optimizer"]
    lr = params["learning_rate"]
    wd = params["weight_decay"]

    if name == "AdamW":
        return AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "SGD":
        return SGD(
            model.parameters(),
            lr=lr,
            weight_decay=wd,
            momentum=0.9,
            nesterov=True,
        )
    if name == "RMSprop":
        return RMSprop(model.parameters(), lr=lr, weight_decay=wd)
    return AdamW(model.parameters(), lr=lr, weight_decay=wd)


def buildScheduler(
    optimizer,
    params,
    numEpochs,
):

    if not params.get("use_scheduler", False):
        return None

    name = params.get("scheduler")
    if name == "ReduceLROnPlateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    if name == "CosineAnnealing":
        return CosineAnnealingLR(optimizer, T_max=numEpochs)
    if name == "StepLR":
        return StepLR(optimizer, step_size=5, gamma=0.5)
    return None


defaultObjectiveConfig = {
    "numEpochs": 20,
    "patience": 3,
    "baseSeed": 42,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def makeObjective(
    searchSpace,
    modelFactory,
    trainer,
    dataLoaderFactory,
    scaler,
    config = None,
):

    cfg = {**defaultObjectiveConfig, **(config or {})}

    def objective(trial):

        seed = int(cfg["baseSeed"]) + trial.number
        setSeed(seed)

        logger.info(
            "Trial #%d started (seed=%d, space=%s)",
            trial.number,
            seed,
            searchSpace.name,
        )

        params = searchSpace.sample(trial)

        try:
            trainLoader, valLoader = dataLoaderFactory(params, str(cfg["device"]))
        except Exception as exc:
            logger.error(
                "Trial #%d - data preparation failed: %s",
                trial.number,
                exc,
            )
            return float("inf")

        try:
            model = modelFactory(params).to(str(cfg["device"]))
            numParameters = sum(p.numel() for p in model.parameters())
            logger.info(
                "Trial #%d - parameters: %s", trial.number, f"{numParameters:,}"
            )
        except Exception as exc:
            logger.error(
                "Trial #%d - model creation failed: %s",
                trial.number,
                exc,
            )
            return float("inf")

        optimizer = buildOptimizer(model, params)
        scheduler = buildScheduler(optimizer, params, int(cfg["numEpochs"]))

        try:
            bestValLoss, bestValMape = trainer(
                model,
                trainLoader,
                valLoader,
                optimizer,
                scheduler,
                int(cfg["numEpochs"]),
                int(cfg["patience"]),
                scaler,
                trialNumber=trial.number,
                numWarmupEpochs=params.get("warmup_epochs", 0),
                trial=trial,
            )

            trial.set_user_attr("bestValidationLoss", bestValLoss)
            trial.set_user_attr("bestValidationMape", bestValMape)

            return bestValLoss

        except optuna.TrialPruned:
            raise

        except Exception as exc:
            logger.error(
                "Trial #%d - training failed: %s",
                trial.number,
                exc,
                exc_info=True,
            )
            return float("inf")

        finally:
            try:
                del model, optimizer, scheduler, trainLoader, valLoader
            except NameError:
                pass
            gc.collect()
            if cfg["device"] == "cuda":
                torch.cuda.empty_cache()

    return objective
