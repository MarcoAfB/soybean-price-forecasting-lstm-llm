import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from .schedulers import WarmupScheduler


regressionMetricKeys = ("mse", "rmse", "mae", "mape", "r2")


class RegressionMetricAccumulator:

    def __init__(self):
        self.count = 0
        self.squaredError = 0.0
        self.absoluteError = 0.0
        self.absolutePercentageError = 0.0
        self.targetSum = 0.0
        self.targetSquaredSum = 0.0

    def update(
        self,
        predictions,
        targets,
        scaler,
    ):
        predReal = scaler.inverse_transform(
            predictions.detach().float().cpu().numpy()
        ).reshape(-1)
        targetReal = scaler.inverse_transform(
            targets.detach().float().cpu().numpy()
        ).reshape(-1)
        errors = targetReal - predReal
        self.count += int(targetReal.size)
        self.squaredError += float(np.sum(errors**2))
        self.absoluteError += float(np.sum(np.abs(errors)))
        self.absolutePercentageError += float(
            np.sum(np.abs(errors / (targetReal + 1e-8)))
        )
        self.targetSum += float(np.sum(targetReal))
        self.targetSquaredSum += float(np.sum(targetReal**2))

    def asDict(self):
        if self.count == 0:
            return {key: 0.0 for key in regressionMetricKeys}

        mse = self.squaredError / self.count
        targetVariation = (
            self.targetSquaredSum - (self.targetSum**2 / self.count)
        )
        if targetVariation <= 1e-12:
            r2 = 1.0 if self.squaredError <= 1e-12 else 0.0
        else:
            r2 = 1.0 - (self.squaredError / targetVariation)
        return {
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
            "mae": float(self.absoluteError / self.count),
            "mape": float((self.absolutePercentageError / self.count) * 100),
            "r2": float(r2),
        }


def newMetricHistory(lossKey):
    history = {lossKey: []}
    history.update({key: [] for key in regressionMetricKeys})
    return history


def appendEpochMetrics(
    history,
    lossKey,
    loss,
    metrics,
):
    history[lossKey].append(float(loss))
    for key in regressionMetricKeys:
        history[key].append(float(metrics[key]))


def setTrialMetricAttrs(
    trial,
    values,
):
    if trial is None:
        return
    for key, value in values.items():
        trial.set_user_attr(key, value)


def computeMape(
    predictions,
    targets,
    scaler,
):
    accumulator = RegressionMetricAccumulator()
    accumulator.update(predictions, targets, scaler)
    return accumulator.asDict()["mape"]


def trainForecastingModel(
    model,
    trainLoader,
    validationLoader,
    optimizer,
    scheduler,
    numEpochs,
    patience,
    scaler,
    *,
    numWarmupEpochs = 0,
    gradientClipNorm = 1.0,
    trial = None,
    device = "cpu",
    verbose = True,
    outputFormat = "price",
):
    criterion = nn.MSELoss()

    warmupScheduler = None
    if numWarmupEpochs > 0:
        warmupScheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=numWarmupEpochs,
        )

    trainHistory = newMetricHistory("loss")
    validationHistory = newMetricHistory("loss")
    lrHistory = []

    bestValidationLoss = float("inf")
    bestValidationMape = float("inf")
    bestValidationMetrics = {key: float("inf") for key in regressionMetricKeys}
    bestTrainingLoss = float("inf")
    bestTrainingMetrics = {key: float("inf") for key in regressionMetricKeys}
    bestState = None
    patienceCounter = 0
    bestEpoch = 0

    for epoch in range(numEpochs):
        model.train()
        trainLoss = 0.0
        trainMetrics = RegressionMetricAccumulator()
        numBatches = 0

        for batchX, batchY in trainLoader:
            batchX = batchX.to(device)
            batchY = batchY.to(device)

            optimizer.zero_grad()
            predictions = model(batchX)
            loss = criterion(predictions, batchY)

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=gradientClipNorm
                )
                optimizer.step()

                trainLoss += loss.item()
                trainMetrics.update(predictions, batchY, scaler)
                numBatches += 1

        avgTrainLoss = trainLoss / max(numBatches, 1)
        avgTrainMetrics = trainMetrics.asDict()
        avgTrainMape = avgTrainMetrics["mape"]
        appendEpochMetrics(
            trainHistory,
            "loss",
            avgTrainLoss,
            avgTrainMetrics,
        )

        model.eval()
        valLoss = 0.0
        validationMetrics = RegressionMetricAccumulator()
        valBatches = 0

        with torch.no_grad():
            for batchX, batchY in validationLoader:
                batchX = batchX.to(device)
                batchY = batchY.to(device)

                predictions = model(batchX)
                loss = criterion(predictions, batchY)

                if torch.isfinite(loss):
                    valLoss += loss.item()
                    validationMetrics.update(predictions, batchY, scaler)
                    valBatches += 1

        avgValLoss = valLoss / max(valBatches, 1)
        avgValMetrics = validationMetrics.asDict()
        avgValMape = avgValMetrics["mape"]
        appendEpochMetrics(
            validationHistory,
            "loss",
            avgValLoss,
            avgValMetrics,
        )

        if warmupScheduler is not None and epoch < numWarmupEpochs:
            warmupScheduler.step()
        elif scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(avgValLoss)
            else:
                scheduler.step()

        currentLr = optimizer.param_groups[0]["lr"]
        lrHistory.append(currentLr)

        marker = ""
        if avgValLoss < bestValidationLoss:
            marker = " ★ BEST"
            bestValidationLoss = avgValLoss
            bestValidationMape = avgValMape
            bestValidationMetrics = dict(avgValMetrics)
            bestTrainingLoss = avgTrainLoss
            bestTrainingMetrics = dict(avgTrainMetrics)
            bestEpoch = epoch + 1
            patienceCounter = 0
            bestState = {
                key: value.cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            patienceCounter += 1

        if verbose:
            print(
                f"Epoch {epoch + 1:3d}/{numEpochs} | "
                f"Train loss={avgTrainLoss:.6f} "
                f"mape={avgTrainMape:.2f}% "
                f"rmse={avgTrainMetrics['rmse']:.4f} "
                f"mae={avgTrainMetrics['mae']:.4f} | "
                f"Val loss={avgValLoss:.6f} "
                f"mape={avgValMape:.2f}% "
                f"rmse={avgValMetrics['rmse']:.4f} "
                f"mae={avgValMetrics['mae']:.4f} | "
                f"Best: {bestValidationLoss:.6f} | "
                f"LR: {currentLr:.2e} | "
                f"Pat: {patienceCounter}/{patience}{marker}"
            )

        if trial is not None:
            trial.report(avgValLoss, epoch)
            if trial.should_prune():
                if bestState is not None:
                    model.load_state_dict(bestState)
                import optuna

                raise optuna.TrialPruned()

        if patienceCounter >= patience:
            if verbose:
                print(
                    f"Early stopping at epoch {epoch + 1} "
                    f"(patience {patience} exhausted)"
                )
            break

        if epoch % 5 == 0 and device == "cuda":
            torch.cuda.empty_cache()

    if bestState is not None:
        model.load_state_dict(bestState)
        if verbose:
            print(f"\nModel restored to epoch {bestEpoch} (best validation)")

    setTrialMetricAttrs(
        trial,
        {
            "bestEpoch": bestEpoch,
            "bestTrainingLoss": bestTrainingLoss,
            "bestTrainingMape": bestTrainingMetrics["mape"],
            "bestTrainingMae": bestTrainingMetrics["mae"],
            "bestTrainingRmse": bestTrainingMetrics["rmse"],
            "bestTrainingR2": bestTrainingMetrics["r2"],
            "bestValidationLoss": bestValidationLoss,
            "bestValidationMape": bestValidationMape,
            "bestValidationMae": bestValidationMetrics["mae"],
            "bestValidationRmse": bestValidationMetrics["rmse"],
            "bestValidationR2": bestValidationMetrics["r2"],
        },
    )

    if outputFormat == "price":
        return {
            "melhorPerdaTreino": bestTrainingLoss,
            "melhorMapeTreino": bestTrainingMetrics["mape"],
            "melhorMaeTreino": bestTrainingMetrics["mae"],
            "melhorRmseTreino": bestTrainingMetrics["rmse"],
            "melhorR2Treino": bestTrainingMetrics["r2"],
            "melhorPerdaValidacao": bestValidationLoss,
            "melhorMapeValidacao": bestValidationMape,
            "melhorMaeValidacao": bestValidationMetrics["mae"],
            "melhorRmseValidacao": bestValidationMetrics["rmse"],
            "melhorR2Validacao": bestValidationMetrics["r2"],
            "melhorEpoca": bestEpoch,
            "historicoTreino": trainHistory,
            "historicoValidacao": validationHistory,
            "historicoTaxaAprendizado": lrHistory,
        }
    if outputFormat == "features":
        return {
            "bestTrainingLoss": bestTrainingLoss,
            "bestTrainingMape": bestTrainingMetrics["mape"],
            "bestTrainingMae": bestTrainingMetrics["mae"],
            "bestTrainingRmse": bestTrainingMetrics["rmse"],
            "bestTrainingR2": bestTrainingMetrics["r2"],
            "bestValidationLoss": bestValidationLoss,
            "bestValidationMape": bestValidationMape,
            "bestValidationMae": bestValidationMetrics["mae"],
            "bestValidationRmse": bestValidationMetrics["rmse"],
            "bestValidationR2": bestValidationMetrics["r2"],
            "bestEpoch": bestEpoch,
            "trainHistory": trainHistory,
            "validationHistory": validationHistory,
            "learningRateHistory": lrHistory,
        }
    raise ValueError("output_format must be 'price' or 'features'.")


def trainForecastingModelAmp(
    model,
    trainLoader,
    validationLoader,
    optimizer,
    scheduler,
    numEpochs,
    patience,
    scaler,
    *,
    trialNumber = 0,
    numWarmupEpochs = 0,
    gradientClipNorm = 1.0,
    trial = None,
    device = "cuda",
    verbose = True,
):
    criterion = nn.MSELoss()
    useCuda = device == "cuda"
    ampScaler = torch.amp.GradScaler("cuda", enabled=useCuda)

    warmupScheduler = None
    if numWarmupEpochs > 0:
        warmupScheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=numWarmupEpochs,
        )

    bestValidationLoss = float("inf")
    bestValidationMape = float("inf")
    bestValidationMetrics = {key: float("inf") for key in regressionMetricKeys}
    bestTrainingLoss = float("inf")
    bestTrainingMetrics = {key: float("inf") for key in regressionMetricKeys}
    bestEpoch = 0
    bestState = None
    patienceCounter = 0

    for epoch in range(numEpochs):
        model.train()
        trainLoss = 0.0
        trainMetrics = RegressionMetricAccumulator()
        numBatches = 0

        for batchX, batchY in trainLoader:
            batchX = batchX.to(device)
            batchY = batchY.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda" if useCuda else "cpu",
                dtype=torch.float16,
                enabled=useCuda,
            ):
                predictions = model(batchX)
                loss = criterion(predictions, batchY)

            if torch.isfinite(loss):
                if useCuda:
                    ampScaler.scale(loss).backward()
                    ampScaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=gradientClipNorm
                    )
                    ampScaler.step(optimizer)
                    ampScaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=gradientClipNorm
                    )
                    optimizer.step()

                trainLoss += loss.item()
                trainMetrics.update(predictions, batchY, scaler)
                numBatches += 1

        avgTrainLoss = trainLoss / max(numBatches, 1)
        avgTrainMetrics = trainMetrics.asDict()
        avgTrainMape = avgTrainMetrics["mape"]

        model.eval()
        valLoss = 0.0
        validationMetrics = RegressionMetricAccumulator()
        valBatches = 0

        with torch.no_grad():
            for batchX, batchY in validationLoader:
                batchX = batchX.to(device)
                batchY = batchY.to(device)

                with torch.amp.autocast(
                    device_type="cuda" if useCuda else "cpu",
                    dtype=torch.float16,
                    enabled=useCuda,
                ):
                    predictions = model(batchX)
                    loss = criterion(predictions, batchY)

                if torch.isfinite(loss):
                    valLoss += loss.item()
                    validationMetrics.update(predictions, batchY, scaler)
                    valBatches += 1

        avgValLoss = valLoss / max(valBatches, 1)
        avgValMetrics = validationMetrics.asDict()
        avgValMape = avgValMetrics["mape"]

        if warmupScheduler is not None and epoch < numWarmupEpochs:
            warmupScheduler.step()
        elif scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(avgValLoss)
            else:
                scheduler.step()

        marker = ""
        if avgValLoss < bestValidationLoss:
            marker = " ★ BEST"
            bestValidationLoss = avgValLoss
            bestValidationMape = avgValMape
            bestValidationMetrics = dict(avgValMetrics)
            bestTrainingLoss = avgTrainLoss
            bestTrainingMetrics = dict(avgTrainMetrics)
            bestEpoch = epoch + 1
            patienceCounter = 0
            bestState = {
                key: value.cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            patienceCounter += 1

        if verbose:
            print(
                f"Epoch {epoch + 1:3d}/{numEpochs} | "
                f"Train loss={avgTrainLoss:.6f} "
                f"mape={avgTrainMape:.2f}% "
                f"rmse={avgTrainMetrics['rmse']:.4f} "
                f"mae={avgTrainMetrics['mae']:.4f} | "
                f"Val loss={avgValLoss:.6f} "
                f"mape={avgValMape:.2f}% "
                f"rmse={avgValMetrics['rmse']:.4f} "
                f"mae={avgValMetrics['mae']:.4f} | "
                f"Best: {bestValidationLoss:.6f} | "
                f"Pat: {patienceCounter}/{patience}{marker}"
            )

        if trial is not None:
            trial.report(avgValLoss, epoch)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned()

        if patienceCounter >= patience:
            if verbose:
                print(
                    f"Early stopping at epoch {epoch + 1} "
                    f"(patience {patience} exhausted)"
                )
            break

        if epoch % 5 == 0 and useCuda:
            torch.cuda.empty_cache()

    if bestState is not None:
        model.load_state_dict(bestState)
    setTrialMetricAttrs(
        trial,
        {
            "bestEpoch": bestEpoch,
            "bestTrainingLoss": bestTrainingLoss,
            "bestTrainingMape": bestTrainingMetrics["mape"],
            "bestTrainingMae": bestTrainingMetrics["mae"],
            "bestTrainingRmse": bestTrainingMetrics["rmse"],
            "bestTrainingR2": bestTrainingMetrics["r2"],
            "bestValidationLoss": bestValidationLoss,
            "bestValidationMape": bestValidationMape,
            "bestValidationMae": bestValidationMetrics["mae"],
            "bestValidationRmse": bestValidationMetrics["rmse"],
            "bestValidationR2": bestValidationMetrics["r2"],
        },
    )
    return bestValidationLoss, bestValidationMape


def trainEndToEndModel(
    model,
    trainLoader,
    validationLoader,
    optimizer,
    scheduler,
    numEpochs,
    patience,
    scaler,
    *,
    useWarmup = False,
    gradientClipNorm = 1.0,
    checkpointPath = None,
    device = "cuda",
    verbose = True,
):
    criterion = nn.MSELoss()
    useCuda = device == "cuda"
    ampScaler = torch.amp.GradScaler("cuda", enabled=useCuda)

    trainHistory = newMetricHistory("perda")
    validationHistory = newMetricHistory("perda")
    lrHistory = []

    bestValidationLoss = float("inf")
    bestValidationMape = float("inf")
    bestValidationMetrics = {key: float("inf") for key in regressionMetricKeys}
    bestTrainingLoss = float("inf")
    bestTrainingMetrics = {key: float("inf") for key in regressionMetricKeys}
    bestState = None
    patienceCounter = 0
    bestEpoch = 0

    for epoch in range(numEpochs):
        model.train()
        trainLoss = 0.0
        trainMetrics = RegressionMetricAccumulator()
        trainBatches = 0

        trainIterator = tqdm(trainLoader, leave=False, disable=not verbose)
        for batchPrices, batchNews, batchTargets in trainIterator:
            batchPrices = batchPrices.to(device)
            batchTargets = batchTargets.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda" if useCuda else "cpu",
                dtype=torch.float16,
                enabled=useCuda,
            ):
                predictions = model(batchPrices, batchNews)
                loss = criterion(predictions, batchTargets)

            if torch.isfinite(loss):
                trainableParameters = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]
                if useCuda:
                    ampScaler.scale(loss).backward()
                    ampScaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        trainableParameters,
                        max_norm=gradientClipNorm,
                    )
                    ampScaler.step(optimizer)
                    ampScaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        trainableParameters,
                        max_norm=gradientClipNorm,
                    )
                    optimizer.step()

                if useWarmup and isinstance(scheduler, WarmupScheduler):
                    scheduler.step()

                trainLoss += loss.item()
                trainMetrics.update(predictions, batchTargets, scaler)
                trainBatches += 1
                trainIterator.set_postfix({"loss": f"{loss.item():.6f}"})

            if trainBatches % 10 == 0 and useCuda:
                torch.cuda.empty_cache()

        avgTrainLoss = trainLoss / max(trainBatches, 1)
        avgTrainMetrics = trainMetrics.asDict()
        avgTrainMape = avgTrainMetrics["mape"]
        appendEpochMetrics(
            trainHistory,
            "perda",
            avgTrainLoss,
            avgTrainMetrics,
        )

        model.eval()
        validationLoss = 0.0
        validationMetrics = RegressionMetricAccumulator()
        validationBatches = 0

        with torch.no_grad():
            for batchPrices, batchNews, batchTargets in validationLoader:
                batchPrices = batchPrices.to(device)
                batchTargets = batchTargets.to(device)

                with torch.amp.autocast(
                    device_type="cuda" if useCuda else "cpu",
                    dtype=torch.float16,
                    enabled=useCuda,
                ):
                    predictions = model(batchPrices, batchNews)
                    loss = criterion(predictions, batchTargets)

                if torch.isfinite(loss):
                    validationLoss += loss.item()
                    validationMetrics.update(predictions, batchTargets, scaler)
                    validationBatches += 1

        avgValidationLoss = validationLoss / max(validationBatches, 1)
        avgValidationMetrics = validationMetrics.asDict()
        avgValidationMape = avgValidationMetrics["mape"]
        appendEpochMetrics(
            validationHistory,
            "perda",
            avgValidationLoss,
            avgValidationMetrics,
        )

        if not useWarmup and scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(avgValidationLoss)
            else:
                scheduler.step()

        currentLr = optimizer.param_groups[0]["lr"]
        lrHistory.append(currentLr)

        marker = ""
        if avgValidationLoss < bestValidationLoss:
            marker = "BEST"
            bestValidationLoss = avgValidationLoss
            bestValidationMape = avgValidationMape
            bestValidationMetrics = dict(avgValidationMetrics)
            bestTrainingLoss = avgTrainLoss
            bestTrainingMetrics = dict(avgTrainMetrics)
            bestEpoch = epoch + 1
            patienceCounter = 0
            bestState = {
                key: value.cpu().clone()
                for key, value in model.state_dict().items()
            }

            if checkpointPath is not None:
                torch.save(
                    {
                        "modelo_state_dict": bestState,
                        "otimizador_state_dict": optimizer.state_dict(),
                        "epoca": bestEpoch,
                        "melhorPerdaTreino": bestTrainingLoss,
                        "melhorMapeTreino": bestTrainingMetrics["mape"],
                        "melhorMaeTreino": bestTrainingMetrics["mae"],
                        "melhorRmseTreino": bestTrainingMetrics["rmse"],
                        "melhorR2Treino": bestTrainingMetrics["r2"],
                        "melhorPerdaValidacao": bestValidationLoss,
                        "melhorMapeValidacao": bestValidationMape,
                        "melhorMaeValidacao": bestValidationMetrics["mae"],
                        "melhorRmseValidacao": bestValidationMetrics["rmse"],
                        "melhorR2Validacao": bestValidationMetrics["r2"],
                        "historicoTreino": trainHistory,
                        "historicoValidacao": validationHistory,
                        "historicoTaxaAprendizado": lrHistory,
                    },
                    checkpointPath,
                )
        else:
            patienceCounter += 1

        if verbose:
            print(
                f"Epoch {epoch + 1:2d}/{numEpochs} | "
                f"Train loss={avgTrainLoss:.6f} "
                f"mape={avgTrainMape:.2f}% "
                f"rmse={avgTrainMetrics['rmse']:.4f} "
                f"mae={avgTrainMetrics['mae']:.4f} | "
                f"Val loss={avgValidationLoss:.6f} "
                f"mape={avgValidationMape:.2f}% "
                f"rmse={avgValidationMetrics['rmse']:.4f} "
                f"mae={avgValidationMetrics['mae']:.4f} | "
                f"Best: {bestValidationLoss:.6f} | "
                f"LR: {currentLr:.2e} | "
                f"Pat: {patienceCounter}/{patience} {marker}"
            )

        if patienceCounter >= patience:
            if verbose:
                print(
                    f"Early stopping: patience exhausted at epoch "
                    f"{epoch + 1}"
                )
            break

        if (epoch + 1) % 3 == 0:
            import gc

            gc.collect()
            if useCuda:
                torch.cuda.empty_cache()

    if bestState is not None:
        model.load_state_dict(bestState)
        if verbose:
            print(f"Model restored to epoch {bestEpoch} (best validation)")

    return {
        "melhorPerdaTreino": bestTrainingLoss,
        "melhorMapeTreino": bestTrainingMetrics["mape"],
        "melhorMaeTreino": bestTrainingMetrics["mae"],
        "melhorRmseTreino": bestTrainingMetrics["rmse"],
        "melhorR2Treino": bestTrainingMetrics["r2"],
        "melhorPerdaValidacao": bestValidationLoss,
        "melhorMapeValidacao": bestValidationMape,
        "melhorMaeValidacao": bestValidationMetrics["mae"],
        "melhorRmseValidacao": bestValidationMetrics["rmse"],
        "melhorR2Validacao": bestValidationMetrics["r2"],
        "melhorEpoca": bestEpoch,
        "historicoTreino": trainHistory,
        "historicoValidacao": validationHistory,
        "historicoTaxaAprendizado": lrHistory,
    }
