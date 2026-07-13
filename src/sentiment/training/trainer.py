from collections.abc import Mapping
import gc

import numpy as np
import optuna
import torch
from sklearn.metrics import accuracy_score
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm


def trainTanhSentimentModel(
    model,
    tokenizer,
    trainLoader,
    validationLoader,
    optimizer,
    scheduler,
    numEpochs,
    patience,
    *,
    useAmp = False,
    maxLength = 512,
    gradientClipNorm = 1.0,
    minimumRelativeDelta = 0.001,
    device = "cpu",
    verbose = True,
    trial = None,
    clearCudaCache = True,
):
    criterion = nn.MSELoss()
    useCuda = device == "cuda"
    ampScaler = torch.amp.GradScaler(
        "cuda",
        enabled=(useCuda and useAmp),
    )

    trainHistory = {
        "loss": [],
        "mae": [],
        "accuracy": [],
    }
    validationHistory = {
        "loss": [],
        "mae": [],
        "accuracy": [],
    }
    learningRateHistory = []

    bestValidationLoss = float("inf")
    bestValidationMae = float("inf")
    bestState = None
    patienceCounter = 0
    bestEpoch = 0

    for epoch in range(numEpochs):
        model.train()
        trainLoss = 0.0
        trainMae = 0.0
        trainBatches = 0
        trainPredictions = []
        trainLabels = []

        trainIterator = tqdm(
            trainLoader,
            desc=f"Epoch {epoch + 1}/{numEpochs} [Train]",
            disable=not verbose,
        )
        for texts, labels in trainIterator:
            labels = labels.to(device, non_blocking=True)
            encoded = encodeBatch(tokenizer, texts, maxLength, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda" if useCuda else "cpu",
                dtype=torch.float16,
                enabled=(useCuda and useAmp),
            ):
                predictions = callModel(model, encoded)
                loss = criterion(predictions, labels)

            if torch.isfinite(loss):
                optimizerStep(
                    loss,
                    model,
                    optimizer,
                    ampScaler,
                    useCuda and useAmp,
                    gradientClipNorm,
                )
                trainLoss += loss.item()
                trainMae += torch.abs(predictions - labels).mean().item()
                trainBatches += 1
                trainPredictions.extend(
                    predictions.detach().cpu().numpy().flatten()
                )
                trainLabels.extend(labels.cpu().numpy().flatten())
                trainIterator.set_postfix({"loss": f"{loss.item():.4f}"})

        avgTrainLoss = trainLoss / max(trainBatches, 1)
        avgTrainMae = trainMae / max(trainBatches, 1)
        trainAccuracy = thresholdAccuracy(trainLabels, trainPredictions)
        trainHistory["loss"].append(avgTrainLoss)
        trainHistory["mae"].append(avgTrainMae)
        trainHistory["accuracy"].append(trainAccuracy)

        model.eval()
        validationLoss = 0.0
        validationMae = 0.0
        validationBatches = 0
        validationPredictions = []
        validationLabels = []

        validationIterator = tqdm(
            validationLoader,
            desc=f"Epoch {epoch + 1}/{numEpochs} [Validation]",
            disable=not verbose,
        )
        with torch.no_grad():
            for texts, labels in validationIterator:
                labels = labels.to(device, non_blocking=True)
                encoded = encodeBatch(tokenizer, texts, maxLength, device)
                with torch.amp.autocast(
                    device_type="cuda" if useCuda else "cpu",
                    dtype=torch.float16,
                    enabled=(useCuda and useAmp),
                ):
                    predictions = callModel(model, encoded)
                    loss = criterion(predictions, labels)

                if torch.isfinite(loss):
                    validationLoss += loss.item()
                    validationMae += torch.abs(
                        predictions - labels
                    ).mean().item()
                    validationBatches += 1
                    validationPredictions.extend(
                        predictions.cpu().numpy().flatten()
                    )
                    validationLabels.extend(labels.cpu().numpy().flatten())
                    validationIterator.set_postfix(
                        {"loss": f"{loss.item():.4f}"}
                    )

        avgValidationLoss = validationLoss / max(validationBatches, 1)
        avgValidationMae = validationMae / max(validationBatches, 1)
        validationAccuracy = thresholdAccuracy(
            validationLabels,
            validationPredictions,
        )
        validationHistory["loss"].append(avgValidationLoss)
        validationHistory["mae"].append(avgValidationMae)
        validationHistory["accuracy"].append(validationAccuracy)

        stepScheduler(scheduler, avgValidationLoss)
        currentLr = optimizer.param_groups[0]["lr"]
        learningRateHistory.append(currentLr)

        relativeImprovement = 0.0
        if bestValidationLoss != float("inf"):
            relativeImprovement = (
                bestValidationLoss - avgValidationLoss
            ) / bestValidationLoss

        if avgValidationLoss < bestValidationLoss and (
            bestValidationLoss == float("inf")
            or relativeImprovement >= minimumRelativeDelta
        ):
            bestValidationLoss = avgValidationLoss
            bestValidationMae = avgValidationMae
            bestEpoch = epoch + 1
            patienceCounter = 0
            bestState = copyState(model)
        else:
            patienceCounter += 1

        if verbose:
            print(
                f"Epoch {epoch + 1:3d}/{numEpochs} | "
                f"Train: {avgTrainLoss:.4f} ({trainAccuracy:.4f}) | "
                f"Val: {avgValidationLoss:.4f} "
                f"({validationAccuracy:.4f}) | "
                f"Pat: {patienceCounter}/{patience}"
            )

        if trial is not None:
            trial.report(avgValidationLoss, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if patienceCounter >= patience:
            break

        if clearCudaCache and epoch % 3 == 0:
            gc.collect()
            if useCuda:
                torch.cuda.empty_cache()

    if bestState is not None:
        model.load_state_dict(bestState)

    return {
        "bestValidationLoss": bestValidationLoss,
        "bestValidationMae": bestValidationMae,
        "bestEpoch": bestEpoch,
        "trainHistory": trainHistory,
        "validationHistory": validationHistory,
        "learningRateHistory": learningRateHistory,
    }


def trainProbabilisticSentimentModel(
    model,
    tokenizer,
    trainLoader,
    validationLoader,
    optimizer,
    scheduler,
    numEpochs,
    patience,
    *,
    useAmp = False,
    maxLength = 512,
    gradientClipNorm = 1.0,
    device = "cpu",
    verbose = True,
    trial = None,
    clearCudaCache = True,
):
    criterion = nn.CrossEntropyLoss()
    useCuda = device == "cuda"
    ampScaler = torch.amp.GradScaler(
        "cuda",
        enabled=(useCuda and useAmp),
    )
    trainHistory = {"loss": [], "accuracy": []}
    validationHistory = {
        "loss": [],
        "accuracy": [],
    }
    learningRateHistory = []

    bestValidationLoss = float("inf")
    bestValidationAccuracy = 0.0
    bestState = None
    patienceCounter = 0
    bestEpoch = 0

    for epoch in range(numEpochs):
        model.train()
        trainLoss = 0.0
        trainCorrect = 0
        trainTotal = 0
        trainBatches = 0

        trainIterator = tqdm(trainLoader, leave=False, disable=not verbose)
        for texts, labels in trainIterator:
            labels = labels.to(device, non_blocking=True)
            encoded = encodeBatch(tokenizer, texts, maxLength, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type="cuda" if useCuda else "cpu",
                dtype=torch.float16,
                enabled=(useCuda and useAmp),
            ):
                logits = callModel(model, encoded)
                loss = criterion(logits, labels)

            if torch.isfinite(loss):
                optimizerStep(
                    loss,
                    model,
                    optimizer,
                    ampScaler,
                    useCuda and useAmp,
                    gradientClipNorm,
                )
                trainLoss += loss.item()
                predictions = torch.argmax(logits, dim=-1)
                trainCorrect += (predictions == labels).sum().item()
                trainTotal += labels.size(0)
                trainBatches += 1
                trainIterator.set_postfix({"loss": f"{loss.item():.4f}"})

            if clearCudaCache and trainBatches % 100 == 0 and useCuda:
                torch.cuda.empty_cache()

        avgTrainLoss = trainLoss / max(trainBatches, 1)
        trainAccuracy = trainCorrect / max(trainTotal, 1)
        trainHistory["loss"].append(avgTrainLoss)
        trainHistory["accuracy"].append(trainAccuracy)

        model.eval()
        validationLoss = 0.0
        validationCorrect = 0
        validationTotal = 0
        validationBatches = 0

        with torch.no_grad():
            for texts, labels in validationLoader:
                labels = labels.to(device, non_blocking=True)
                encoded = encodeBatch(tokenizer, texts, maxLength, device)
                with torch.amp.autocast(
                    device_type="cuda" if useCuda else "cpu",
                    dtype=torch.float16,
                    enabled=(useCuda and useAmp),
                ):
                    logits = callModel(model, encoded)
                    loss = criterion(logits, labels)

                if torch.isfinite(loss):
                    validationLoss += loss.item()
                    predictions = torch.argmax(logits, dim=-1)
                    validationCorrect += (predictions == labels).sum().item()
                    validationTotal += labels.size(0)
                    validationBatches += 1

        avgValidationLoss = validationLoss / max(validationBatches, 1)
        validationAccuracy = validationCorrect / max(validationTotal, 1)
        validationHistory["loss"].append(avgValidationLoss)
        validationHistory["accuracy"].append(validationAccuracy)

        stepScheduler(scheduler, avgValidationLoss)
        currentLr = optimizer.param_groups[0]["lr"]
        learningRateHistory.append(currentLr)

        if avgValidationLoss < bestValidationLoss:
            bestValidationLoss = avgValidationLoss
            bestValidationAccuracy = validationAccuracy
            bestEpoch = epoch + 1
            patienceCounter = 0
            bestState = copyState(model)
        else:
            patienceCounter += 1

        if verbose:
            print(
                f"Epoch {epoch + 1:2d}/{numEpochs} | "
                f"Train: {avgTrainLoss:.4f} ({trainAccuracy:.4f}) | "
                f"Val: {avgValidationLoss:.4f} "
                f"({validationAccuracy:.4f}) | "
                f"Pat: {patienceCounter}/{patience}"
            )

        if trial is not None:
            trial.report(avgValidationLoss, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if patienceCounter >= patience:
            break

        if clearCudaCache and (epoch + 1) % 5 == 0:
            gc.collect()
            if useCuda:
                torch.cuda.empty_cache()

    if bestState is not None:
        model.load_state_dict(bestState)

    return {
        "bestValidationLoss": bestValidationLoss,
        "bestValidationAccuracy": bestValidationAccuracy,
        "bestEpoch": bestEpoch,
        "trainHistory": trainHistory,
        "validationHistory": validationHistory,
        "learningRateHistory": learningRateHistory,
    }


def evaluateTanhSentimentModel(
    model,
    tokenizer,
    dataLoader,
    *,
    useAmp = False,
    maxLength = 512,
    device = "cpu",
    verbose = True,
):
    model.eval()
    criterion = nn.MSELoss()
    useCuda = device == "cuda"
    predictionsAll = []
    labelsAll = []
    totalLoss = 0.0
    totalMae = 0.0
    batches = 0

    iterator = tqdm(dataLoader, disable=not verbose)
    with torch.no_grad():
        for texts, labels in iterator:
            labels = labels.to(device, non_blocking=True)
            encoded = encodeBatch(tokenizer, texts, maxLength, device)
            with torch.amp.autocast(
                device_type="cuda" if useCuda else "cpu",
                dtype=torch.float16,
                enabled=(useCuda and useAmp),
            ):
                predictions = callModel(model, encoded)
                loss = criterion(predictions, labels)

            if torch.isfinite(loss):
                totalLoss += loss.item()
                totalMae += torch.abs(predictions - labels).mean().item()
                batches += 1
            predictionsAll.extend(predictions.cpu().numpy().flatten())
            labelsAll.extend(labels.cpu().numpy().flatten())

    predictionsArray = np.array(predictionsAll)
    labelsArray = np.array(labelsAll)
    classPredictions = thresholdClasses(predictionsArray)
    classLabels = thresholdClasses(labelsArray)
    mse = totalLoss / max(batches, 1)

    return {
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": totalMae / max(batches, 1),
        "accuracy": accuracy_score(classLabels, classPredictions),
        "continuous_predictions": predictionsArray,
        "continuous_labels": labelsArray,
        "class_predictions": classPredictions,
        "class_labels": classLabels,
    }


def evaluateProbabilisticSentimentModel(
    model,
    tokenizer,
    dataLoader,
    *,
    useAmp = False,
    maxLength = 512,
    device = "cpu",
    verbose = True,
):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    useCuda = device == "cuda"
    totalLoss = 0.0
    totalCorrect = 0
    totalSamples = 0
    batches = 0

    iterator = tqdm(dataLoader, disable=not verbose)
    with torch.no_grad():
        for texts, labels in iterator:
            labels = labels.to(device, non_blocking=True)
            encoded = encodeBatch(tokenizer, texts, maxLength, device)
            with torch.amp.autocast(
                device_type="cuda" if useCuda else "cpu",
                dtype=torch.float16,
                enabled=(useCuda and useAmp),
            ):
                logits = callModel(model, encoded)
                loss = criterion(logits, labels)

            if torch.isfinite(loss):
                totalLoss += loss.item()
                predictions = torch.argmax(logits, dim=-1)
                totalCorrect += (predictions == labels).sum().item()
                totalSamples += labels.size(0)
                batches += 1

    return {
        "loss": totalLoss / max(batches, 1),
        "accuracy": totalCorrect / max(totalSamples, 1),
    }


def encodeBatch(
    tokenizer,
    texts,
    maxLength,
    device,
):
    if isinstance(texts, Mapping):
        return {
            key: value.to(device, non_blocking=True)
            for key, value in texts.items()
        }
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=maxLength,
    ).to(device)


def callModel(model, encoded):
    try:
        return model(
            inputIds=encoded["input_ids"],
            attentionMask=encoded["attention_mask"],
        )
    except TypeError:
        return model(**encoded)


def optimizerStep(
    loss,
    model,
    optimizer,
    scaler,
    useAmp,
    gradientClipNorm,
):
    if useAmp:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradientClipNorm,
        )
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradientClipNorm,
        )
        optimizer.step()


def stepScheduler(scheduler, validationLoss):
    if scheduler is None:
        return
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(validationLoss)
    else:
        scheduler.step()


def copyState(model):
    return {
        key: value.cpu().clone()
        for key, value in model.state_dict().items()
    }


def thresholdClasses(values):
    return np.where(values < -0.33, -1, np.where(values > 0.33, 1, 0))


def thresholdAccuracy(labels, predictions):
    labelClasses = thresholdClasses(np.array(labels))
    predictionClasses = thresholdClasses(np.array(predictions))
    return float(accuracy_score(labelClasses, predictionClasses))
