import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def evaluateModel(
    model,
    dataLoader,
    scaler,
    splitName = "Test",
    *,
    device = "cpu",
    useAmp = False,
    verbose = True,
    outputFormat = "price",
):
    model.eval()

    allPredictions = []
    allTargets = []

    iterator = tqdm(dataLoader, desc=f"Evaluating {splitName}") if verbose else dataLoader

    with torch.no_grad():
        for batchX, batchY in iterator:
            batchX = batchX.to(device)
            batchY = batchY.to(device)

            if useAmp:
                with torch.amp.autocast(
                    device_type="cuda" if device == "cuda" else "cpu",
                    dtype=torch.float16,
                    enabled=(device == "cuda"),
                ):
                    predictions = model(batchX)
            else:
                predictions = model(batchX)

            predReal = scaler.inverse_transform(
                predictions.cpu().numpy()
            )
            targetReal = scaler.inverse_transform(
                batchY.cpu().numpy()
            )

            allPredictions.extend(predReal.flatten())
            allTargets.extend(targetReal.flatten())

    allPredictionsArr = np.array(allPredictions)
    allTargetsArr = np.array(allTargets)

    mse = mean_squared_error(allTargetsArr, allPredictionsArr)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(allTargetsArr, allPredictionsArr)
    r2 = r2_score(allTargetsArr, allPredictionsArr)
    mape = float(
        np.mean(
            np.abs(
                (allTargetsArr - allPredictionsArr)
                / (allTargetsArr + 1e-8)
            )
        )
        * 100
    )

    if verbose:
        print(f"\n--- {splitName} Results ---")
        print(f"MSE:  {mse:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"MAE:  {mae:.6f}")
        print(f"R²:   {r2:.6f}")
        print(f"MAPE: {mape:.2f}%")

    metrics = {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
    }
    if outputFormat == "price":
        metrics["predicoes"] = allPredictionsArr
        metrics["valores_reais"] = allTargetsArr
        return metrics
    if outputFormat == "features":
        metrics["predictions"] = allPredictionsArr
        metrics["realValues"] = allTargetsArr
        return metrics
    raise ValueError("output_format must be 'price' or 'features'.")


def evaluateEndToEndModel(
    model,
    dataLoader,
    scaler,
    *,
    device = "cuda",
):
    model.eval()
    useCuda = device == "cuda"
    allPredictions = []
    allTargets = []

    with torch.no_grad():
        for batchPrices, batchNews, batchTargets in dataLoader:
            batchPrices = batchPrices.to(device)
            batchTargets = batchTargets.to(device)

            with torch.amp.autocast(
                device_type="cuda" if useCuda else "cpu",
                dtype=torch.float16,
                enabled=useCuda,
            ):
                predictions = model(batchPrices, batchNews)

            predictionsReal = scaler.inverse_transform(
                predictions.cpu().numpy()
            )
            targetsReal = scaler.inverse_transform(batchTargets.cpu().numpy())
            allPredictions.extend(predictionsReal.flatten())
            allTargets.extend(targetsReal.flatten())

    predictionsArray = np.array(allPredictions)
    targetsArray = np.array(allTargets)
    mse = mean_squared_error(targetsArray, predictionsArray)

    return {
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": mean_absolute_error(targetsArray, predictionsArray),
        "r2": r2_score(targetsArray, predictionsArray),
        "mape": np.mean(
            np.abs(
                (targetsArray - predictionsArray)
                / (targetsArray + 1e-8)
            )
        )
        * 100,
        "predicoes": predictionsArray,
        "valores_reais": targetsArray,
    }
