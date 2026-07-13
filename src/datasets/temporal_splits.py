import pandas as pd


def TemporalDataFrames(
    train,
    validation,
    test,
):

    return dict(train=train, validation=validation, test=test)


def splitTrainValidationTestTail(
    dataframe,
    validationSize,
    testSize,
):

    if validationSize < 0 or testSize < 0:
        raise ValueError("validation_size and test_size must be non-negative.")
    if validationSize + testSize >= len(dataframe):
        raise ValueError("validation_size + test_size must be smaller than the dataset.")

    train = dataframe.iloc[: -testSize - validationSize].copy()
    validation = dataframe.iloc[-testSize - validationSize : -testSize].copy()
    test = dataframe.iloc[-testSize:].copy()
    return TemporalDataFrames(train=train, validation=validation, test=test)
