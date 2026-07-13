from pathlib import Path


def TemporalSplit(
    trainSize,
    validationSize,
    testSize,
):

    return dict(
        trainSize=trainSize,
        validationSize=validationSize,
        testSize=testSize,
    )


def DatasetArtifact(
    name,
    path,
    stageId,
    schema,
):

    return dict(name=name, path=path, stageId=stageId, schema=schema)
