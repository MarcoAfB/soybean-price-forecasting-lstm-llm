

from pathlib import Path


def ArtifactRef(
    name,
    path,
    producingStage,
    artifactType,
    metadata = None,
):

    return dict(
        name=name,
        path=path,
        producingStage=producingStage,
        artifactType=artifactType,
        metadata={} if metadata is None else metadata,
    )


class ArtifactManifest:

    def __init__(self, artifacts = ()):
        self.artifacts = artifacts

    def byStage(self, stageId):

        return tuple(
            artifact
            for artifact in self.artifacts
            if artifact["producingStage"] == stageId
        )
