import hashlib
import json
from pathlib import Path


def ConfiguredCommand(**values):

    defaults = {"requiredInputs": (), "enabled": False}
    return dict(**{**defaults, **values})


def ConfiguredStage(**values):

    return dict(**values)


def ExperimentConfig(**values):

    return dict(**values)


def loadExperimentConfig(configPath):

    resolvedPath = configPath.resolve()
    text = resolvedPath.read_text(encoding="utf-8")
    data = parseConfigText(text)
    stages = tuple(parseStage(stageData) for stageData in data["stages"])
    return ExperimentConfig(
        name=str(data["name"]),
        randomSeed=int(data.get("random_seed", 42)),
        stages=stages,
        raw=data,
        configPath=resolvedPath,
        configHash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def parseConfigText(text):
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return json.loads(text)

    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError("Experiment config must parse to a mapping.")
    return parsed


def parseStage(data):
    return ConfiguredStage(
        order=int(data["order"]),
        stageId=str(data["id"]),
        name=str(data["name"]),
        runAfter=tuple(str(value) for value in data.get("run_after", ())),
        artifactDependencies=tuple(
            str(value) for value in data.get("artifact_dependencies", ())
        ),
        tasks=tuple(str(value) for value in data.get("tasks", ())),
        expectedOutputs=tuple(str(value) for value in data.get("expected_outputs", ())),
        commands=tuple(parseCommand(value) for value in data.get("commands", ())),
    )


def parseCommand(data):
    command = data.get("command", ())
    if isinstance(command, str):
        commandParts = (command,)
    else:
        commandParts = tuple(str(value) for value in command)
    return ConfiguredCommand(
        name=str(data["name"]),
        command=commandParts,
        requiredInputs=tuple(str(value) for value in data.get("required_inputs", ())),
        enabled=bool(data.get("enabled", False)),
    )
