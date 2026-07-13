import argparse
import subprocess
import sys
from pathlib import Path

from src.common.config.experiment import (
    ConfiguredCommand,
    ConfiguredStage,
    ExperimentConfig,
    loadExperimentConfig,
)
from src.experiments.run_metadata import writeRunMetadata


class ExperimentOrchestrator:

    def __init__(self, config, projectRoot):

        self.config = config
        self.projectRoot = projectRoot.resolve()

    def validate(self):

        stages = sorted(self.config["stages"], key=lambda stage: stage["order"])
        orders = [stage["order"] for stage in stages]
        expectedOrders = list(range(1, len(stages) + 1))
        if orders != expectedOrders:
            raise ValueError(f"Stage orders must be contiguous: {expectedOrders}.")

        stageIds = [stage["stageId"] for stage in stages]
        if len(stageIds) != len(set(stageIds)):
            raise ValueError("Stage identifiers must be unique.")

        known = {}
        for stage in stages:
            references = stage["runAfter"] + stage["artifactDependencies"]
            for dependency in references:
                if dependency not in known:
                    raise ValueError(
                        f"Stage '{stage['stageId']}' references '{dependency}' before it is defined."
                    )
                if known[dependency] >= stage["order"]:
                    raise ValueError(
                        f"Stage '{stage['stageId']}' can only reference earlier stages."
                    )
            known[stage["stageId"]] = stage["order"]

    def selectedStages(
        self,
        fromStage = None,
        toStage = None,
    ):

        ordered = tuple(sorted(self.config["stages"], key=lambda stage: stage["order"]))
        start = 0
        end = len(ordered)

        if fromStage:
            start = stageIndex(ordered, fromStage)
        if toStage:
            end = stageIndex(ordered, toStage) + 1

        if start >= end:
            raise ValueError("--from-stage must not come after --to-stage.")
        return ordered[start:end]

    def describePlan(self, stages):

        lines = [f"Experiment: {self.config['name']}", f"Seed: {self.config['randomSeed']}", ""]
        for stage in stages:
            lines.append(f"{stage['order']}. {stage['name']} [{stage['stageId']}]")
            if stage["runAfter"]:
                lines.append(f"   run_after: {', '.join(stage['runAfter'])}")
            if stage["artifactDependencies"]:
                lines.append(
                    f"   artifact_dependencies: {', '.join(stage['artifactDependencies'])}"
                )
            if stage["expectedOutputs"]:
                lines.append(f"   expected_outputs: {', '.join(stage['expectedOutputs'])}")
            for command in stage["commands"]:
                state = "enabled" if command["enabled"] else "disabled"
                lines.append(f"   command: {command['name']} ({state})")
                if command["requiredInputs"]:
                    lines.append(f"      requires: {', '.join(command['requiredInputs'])}")
        return "\n".join(lines)

    def describeInputStatus(
        self,
        stages,
        enabledOnly = False,
    ):

        lines = ["", "Required Input Status"]
        for stage in stages:
            commands = selectedCommands(stage, enabledOnly=enabledOnly)
            requiredPaths = [
                path for command in commands for path in command["requiredInputs"]
            ]
            states = [
                (path, projectPath(self.projectRoot, path).exists())
                for path in requiredPaths
            ]
            present = [path for path, isPresent in states if isPresent]
            lines.append(
                f"{stage['order']}. {stage['name']} [{stage['stageId']}]: "
                f"{len(present)}/{len(states)} present"
            )
            for path, isPresent in states:
                state = "present" if isPresent else "absent"
                lines.append(f"   {state}: {path}")
        return "\n".join(lines)

    def describeOutputStatus(self, stages):

        lines = ["", "Expected Output Status"]
        for stage in stages:
            total = len(stage["expectedOutputs"])
            states = [
                (path, projectPath(self.projectRoot, path).exists())
                for path in stage["expectedOutputs"]
            ]
            existing = [path for path, isPresent in states if isPresent]
            lines.append(
                f"{stage['order']}. {stage['name']} [{stage['stageId']}]: "
                f"{len(existing)}/{total} present"
            )
            for path, isPresent in states:
                state = "present" if isPresent else "absent"
                lines.append(f"   {state}: {path}")
        return "\n".join(lines)

    def validateRequiredInputs(self, stages):

        absent = []
        for stage in stages:
            for command in selectedCommands(stage, enabledOnly=True):
                absent.extend(self.missingCommandInputs(stage, command))

        if absent:
            details = "\n".join(f"- {path}" for path in absent)
            raise FileNotFoundError(
                "Enabled commands require input paths that are not present:\n"
                f"{details}"
            )

    def validateCommandInputs(
        self,
        stage,
        command,
    ):

        absent = self.missingCommandInputs(stage, command)
        if absent:
            details = "\n".join(f"- {path}" for path in absent)
            raise FileNotFoundError(
                "Command requires input paths that are not present:\n"
                f"{details}"
            )

    def missingCommandInputs(
        self,
        stage,
        command,
    ):

        absent = []
        for path in command["requiredInputs"]:
            if not projectPath(self.projectRoot, path).exists():
                absent.append(f"{stage['stageId']} / {command['name']}: {path}")
        return tuple(absent)

    def run(
        self,
        execute,
        fromStage = None,
        toStage = None,
        executeAllCommands = False,
        verifyInputs = False,
        verifyOutputs = False,
    ):

        self.validate()
        stages = self.selectedStages(fromStage=fromStage, toStage=toStage)
        print(self.describePlan(stages))
        if verifyInputs:
            print(self.describeInputStatus(stages))
        if verifyOutputs:
            print(self.describeOutputStatus(stages))

        if not execute:
            if executeAllCommands:
                print(
                    "\nDry run only. Pass --execute with --execute-all-commands "
                    "to run every configured command."
                )
            else:
                print("\nDry run only. Pass --execute to run enabled commands.")
            return None

        metadataPath = writeRunMetadata(
            config=self.config,
            stages=stages,
            projectRoot=self.projectRoot,
        )
        for stage in stages:
            for command in commandsToExecute(
                stage, executeAllCommands=executeAllCommands
            ):
                self.validateCommandInputs(stage, command)
                subprocess.run(
                    runtimeCommand(command["command"]),
                    cwd=self.projectRoot,
                    check=True,
                )
        return metadataPath


def buildArgParser():

    parser = argparse.ArgumentParser(description="Run a canonical research experiment.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment config path.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute enabled commands. The default is a dry run.",
    )
    parser.add_argument(
        "--execute-all-commands",
        dest="executeAllCommands",
        action="store_true",
        help="When used with --execute, run every configured command in selected stages.",
    )
    parser.add_argument("--from-stage", dest="fromStage", help="Inclusive first stage id.")
    parser.add_argument("--to-stage", dest="toStage", help="Inclusive last stage id.")
    parser.add_argument(
        "--verify-inputs",
        dest="verifyInputs",
        action="store_true",
        help="Report whether required command input paths exist.",
    )
    parser.add_argument(
        "--verify-outputs",
        dest="verifyOutputs",
        action="store_true",
        help="Report whether expected output paths exist.",
    )
    return parser


def main(argv = None):

    parser = buildArgParser()
    args = parser.parse_args(argv)
    config = loadExperimentConfig(args.config)
    orchestrator = ExperimentOrchestrator(config=config, projectRoot=Path.cwd())
    metadataPath = orchestrator.run(
        execute=args.execute,
        fromStage=args.fromStage,
        toStage=args.toStage,
        executeAllCommands=args.executeAllCommands,
        verifyInputs=args.verifyInputs,
        verifyOutputs=args.verifyOutputs,
    )
    if metadataPath:
        print(f"\nRun metadata: {metadataPath}")
    return 0


def stageIndex(stages, stageId):
    for index, stage in enumerate(stages):
        if stage["stageId"] == stageId:
            return index
    raise ValueError(f"Unknown stage id: {stageId}")


def runtimeCommand(command):
    parts = tuple(command)
    if parts and parts[0].lower() in {"python", "python3"}:
        return (sys.executable, *parts[1:])
    return parts


def selectedCommands(
    stage,
    enabledOnly,
):
    if enabledOnly:
        return tuple(command for command in stage["commands"] if command["enabled"])
    return stage["commands"]


def commandsToExecute(
    stage,
    executeAllCommands,
):
    if executeAllCommands:
        return stage["commands"]
    return tuple(command for command in stage["commands"] if command["enabled"])


def projectPath(projectRoot, value):
    path = Path(value)
    return path if path.is_absolute() else projectRoot / path
