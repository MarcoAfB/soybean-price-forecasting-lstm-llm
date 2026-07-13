import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.common.config.experiment import ConfiguredStage, ExperimentConfig


def writeRunMetadata(
    config,
    stages,
    projectRoot,
):

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runDir = projectRoot / "outputs" / "runs" / f"{timestamp}_{config['name']}"
    runDir.mkdir(parents=True, exist_ok=True)
    metadataPath = runDir / "run_metadata.json"
    metadata = {
        "experiment": config["name"],
        "config_path": str(config["configPath"]),
        "config_hash": config["configHash"],
        "git_commit": gitCommit(projectRoot),
        "random_seed": config["randomSeed"],
        "created_at_utc": timestamp,
        "python": sys.version,
        "platform": platform.platform(),
        "stages": [
            {
                "order": stage["order"],
                "id": stage["stageId"],
                "name": stage["name"],
                "tasks": list(stage["tasks"]),
                "expected_outputs": list(stage["expectedOutputs"]),
                "commands": [
                    {
                        "name": command["name"],
                        "command": list(command["command"]),
                        "required_inputs": list(command["requiredInputs"]),
                        "enabled": command["enabled"],
                    }
                    for command in stage["commands"]
                ],
            }
            for stage in stages
        ],
    }
    metadataPath.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return metadataPath


def gitCommit(projectRoot):

    try:
        result = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            cwd=projectRoot,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None
