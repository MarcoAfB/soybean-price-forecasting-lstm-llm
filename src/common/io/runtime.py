from datetime import datetime
from pathlib import Path


def prepareDirectory(path):
    output = Path(path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def currentTimestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def trialAttr(trial, name, *, default = None):
    value = trial.user_attrs.get(name, default)
    if value is None:
        return None
    return float(value)
