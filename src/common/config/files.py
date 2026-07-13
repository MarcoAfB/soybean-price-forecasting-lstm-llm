import json
from pathlib import Path


def loadMapping(configPath, errorMessage):
    text = Path(configPath).resolve().read_text(encoding="utf-8")
    try:
        import yaml
    except ModuleNotFoundError:
        parsed = json.loads(text)
    else:
        parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError(errorMessage)
    return parsed


def resolvePath(root, value):
    path = Path(str(value))
    return path if path.is_absolute() else Path(root) / path


def optionalPath(root, value):
    return None if value is None else resolvePath(root, value)


def writeJson(path, value, ensureAscii = False):
    with Path(path).open("w", encoding="utf-8") as filePointer:
        json.dump(value, filePointer, indent=2, ensure_ascii=ensureAscii)


def jsonReady(value):
    if isinstance(value, Path):
        return str(value)
    module = type(value).__module__.split(".", 1)[0]
    if module == "torch" and hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if module == "numpy" and hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): jsonReady(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonReady(item) for item in value]
    return value
