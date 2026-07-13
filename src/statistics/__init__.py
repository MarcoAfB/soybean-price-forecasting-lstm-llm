

import importlib.util
import sysconfig
from pathlib import Path


modulePath = Path(sysconfig.get_path("stdlib")) / "statistics.py"
moduleSpec = importlib.util.spec_from_file_location(
    "_python_statistics", modulePath
)
if moduleSpec is None or moduleSpec.loader is None:
    raise ImportError(f"Unable to load statistical functions from {modulePath}.")
pythonStatistics = importlib.util.module_from_spec(moduleSpec)
moduleSpec.loader.exec_module(pythonStatistics)

for moduleName in dir(pythonStatistics):
    if not moduleName.startswith("_"):
        globals()[moduleName] = getattr(pythonStatistics, moduleName)

del modulePath, moduleSpec, pythonStatistics, moduleName
