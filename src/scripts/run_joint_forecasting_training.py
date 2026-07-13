import os
import sys
from pathlib import Path

projectRoot = Path(__file__).resolve().parents[2]
projectPath = str(projectRoot)
if projectPath not in sys.path:
    sys.path.append(projectPath)
os.chdir(projectRoot)

from src.forecasting.training.joint_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
