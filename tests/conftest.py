"""Run tests from the repo root regardless of the invoking cwd."""

import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)
