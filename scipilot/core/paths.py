"""Where data and artifacts live.

One environment variable, SCIPILOT_WORK, sets the working folder. It defaults to
/kaggle/working so the Kaggle notebook keeps working unchanged; on any other
machine set it, for example `export SCIPILOT_WORK=$HOME/scipilot_work`.

Layout under the working folder (same as the notebook):
    <work>/bumperbeam/data/CURATED_DATA_VTP   raw curated VTP files
    <work>/scipilot/artifacts                 packed arrays, graphs, runs, reports
    <work>/scipilot/splits                    split files
"""
from __future__ import annotations

import os
from pathlib import Path


def work_dir() -> Path:
    return Path(os.environ.get("SCIPILOT_WORK", "/kaggle/working"))


def artifacts_dir() -> Path:
    return work_dir() / "scipilot" / "artifacts"


def splits_dir() -> Path:
    return work_dir() / "scipilot" / "splits"
