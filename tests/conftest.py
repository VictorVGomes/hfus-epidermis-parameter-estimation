"""Global test setup.

On Windows the bundled native runtimes of torch, pandas' pyarrow string
backend and MKL/OpenMP can conflict when co-loaded in one process, causing
access-violation crashes. Pinning the thread counts and forcing pandas to
use its Python string storage avoids the conflicting native code paths.
Must run before torch / pandas / pyarrow are imported, so it lives at
module import time in conftest (loaded before test collection).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pandas as pd

for _option, _value in (
    ("future.infer_string", False),
    ("mode.string_storage", "python"),
):
    try:
        pd.set_option(_option, _value)
    except (KeyError, ValueError):
        pass
