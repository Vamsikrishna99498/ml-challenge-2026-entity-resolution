"""Central configuration: paths, seeds, and tunable pipeline parameters.

Paths can be overridden with environment variables so the pipeline runs from
anywhere (e.g. a clean checkout of the submission zip):
    BER_DATA_DIR   folder containing train/ and test/   (default: <project>/dataset)
    BER_WORK_DIR   scratch folder for parquet caches and models (default: <project>/work)
    BER_OUTPUT_DIR folder for the two submission TSVs    (default: <project>/output)
    BER_ARTIFACT_DIR trained artefacts shipped with the code: LightGBM model, decision
                   rules, transliteration dictionary, neural model (default: <code>/artifacts)
"""

import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
CODE_DIR = SRC_DIR.parent
# code/business_entity_resolution/src -> project root is three levels up
PROJECT_DIR = CODE_DIR.parent.parent

DATA_DIR = Path(os.environ.get("BER_DATA_DIR", PROJECT_DIR / "dataset"))
WORK_DIR = Path(os.environ.get("BER_WORK_DIR", PROJECT_DIR / "work"))
OUTPUT_DIR = Path(os.environ.get("BER_OUTPUT_DIR", PROJECT_DIR / "output"))
ARTIFACT_DIR = Path(os.environ.get("BER_ARTIFACT_DIR", CODE_DIR / "artifacts"))

SEED = 42

# Fraction of train S1 entities held out for validation (split by S1 id).
VAL_FRACTION = 0.10

N_THREADS = os.cpu_count() or 4
