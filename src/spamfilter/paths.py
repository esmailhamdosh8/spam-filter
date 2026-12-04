"""Default file locations, in one place.

``PROJECT_ROOT`` is correct when the package runs from the project folder, which
is the case for ``pip install -e .`` (editable install) or ``PYTHONPATH=src``.
If you install the package normally into another project, pass an explicit path
or set the ``SPAMFILTER_MODEL`` environment variable instead.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CSV = PROJECT_ROOT / "data" / "raw" / "spam.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

MODEL_FILENAME = "spam_filter.joblib"
METRICS_FILENAME = "metrics.json"

DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / MODEL_FILENAME

# Environment variable that overrides where SpamFilter.load() looks for the model.
MODEL_ENV_VAR = "SPAMFILTER_MODEL"
