"""Shared configuration for the CPS 5801 ESC-50 front-end study.

Data location can be overridden without touching any script:

    Windows : setx CPS_BASE "<DATA>\\path\\to\\data"     (then open a new shell)
    Linux   : export CPS_BASE=/path/to/data

Default: ``<repo>/data``.  See README section 3.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent          # repository root
MODEL_DIR = REPO / "src" / "02_model"

BASE = Path(os.environ.get("CPS_BASE", str(REPO / "data"))).resolve()
FEATURES = BASE / "features"
ESC50 = BASE / "ESC-50-master"
META = ESC50 / "meta" / "esc50.csv"
AUDIO = ESC50 / "audio"

# ---- UrbanSound8K (Stage 3 cross-dataset check) ---------------------------
US8K = BASE / "UrbanSound8K"
US8K_META = US8K / "metadata" / "UrbanSound8K.csv"
US8K_AUDIO = US8K / "audio"
US8K_FEATS = BASE / "features_us8k"
US8K_N_CLASS = 10
# Align the time axis to the ESC-50 cache so both front-ends keep the same
# feature map size; shorter clips are zero-padded, longer ones truncated.
US8K_TARGET_FRAMES = 216

OUT = Path(os.environ.get("CPS_OUT", str(REPO / "results"))).resolve()

# ---- fixed experimental protocol (report section 5; do not change silently) ----
SEED = 42
BATCH = 32
MAX_EPOCH = 30
PATIENCE = 5                 # early stopping on validation loss
LR = 1e-3
VAL_FRAC = 0.2               # train pool is split 80/20 inside each official fold

# ---- front-end parameters --------------------------------------------------
SAMPLE_RATE = 22050
N_FFT = 1024
HOP = 512                    # 216 frames per 5 s clip
N_MELS = 128                 # log-mel: 1x128x216
N_MFCC = 40                  # MFCC:   1x40x216

# ---- perturbation protocol -------------------------------------------------
RIR_LENGTH = int(0.4 * SAMPLE_RATE)
RIR_DECAY = 2.2
SNR_TARGETS = (10.0, 0.0, -5.0)
N_AUDIT_CLIPS = 8            # per fold, used by the SNR audit


def add_model_path():
    """Make ``cnn.py`` importable from any sub-directory."""
    p = str(MODEL_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def require(path, what):
    """Fail early with an actionable message instead of a cryptic error."""
    if not Path(path).exists():
        raise FileNotFoundError(
            "%s not found: %s\n"
            "Set the CPS_BASE environment variable to your data directory "
            "(see README section 3)." % (what, path)
        )
