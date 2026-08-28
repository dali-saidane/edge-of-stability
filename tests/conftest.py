"""Make the repository root importable so `import eos` works without install."""

import sys
from pathlib import Path

import matplotlib

# Never try to open a window during tests.
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
