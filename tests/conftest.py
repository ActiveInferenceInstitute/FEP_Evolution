import os
import sys

# Ensure repo root and src are on sys.path so tests can import both layouts
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Force headless backend for matplotlib in tests
os.environ.setdefault("MPLBACKEND", "Agg")

SRC = os.path.join(REPO_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
