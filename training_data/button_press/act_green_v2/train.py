"""Compatibility entry point for the shared ACT training launcher."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import main


if __name__ == "__main__":
    selectors = ("--session", "--dataset-root", "--continuous-session")
    if not any(argument.split("=", 1)[0] in selectors for argument in sys.argv[1:]):
        sys.argv.extend(["--session", "green_v2"])
    raise SystemExit(main())
