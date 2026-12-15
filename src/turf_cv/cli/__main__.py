"""Allow `python -m turf_cv.cli` during source-tree development."""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
