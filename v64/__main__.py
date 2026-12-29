import argparse
from pathlib import Path

from .benchmark import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    run(args.mode == "full", args.workers, args.draws, args.dest or Path("artifacts/v64")/args.mode)
