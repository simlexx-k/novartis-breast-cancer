import argparse

from .benchmark import run
from .crossfit import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["screen", "full"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.mode, args.workers)
    run(args.mode)
