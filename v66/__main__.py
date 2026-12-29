import argparse

from .benchmark import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke","full"])
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--draws",type=int,default=2000)
    args = parser.parse_args()
    run(args.mode,args.workers,args.draws)
