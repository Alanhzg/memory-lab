import argparse
from pathlib import Path

from experiments.replay import replay


def main():
    parser = argparse.ArgumentParser(prog="memory_lab")
    command = parser.add_subparsers(required=True).add_parser("replay")
    command.add_argument("--fixtures", type=Path, required=True)
    command.add_argument("--top-k", type=int, required=True)
    args = parser.parse_args()
    if args.top_k < 1:
        command.error("--top-k must be positive")
    replay(args.fixtures, args.top_k)


if __name__ == "__main__":
    main()
