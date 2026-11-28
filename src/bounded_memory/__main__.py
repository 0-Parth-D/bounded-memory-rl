"""Inspect the scaffold configuration; training is not implemented yet."""

import argparse
from dataclasses import asdict
import json

from bounded_memory.config import EnvironmentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=("fixed", "context"), default="fixed")
    parser.add_argument("--show-config", action="store_true")
    args = parser.parse_args()
    if args.show_config:
        print(json.dumps(asdict(EnvironmentConfig(setting=args.setting)), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
