"""CLI commands"""

import sys

from .algorithms import main as call_algorithm


def show_usage():
    print("""SAGEflex - Flexible grid aggregation simulation framework

Currently there is one action implemented: sageflex train

You can run the HEMS Discrete example by doing sageflex train hems-discrete num_agents=5
""")


def main(args: list[str]):
    action = args.pop(0)
    if "-h" or "--help" in args or action in ["-h", "--help"]:
        show_usage()
        sys.exit(0)

    match action:
        case "train":
            call_algorithm(args)
        case _:
            print("Unknown action supplied:", action)
            sys.exit(1)
