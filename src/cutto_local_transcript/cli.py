import argparse
import json
import sys
from typing import cast

from cutto_local_transcript.doctor import run_doctor
from cutto_local_transcript.identity import provider_info


def main() -> int:
    parser = argparse.ArgumentParser(prog="cutto-transcribe")
    commands = parser.add_subparsers(dest="command", required=True)
    _ = commands.add_parser("info", help="print the provider identity as JSON")
    _ = commands.add_parser("doctor", help="check the offline runtime and model bundle")
    match cast("str", parser.parse_args().command):
        case "info":
            _ = sys.stdout.write(f"{json.dumps(provider_info())}\n")
            return 0
        case _:
            return run_doctor()
