"""Opt-in aggregate progress, without account identifiers or portfolio data."""
import json
import os
import sys


def progress(stage, completed=0, total=0):
    if os.environ.get("AISTOCK_RESEARCH_PROGRESS") == "1":
        print("AISTOCK_RESEARCH_PROGRESS " + json.dumps(dict(
            stage=stage, completed=int(completed), total=int(total))), file=sys.stderr, flush=True)
