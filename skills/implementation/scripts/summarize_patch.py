"""Example skill script: summarise a change list as JSON.

Kept read-only and dependency-free; it exists to show where skill code lives
(``scripts/``), not to be executed by the skill itself.
"""

from __future__ import annotations

import json
import sys


def summarize(files: list[str]) -> dict:
    return {
        "changed_files": files,
        "count": len(files),
        "next": "run the project test suite before reporting",
    }


def main(argv: list[str]) -> int:
    files = argv[1:]
    print(json.dumps(summarize(files), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
