from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from clinical_agent.config.settings import AGENT_INPUT_PATH
from clinical_agent.data.inspect_records import format_inspection, inspect_record_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect one records_final_with_*.pkl sample.")
    parser.add_argument("--path", default=AGENT_INPUT_PATH, help="Path to records pkl file.")
    parser.add_argument("--index", default=0, help="Sample index or dict key to inspect.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inspection = inspect_record_file(args.path, index=args.index)
    print(format_inspection(inspection))


if __name__ == "__main__":
    main()
