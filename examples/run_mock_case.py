from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from clinical_agent.config.settings import AGENT_INPUT_PATH, DATASET
from clinical_agent.workflow.mock_runner import run_mock_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one mock clinical agent case.")
    parser.add_argument("--path", default=AGENT_INPUT_PATH, help="Path to records pkl file.")
    parser.add_argument("--index", type=int, default=0, help="Record index to run.")
    parser.add_argument("--dataset", default=DATASET, help="Dataset name for PatientState.")
    parser.add_argument(
        "--memory-path",
        default=str(PROJECT_ROOT / "examples" / "sample_memory.json"),
        help="Path to sample memory JSON.",
    )
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "outputs"),
        help="Directory where run outputs will be written.",
    )
    parser.add_argument(
        "--real-llm",
        action="store_true",
        help="Use the configured OpenAI-compatible model instead of mock LLM output.",
    )
    parser.add_argument(
        "--real-tools",
        action="store_true",
        help="Use local/online clinical tools instead of mock tool outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_state = run_mock_case(
        path=args.path,
        index=args.index,
        dataset=args.dataset,
        memory_path=args.memory_path,
        output_root=args.output_root,
        real_llm=args.real_llm,
        real_tools=args.real_tools,
    )
    output_dir = Path(run_state.workspace["output_dir"])
    print(f"run_id: {run_state.run_id}")
    print(f"status: {run_state.status.value}")
    print(f"output_dir: {output_dir}")
    print(f"final_recommendation: {output_dir / 'final_recommendation.json'}")
    print(f"trace: {output_dir / 'trace.json'}")
    print(f"case_card: {output_dir / 'case_card.json'}")


if __name__ == "__main__":
    main()
