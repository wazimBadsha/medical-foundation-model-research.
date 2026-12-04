from __future__ import annotations

import argparse
import sys


def validate_data() -> None:
    from mfm_research.data import validate_evaluation_file, validate_sft_file

    parser = argparse.ArgumentParser(description="Validate an SFT or evaluation JSONL file.")
    parser.add_argument("--kind", choices=("sft", "evaluation"), required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    validator = validate_sft_file if args.kind == "sft" else validate_evaluation_file
    try:
        count = validator(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"Validated {count} {args.kind} records: {args.input}")


def train() -> None:
    from mfm_research.train import main

    main()


def evaluate() -> None:
    from mfm_research.evaluate import main

    main()
