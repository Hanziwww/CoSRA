"""Validate and materialize the GPT-reviewed hierarchical atlas annotation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cosra.atlas_fine_annotation import materialize_fine_annotation
from cosra.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, default=None)
    args = parser.parse_args()
    result = materialize_fine_annotation(
        load_config(),
        decision_path=args.decision.resolve() if args.decision else None,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
