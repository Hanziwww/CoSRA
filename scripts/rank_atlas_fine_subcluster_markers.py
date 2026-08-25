"""Rank hierarchical fine subclusters against siblings within their L2 branch."""

from __future__ import annotations

import argparse
import json

from cosra.atlas_fine_markers import rank_fine_subcluster_markers
from cosra.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = rank_fine_subcluster_markers(load_config(), force=args.force)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
