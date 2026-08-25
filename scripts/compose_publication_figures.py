"""Compose saved panels with layout-aware rows into four manuscript figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cosra.config import ROOT, load_config
from cosra.publication_composite import compose_publication_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compose saved PNG panels only; no H5AD or expression matrix is opened."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "cosra.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = compose_publication_figures(load_config(args.config), force=args.force)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
