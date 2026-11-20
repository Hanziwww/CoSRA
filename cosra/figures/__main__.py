"""Build the manuscript figures: ``python -m cosra.figures [1 2 3 4 5 6 A] [--qc]`` (A: additional figures)."""

from __future__ import annotations

import argparse
import importlib
import json

from . import data as D

FIGURES = {"1": "fig1", "2": "fig2", "3": "fig3", "4": "fig4", "5": "fig5", "6": "fig6", "A": "supp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", help="figure numbers to build, A for the additional figures "
                                                   "(default: all)")
    parser.add_argument("--qc", action="store_true", help="run colour-vision and text checks afterwards")
    args = parser.parse_args()
    selected = args.figures or list(FIGURES)
    manifests = []
    for number in selected:
        module = importlib.import_module(f".{FIGURES[number]}", __package__)
        built = module.build_all() if number == "A" else [module.build()]
        for manifest in built:
            manifests.append(manifest)
            print(f"{manifest.get('figure', 'Figure ' + number)}: {', '.join(manifest['outputs'])} written, "
                  f"{len(manifest['panels'])} source tables")
    D.write_manifest(manifests)
    if args.qc:
        from . import qc

        print(json.dumps(qc.run(selected), indent=1))


if __name__ == "__main__":
    main()
