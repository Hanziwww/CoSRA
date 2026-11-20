"""Order the embedded reference list of a LaTeX manuscript by first citation.

Scientific Data requires references to be numbered sequentially through the text and embedded in the .tex file.
This script reads the \\cite{...} and \\citen{...} keys in document order (main text, then tables and legends, as in
the source), reorders the \\bibitem entries of the thebibliography environment to match, and fails when a cited key
has no entry or an entry is never cited.

Usage: python scripts/revision/order_references.py <manuscript.tex>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def main(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    start = source.index("\\begin{thebibliography}")
    end = source.index("\\end{thebibliography}")
    head_end = source.index("\n", start) + 1
    body = source[head_end:end]
    outside = source[source.index("\\begin{document}"):start] + source[end:]
    order: list[str] = []
    for group in re.findall(r"\\citen?\{([^}]*)\}", outside):
        for key in (k.strip() for k in group.split(",")):
            if key and key not in order:
                order.append(key)
    parts = re.split(r"(?=\\bibitem\{)", body)
    prefix = parts[0]
    items = {re.match(r"\\bibitem\{([^}]*)\}", part).group(1): part.rstrip() for part in parts[1:]}
    missing = [key for key in order if key not in items]
    uncited = [key for key in items if key not in order]
    if missing or uncited:
        raise SystemExit(f"cited without an entry: {missing}; entries never cited: {uncited}")
    ordered = "\n\n".join(items[key] for key in order)
    path.write_text(source[:head_end] + prefix + ordered + "\n\n" + source[end:], encoding="utf-8")
    print(f"{len(order)} references ordered by first citation")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
