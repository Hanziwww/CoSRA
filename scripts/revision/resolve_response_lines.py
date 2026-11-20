"""Replace [[L: anchor]] references in the response letter with printed manuscript line numbers.

The revised manuscript is compiled with lineno, which prints a number in the left margin of every text
line. This script reads the compiled PDF with PyMuPDF, assigns each word to the nearest margin number on
its page, finds every anchor phrase of the response letter in that line-numbered text (case and whitespace
insensitive, across line breaks and hyphenation), and writes a copy of the letter in which
"[[L: a]]--[[L: b]]" becomes "lines x--y" (from the line where a starts to the line where b ends) and
"[[L: a]]" becomes "line x". It fails if an anchor is missing
or occurs more than once, so every reference in the letter points to one place.

The letter is LaTeX (response_to_comments.tex); comment lines are dropped from the resolved copy. Write
anchors as the words printed in the PDF, without citations, mathematics or LaTeX commands.

Usage: python scripts/revision/resolve_response_lines.py <manuscript.pdf> <letter.tex> <resolved.tex>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

MARGIN_RIGHT = 68.0  # points; the text block starts at about 71 pt


def normalize(text: str) -> str:
    text = text.replace("‐", "-").replace("‑", "-").replace("–", "-").replace("—", "-")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def numbered_lines(pdf: Path) -> list[tuple[int, str]]:
    import pymupdf

    lines: list[tuple[int, str]] = []
    with pymupdf.open(pdf) as document:
        for page in document:
            words = page.get_text("words")
            # lineno prints the numbers in the left margin, right-aligned a little before the text block (72 pt).
            margin = [w for w in words if w[4].isdigit() and w[2] < MARGIN_RIGHT]
            labels = [(w[1] + w[3]) / 2 for w in margin]
            numbers = [int(w[4]) for w in margin]
            if not labels:
                continue
            buckets: dict[int, list[tuple[float, str]]] = {}
            for w in words:
                if w[2] < MARGIN_RIGHT and w[4].isdigit():
                    continue
                centre = (w[1] + w[3]) / 2
                nearest = min(range(len(labels)), key=lambda i: abs(labels[i] - centre))
                if abs(labels[nearest] - centre) <= 6.0:
                    buckets.setdefault(numbers[nearest], []).append((w[0], w[4]))
            for number in sorted(buckets):
                lines.append((number, " ".join(text for _, text in sorted(buckets[number]))))
    return lines


def locate(lines: list[tuple[int, str]], phrase: str, last: bool = False) -> int:
    """Printed line on which the phrase starts, or on which it ends when `last` is set."""
    joined, owners = "", []
    for number, text in lines:
        piece = normalize(text) + " "
        joined += piece
        owners.extend([number] * len(piece))
    # Join words split by a line-end hyphen, keeping a parallel map of positions.
    target = normalize(phrase)
    variants = {target, target.replace("-", "- ")}
    hits: list[int] = []
    for variant in variants:
        start = 0
        while (index := joined.find(variant, start)) != -1:
            hits.append(owners[index + len(variant) - 1] if last else owners[index])
            start = index + 1
    dehyphen = re.sub(r"(\w)- (\w)", r"\1\2", joined)
    if not hits and dehyphen != joined:
        mapping = []
        i = 0
        while i < len(joined):
            if re.match(r"(\w)- (\w)", joined[i - 1:i + 3] if i else ""):
                i += 2
                continue
            mapping.append(owners[i])
            i += 1
        index = dehyphen.find(target)
        if index != -1 and index < len(mapping):
            position = min(index + len(target) - 1, len(mapping) - 1) if last else index
            hits.append(mapping[position])
    unique = sorted(set(hits))
    if not unique:
        raise LookupError(f"anchor not found in manuscript: {phrase!r}")
    if len(unique) > 1:
        raise LookupError(f"anchor is ambiguous ({unique}): {phrase!r}")
    return unique[0]


def anchor_text(phrase: str) -> str:
    """The words of an anchor as they are printed: simple LaTeX escapes and ties removed."""
    phrase = phrase.replace("~", " ").replace("``", '"').replace("''", '"').replace("---", "-").replace("--", "-")
    return re.sub(r"\\([&%$#_{}])", r"\1", phrase)


def main() -> None:
    pdf, letter, resolved = (Path(arg) for arg in sys.argv[1:4])
    lines = numbered_lines(pdf)
    # Comment lines are drafting notes, not part of the letter.
    text = re.sub(r"(?m)^%.*\n", "", letter.read_text(encoding="utf-8"))
    errors: list[str] = []
    count = 0

    def number(phrase: str, last: bool = False) -> int | None:
        nonlocal count
        try:
            count += 1
            return locate(lines, anchor_text(phrase), last=last)
        except LookupError as error:
            errors.append(str(error))
            return None

    def replace_range(match: re.Match) -> str:
        a, b = number(match.group(1)), number(match.group(2), last=True)
        if a is None or b is None:
            return match.group(0)
        if b < a:
            errors.append(f"range runs backwards ({a} to {b}): {match.group(1)!r} to {match.group(2)!r}")
        return f"lines {a}--{b}" if b != a else f"line {a}"

    def replace_single(match: re.Match) -> str:
        a = number(match.group(1))
        return f"line {a}" if a is not None else match.group(0)

    text = re.sub(r"\[\[L: ([^\]]+)\]\]--\[\[L: ([^\]]+)\]\]", replace_range, text)
    text = re.sub(r"\[\[L: ([^\]]+)\]\]", replace_single, text)
    if errors:
        raise SystemExit("unresolved anchors:\n" + "\n".join(sorted(set(errors))))
    resolved.write_text(text, encoding="utf-8")
    print(f"resolved {count} anchors; {len(lines)} numbered lines read")


if __name__ == "__main__":
    main()
