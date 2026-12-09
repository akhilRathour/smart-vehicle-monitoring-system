"""Indian number-plate formats."""

import re

STATE_CODES = (
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ "
    "NL OD OR PB PY RJ SK TG TN TR TS UA UK UP WB"
).split()

# State, district, optional series letters, four digits: HR 26 AB 1234, DL 8C AF 5031
_STANDARD = re.compile(rf"(?:{'|'.join(STATE_CODES)})\d{{1,2}}[A-Z]{{0,3}}\d{{4}}")
# Year, BH, four digits, one or two letters: 22 BH 1234 AA
_BHARAT = re.compile(r"\d{2}BH\d{4}[A-HJ-NP-Z]{1,2}")


def normalize(text: str) -> str:
    """Upper-case the text and drop spaces, dots and dashes."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def is_valid(plate: str) -> bool:
    """Check a normalized plate. Temporary, trade and military plates are not covered."""
    return bool(_STANDARD.fullmatch(plate) or _BHARAT.fullmatch(plate))


# Look-alike characters. Swapped only where the plate format needs the other kind.
_TO_DIGIT = str.maketrans("OIBSZG", "018526")
_TO_LETTER = str.maketrans("018526", "OIBSZG")


def _layouts() -> list[str]:
    """Letter (L) and digit (D) positions of every plate format, the most common first."""
    standard = [
        "LL" + "D" * district + "L" * series + "DDDD" for district in (2, 1) for series in (2, 1, 3, 0)
    ]
    bharat = ["DDLLDDDD" + "L" * series for series in (2, 1)]
    return standard + bharat


_LAYOUTS = _layouts()


def fix_lookalikes(text: str) -> str | None:
    """Return the valid plate reachable with the fewest look-alike swaps, or None.

    A swap happens only where the format wants a digit and the text has a letter, or the
    other way round: "MH12AB1Z34" becomes "MH12AB1234". Two-line plates are read top line
    first, so they have the same formats. A wrong digit in a digit position (0/6, 1/7) is
    still a digit and is left for voting across frames to fix.
    """
    best: tuple[int, str] | None = None
    for layout in _LAYOUTS:
        if len(layout) != len(text):
            continue
        fixed = "".join(
            c.translate(_TO_DIGIT) if kind == "D" else c.translate(_TO_LETTER) for c, kind in zip(text, layout)
        )
        swaps = sum(a != b for a, b in zip(fixed, text))
        if is_valid(fixed) and (best is None or swaps < best[0]):
            best = (swaps, fixed)
    return best[1] if best else None


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: the fewest inserted, deleted or changed characters to turn a into b."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]
