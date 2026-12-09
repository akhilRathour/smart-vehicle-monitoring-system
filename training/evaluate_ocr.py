"""Scores every reader in outputs/ocr/ and writes outputs/ocr_results.md.

CER (character error rate): wrong, missing and extra characters divided by the real characters.
Full-plate accuracy: the share of plates with every character right.
"""

import csv
from collections.abc import Iterable

from ocr.plate_format import edit_distance
from pipeline.config import PROJECT_ROOT

OCR_DIR = PROJECT_ROOT / "data" / "plate_ocr"
PREDICTIONS = PROJECT_ROOT / "outputs" / "ocr"
REPORT = PROJECT_ROOT / "outputs" / "ocr_results.md"


def score(pairs: Iterable[tuple[str, str]]) -> tuple[float, float]:
    """CER and full-plate accuracy of (predicted, real) pairs."""
    pairs = list(pairs)
    errors = sum(edit_distance(predicted, real) for predicted, real in pairs)
    return errors / sum(len(real) for _, real in pairs), sum(p == r for p, r in pairs) / len(pairs)


def main() -> None:
    with (OCR_DIR / "labels.csv").open(encoding="utf-8") as file:
        labels = {row["file"]: row for row in csv.DictReader(file)}
    groups = {
        "validation": lambda r: r["split"] == "val",
        "test": lambda r: r["split"] == "test",
        "test, one line": lambda r: r["split"] == "test" and r["layout"] == "single_line",
        "test, two lines": lambda r: r["split"] == "test" and r["layout"] == "two_line",
        "test, yard trucks": lambda r: r["split"] == "test" and r["source"] == "witvix_trucks",
    }
    counts = {name: sum(map(chosen, (r for r in labels.values() if r["source"] != "synthetic"))) for name, chosen in groups.items()}
    lines = [
        "Full-plate accuracy / CER",
        "",
        "| Reader | " + " | ".join(f"{name} ({counts[name]})" for name in groups) + " | ms per plate |",
        "|---" * (len(groups) + 2) + "|",
    ]
    for path in sorted(PREDICTIONS.glob("*.csv")):
        with path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        cells = []
        for chosen in groups.values():
            cer, accuracy = score((r["text"], labels[r["file"]]["text"]) for r in rows if chosen(labels[r["file"]]))
            cells.append(f"{accuracy:.1%} / {cer:.1%}")
        speed = sorted(float(r["ms"]) for r in rows)[len(rows) // 2]
        lines.append(f"| {path.stem} | " + " | ".join(cells) + f" | {speed:.0f} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
