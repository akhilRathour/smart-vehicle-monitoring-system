"""Combines the readings of one plate over many frames into one result."""

from collections import Counter

from ocr.plate_format import fix_lookalikes
from ocr.plate_reader import Reading


def vote(readings: list[Reading], sizes: list[float] | None = None) -> Reading | None:
    """Vote per character position. Each reading weighs its confidence times its relative size.

    sizes are the plate crop widths of the readings: a close-up read counts more than a far one,
    because the model is often confidently wrong about small plates. Without sizes all count the same.
    Readings are first corrected for look-alike characters. If any of them is then a valid
    plate, only valid ones vote, so one misread length can't outvote them.
    The result's confidence is the best reading's confidence times the weakest position's share of the vote.
    """
    sizes = sizes or [1.0] * len(readings)
    largest = max(sizes, default=1.0) or 1.0
    candidates = [(r, size / largest) for r, size in zip(readings, sizes)]
    fixed = [(Reading(text, r.confidence), s) for r, s in candidates if (text := fix_lookalikes(r.text))]
    pool = fixed or [(r, s) for r, s in candidates if r.text]
    if not pool:
        return None

    by_length = Counter()
    for r, s in pool:
        by_length[len(r.text)] += r.confidence * s
    length = max(by_length, key=by_length.get)
    same = [(r, s) for r, s in pool if len(r.text) == length]

    characters, weakest = [], 1.0
    for position in range(length):
        votes = Counter()
        for r, s in same:
            votes[r.text[position]] += r.confidence * s
        winner = max(votes, key=votes.get)
        characters.append(winner)
        total = sum(votes.values())
        weakest = min(weakest, votes[winner] / total if total else 0.0)
    text = "".join(characters)
    # Characters can come from readings of two different formats, so check the result again.
    text = fix_lookalikes(text) or text
    return Reading(text, max(r.confidence for r, _ in same) * weakest)
