"""Assigns samples to train, val and test without leaking one vehicle across them."""

import hashlib

from training.data_sources import Sample


def assign_splits(samples: list[Sample], val: float = 0.1, test: float = 0.15) -> list[str]:
    """Return a split per sample. Samples connected through any shared group get the same one.

    The split depends only on the group names, so adding new data never moves old samples.
    """
    parent: dict[str, str] = {}

    def find(group: str) -> str:
        parent.setdefault(group, group)
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for sample in samples:
        first, *others = sorted(sample.groups)
        for other in others:
            a, b = sorted((find(first), find(other)))
            parent[b] = a  # the alphabetically first name represents the component

    splits = []
    for sample in samples:
        key = find(min(sample.groups))
        position = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        splits.append("test" if position < test else "val" if position < test + val else "train")
    return splits
