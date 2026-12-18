"""Deletion operators D_S and the controls for them."""
from __future__ import annotations

import random

from .segment import Unit, rebuild, n_tokens


def delete_streams(units: list[Unit], labels: list[str], drop: set[str]) -> str:
    """D_S(y): remove every unit whose stream is in ``drop``."""
    return rebuild(units, [lab not in drop for lab in labels])


def keep_streams(units: list[Unit], labels: list[str], keep: set[str]) -> str:
    """Keep only the units whose stream is in ``keep``."""
    return rebuild(units, [lab in keep for lab in labels])


def length_matched_random_deletion(units: list[Unit], labels: list[str],
                                   drop: set[str], seed: int = 0) -> str | None:
    """Control: delete about as many tokens as D_S does, but chosen at random
    from units *outside* ``drop``. Comparing a judge's score drop for D_S with
    this control separates "this stream was removed" from "the text got
    shorter / choppier". Returns None when not enough other content exists.
    """
    target = sum(n_tokens(u.text) for u, lab in zip(units, labels) if lab in drop)
    if target == 0:
        return rebuild(units, [True] * len(units))
    pool = [i for i, lab in enumerate(labels) if lab not in drop and units[i].kind == "sentence"]
    rng = random.Random(seed)
    rng.shuffle(pool)
    removed, keep = 0, [True] * len(units)
    for i in pool:
        if removed >= target:
            break
        keep[i] = False
        removed += n_tokens(units[i].text)
    if removed < 0.8 * target:
        return None
    return rebuild(units, keep)
