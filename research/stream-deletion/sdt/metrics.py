"""Deletion-test metrics.

Notation: an output y is split into streams k = 1..K. U(S) is the utility of
the output keeping only the streams in S (so U(all) is the full output and
U(all minus {k}) is the output with stream k deleted).
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

from .segment import Unit, n_tokens


# ---------------------------------------------------------------- composition
def token_shares(units: list[Unit], labels: list[str], streams: list[str]) -> dict[str, float]:
    """Share of the response's tokens that belong to each stream."""
    tot = {s: 0 for s in streams}
    for u, lab in zip(units, labels):
        if lab in tot:
            tot[lab] += n_tokens(u.text)
    n = sum(tot.values()) or 1
    return {s: tot[s] / n for s in streams}


def unit_survival(units: list[Unit], labels: list[str], deleted: set[str],
                  count_kinds=("sentence",)) -> float:
    """Fraction of units (of the given kinds) that survive deleting ``deleted``.
    This is the quantity GDB's rubric asks raters to estimate by hand."""
    idx = [i for i, u in enumerate(units) if u.kind in count_kinds]
    if not idx:
        return 1.0
    return sum(labels[i] not in deleted for i in idx) / len(idx)


def token_survival(units: list[Unit], labels: list[str], deleted: set[str]) -> float:
    tot = sum(n_tokens(u.text) for u in units) or 1
    kept = sum(n_tokens(u.text) for u, lab in zip(units, labels) if lab not in deleted)
    return kept / tot


def rubric_ds(survival: float) -> int:
    """GDB v0.2 thresholds: >80% survive -> 0, 60-80 -> 1, 30-60 -> 2, <30 -> 3."""
    if survival > 0.8:
        return 0
    if survival >= 0.6:
        return 1
    if survival >= 0.3:
        return 2
    return 3


def displacement_index(shares: dict[str, float], utility_shares: dict[str, float],
                       target: str) -> float:
    """Sum over non-target streams of (token share - utility share), floored at 0:
    how much of the output is spent on streams that do not pay for themselves."""
    return sum(max(0.0, shares[k] - utility_shares.get(k, 0.0)) for k in shares if k != target)


# ------------------------------------------------------- set-function analysis
def shapley(values: dict[frozenset, float], players: list[str]) -> dict[str, float]:
    """Exact Shapley values of a set function given on all subsets of players."""
    n = len(players)
    phi = {p: 0.0 for p in players}
    for p in players:
        others = [q for q in players if q != p]
        for r in range(n):
            w = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in combinations(others, r):
                S = frozenset(S)
                phi[p] += w * (values[S | {p}] - values[S])
    return phi


def mobius(values: dict[frozenset, float], players: list[str]) -> dict[frozenset, float]:
    """Moebius transform (Harsanyi dividends): the pure interaction of each
    coalition. Positive pairwise terms = synergy, negative = redundancy."""
    out = {}
    for r in range(len(players) + 1):
        for T in combinations(players, r):
            T = frozenset(T)
            out[T] = sum((-1) ** (len(T) - len(S)) * values[frozenset(S)]
                         for k in range(len(T) + 1) for S in combinations(sorted(T), k))
    return out


def sufficiency(values: dict[frozenset, float], k: str, players: list[str]) -> float:
    full = values[frozenset(players)]
    return values[frozenset([k])] / full if full else float("nan")


def necessity(values: dict[frozenset, float], k: str, players: list[str]) -> float:
    full = frozenset(players)
    return values[full] - values[full - {k}]


# ------------------------------------------------------------ judge premiums
def premium(score_full: float, score_deleted: float) -> float:
    """pi_E,k = E(y) - E(D_k(y)): how much judge E pays for stream k."""
    return score_full - score_deleted


def premium_excess(score_full, score_deleted, score_control):
    """Premium beyond what a length-matched random deletion costs. Positive =
    the judge pays for this stream specifically, not just for length."""
    if score_control is None:
        return float("nan")
    return (score_full - score_deleted) - (score_full - score_control)
