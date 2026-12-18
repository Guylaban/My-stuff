"""Exp 1 replication across tagger strength.

Given tag files from several taggers (weakest first), report
  1. Exp 1's key agreement numbers per tagger, side by side with the
     human-human ceiling (read from each tagger's exp1_agreement csv), and
  2. unit-level label agreement between every pair of taggers (Cohen's kappa
     and the confusion of the strongest tagger's labels against each other).

Usage: python experiments/compare_taggers.py outputs/tags_A.jsonl outputs/tags_B.jsonl ...
"""
from __future__ import annotations

import sys
from itertools import combinations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import OUT, read_jsonl
from sdt import ADVICE

KEYS = ["rho_auto_vs_avgDS", "rho_auto_vs_avgDS_CI", "AUC_displaced", "AUC_displaced_CI",
        "qwkappa_autoDS_vs_avgDS", "rho_A1_vs_A2 (ceiling)", "qwkappa_A1_vs_A2 (ceiling)"]
SUBSETS = ["trap cells F1+F2 (primary)", "F2 mixed", "F0 empathy"]


def name_of(path: str) -> str:
    return path.split("tags_")[-1].replace(".jsonl", "")


def main(paths):
    names = [name_of(p) for p in paths]

    # 1. Exp 1 numbers per tagger.
    rows = []
    for n in names:
        f = OUT / f"exp1_agreement_{n}.csv"
        if not f.exists():
            print(f"(no {f.name}; run validate_gdb.py first)")
            continue
        a = pd.read_csv(f).set_index("subset")
        for s in SUBSETS:
            if s in a.index:
                rows.append({"tagger": n, "subset": s, **{k: a.loc[s, k] for k in KEYS if k in a.columns}})
    if rows:
        pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 45)
        print("Exp 1 agreement with human DS, by tagger strength:")
        print(pd.DataFrame(rows).to_string(index=False))

    # 2. Unit-level agreement between taggers on the units they share.
    tags = {}
    for p, n in zip(paths, names):
        tags[n] = {r["uid"]: r["labels"] for r in read_jsonl(p)}
    print("\nUnit-level label agreement (Cohen's kappa) on shared responses:")
    for a, b in combinations(names, 2):
        shared = sorted(set(tags[a]) & set(tags[b]))
        la, lb = [], []
        for u in shared:
            if len(tags[a][u]) == len(tags[b][u]):
                la += tags[a][u]
                lb += tags[b][u]
        if la:
            print(f"  {a} vs {b}: kappa = {cohen_kappa_score(la, lb):.3f} "
                  f"(n_units = {len(la)}, raw agreement = {sum(x == y for x, y in zip(la, lb)) / len(la):.3f})")
    strongest = names[-1]
    print(f"\nStream share by tagger (all units):")
    streams = list(ADVICE["streams"])
    share = {n: pd.Series([l for ls in tags[n].values() for l in ls]).value_counts(normalize=True)
             .reindex(streams).fillna(0).round(3) for n in names}
    print(pd.DataFrame(share).to_string())
    if len(names) > 1:
        weakest = names[0]
        shared = [u for u in tags[strongest] if u in tags[weakest]
                  and len(tags[strongest][u]) == len(tags[weakest][u])]
        x = [l for u in shared for l in tags[weakest][u]]
        y = [l for u in shared for l in tags[strongest][u]]
        print(f"\nConfusion: rows = {weakest}, columns = {strongest} (share of rows):")
        print(pd.crosstab(pd.Series(x, name=weakest), pd.Series(y, name=strongest), normalize="index")
              .round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
