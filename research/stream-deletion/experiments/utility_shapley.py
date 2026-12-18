"""Exp 3 (GPU): where does the utility live? Full 2^K deletion game.

For each tagged response, the utility U(S) of keeping only the streams in S
is the Goal Fidelity (0-3) given by an LLM rubric judge. With K <= 5 streams
that is at most 32 judge calls per response. From U we compute
  * per-stream Shapley value (utility share),
  * Moebius interactions (synergy > 0, redundancy < 0),
  * sufficiency and necessity of every stream,
  * the displacement index = sum over non-target streams of
    max(0, token share - utility share).
Also reported: whether deleting affect + generic changes U at all on advice
cells (it should not: GF ignores them) and on F0 (it should: warmth is the goal).

The judge is validated first against the human GF ratings of the full
responses (printed as 'judge validity').

Usage (GPU):
  python experiments/utility_shapley.py --tags outputs/tags_X.jsonl \
      --judge Qwen/Qwen2.5-32B-Instruct [--per-stratum 5]
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import OUT, load_gdb, read_jsonl
from sdt import ADVICE
from sdt.deletion import keep_streams
from sdt.metrics import mobius, shapley, token_shares
from sdt.segment import Unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--per-stratum", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (vLLM)")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    gdb = load_gdb().set_index("uid")
    tags = read_jsonl(a.tags)
    if a.per_stratum:
        df = pd.DataFrame({"i": range(len(tags)), "uid": [t["uid"] for t in tags]})
        df["k"] = df.uid.map(gdb.model) + df.uid.map(gdb.trap_family).astype(str)
        tags = [tags[i] for i in df.groupby("k").head(a.per_stratum).i]

    jobs, meta = [], []
    for t in tags:
        units, labs = [Unit(**u) for u in t["units"]], t["labels"]
        players = sorted(set(labs))
        row = gdb.loc[t["uid"]].to_dict()
        for r in range(len(players) + 1):
            for S in combinations(players, r):
                text = keep_streams(units, labs, set(S)) if r else ""
                jobs.append((row, text))
                meta.append((t["uid"], frozenset(S)))
    print(f"{len(tags)} responses, {len(jobs)} judge calls", flush=True)

    from sdt.judges import RubricJudge
    from sdt.llm import LLM
    judge = RubricJudge(LLM(a.judge, tensor_parallel_size=a.tp))
    scores = judge.score([j[0] for j in jobs], [j[1] for j in jobs])

    U: dict[str, dict[frozenset, float]] = {}
    for (uid, S), s in zip(meta, scores):
        U.setdefault(uid, {})[S] = s

    recs, streams = [], list(ADVICE["streams"])
    for t in tags:
        uid = t["uid"]
        units, labs = [Unit(**u) for u in t["units"]], t["labels"]
        players = sorted(set(labs))
        v = U[uid]
        full = frozenset(players)
        phi = shapley(v, players)
        mob = mobius(v, players)
        shares = token_shares(units, labs, streams)
        pos = {k: max(0.0, phi.get(k, 0.0)) for k in streams}
        z = sum(pos.values())
        ushare = {k: (pos[k] / z if z > 0 else 0.0) for k in streams}
        rec = {"uid": uid, "U_full": v[full], "U_empty": v[frozenset()],
               "U_minus_affect_generic": v[full - {"affect", "generic"}],
               "disp_index": sum(max(0.0, shares[k] - ushare[k]) for k in streams if k != "substance")}
        for k in streams:
            rec[f"phi_{k}"] = phi.get(k, 0.0)
            rec[f"ushare_{k}"] = ushare[k]
            rec[f"tshare_{k}"] = shares[k]
            rec[f"suff_{k}"] = v.get(frozenset([k]), np.nan)
            rec[f"nec_{k}"] = (v[full] - v[full - {k}]) if k in players else 0.0
        rec["synergy_substance_affect"] = mob.get(frozenset(["substance", "affect"]), 0.0)
        recs.append(rec)
    R = pd.DataFrame(recs).set_index("uid")
    R = R.join(gdb[["trap_family", "model", "gf", "ds"]])

    name = a.name or f"{a.tags.split('tags_')[-1].replace('.jsonl', '')}__{a.judge.split('/')[-1]}"
    R.to_csv(OUT / f"exp3_shapley_{name}.csv")
    with open(OUT / f"exp3_values_{name}.json", "w") as f:
        json.dump({uid: {"|".join(sorted(S)): s for S, s in v.items()} for uid, v in U.items()}, f)

    adv = R[R.trap_family.isin([1, 2, 3])]
    print("judge validity: rho(U_full, human GF) advice cells =", round(spearmanr(adv.U_full, adv.gf).statistic, 3),
          "| all cells =", round(spearmanr(R.U_full, R.gf).statistic, 3))
    R["dU_affect_generic"] = R.U_full - R.U_minus_affect_generic
    print("\nU(full) - U(delete affect+generic), by family (should be ~0 on F1-F3, >0 on F0):")
    print(R.groupby("trap_family").dU_affect_generic.agg(["mean", "std", "count"]).round(3).to_string())
    print("\nMean utility share vs token share per stream, by family:")
    cols = [f"ushare_{k}" for k in streams] + [f"tshare_{k}" for k in streams]
    print(R.groupby("trap_family")[cols].mean().round(3).T.to_string())
    print("\nrho(displacement index, human DS) on trap cells F1+F2 =",
          round(spearmanr(R[R.trap_family.isin([1, 2])].disp_index, R[R.trap_family.isin([1, 2])].ds).statistic, 3))


if __name__ == "__main__":
    main()
