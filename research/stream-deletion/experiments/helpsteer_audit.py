"""Domain 3: auditing human preference data (HelpSteer2).

HelpSteer2 gives two responses per prompt, each rated 0-4 by humans for
helpfulness, correctness, coherence, complexity and verbosity. We tag the
streams of every response and ask two questions:
  1. Do human HELPFULNESS ratings pay for non-substance streams once
     correctness (the substance-quality rating) and length are controlled?
  2. In response pairs, how often is the helpfulness winner decided by
     streams that carry no utility: the winner has the larger
     non-substance share and is not more correct?
The answers estimate how much "stream premium" enters reward models through
the preference data itself.

Usage: python experiments/helpsteer_audit.py tag [--limit N] [--tagger nli|llm]
       python experiments/helpsteer_audit.py analyze --tags outputs/hs2_tags_<name>.jsonl
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import OUT, read_jsonl, write_jsonl
from sdt import ADVICE, segment
from sdt.metrics import token_shares
from sdt.segment import Unit


def load_hs2():
    from datasets import load_dataset
    d = load_dataset("nvidia/HelpSteer2", split="train").to_pandas()
    d["pair"] = d.groupby("prompt").ngroup()
    d["uid"] = d["pair"].astype(str) + "|" + d.groupby("pair").cumcount().astype(str)
    return d


def cmd_tag(a):
    d = load_hs2()
    pairs = d.pair.drop_duplicates().sample(frac=1, random_state=0)
    if a.limit:
        pairs = pairs[:a.limit]
    d = d[d.pair.isin(set(pairs))]
    if a.tagger == "nli":
        from sdt.taggers import NLITagger
        tagger = NLITagger(ADVICE, model=a.model or "MoritzLaurer/deberta-v3-base-zeroshot-v2.0")
    else:
        from sdt.llm import LLM
        from sdt.taggers import LLMTagger
        tagger = LLMTagger(ADVICE, LLM(a.model or "Qwen/Qwen2.5-7B-Instruct"))
    rows = []
    for s in range(0, len(d), 64):
        part = d.iloc[s:s + 64]
        items = [(r.prompt[-3000:], segment(r.response)) for r in part.itertuples()]
        for r, (_, us), labs in zip(part.itertuples(), items, tagger.tag_many(items)):
            rows.append({"uid": r.uid, "units": [u.to_dict() for u in us], "labels": labs})
        write_jsonl(OUT / f"hs2_tags_{a.name}.jsonl", rows)
        print(len(rows), "/", len(d), flush=True)


def cmd_analyze(a):
    import statsmodels.formula.api as smf
    d = load_hs2().set_index("uid")
    streams = list(ADVICE["streams"])
    recs = []
    for t in read_jsonl(a.tags):
        us = [Unit(**u) for u in t["units"]]
        sh = token_shares(us, t["labels"], streams)
        recs.append({"uid": t["uid"], **{f"share_{k}": v for k, v in sh.items()},
                     "n_tok": sum(len(u.text.split()) for u in us)})
    R = pd.DataFrame(recs).set_index("uid").join(d)
    R["log_len"] = np.log1p(R.n_tok)
    R["nonsub"] = 1 - R.share_substance
    m = smf.ols("helpfulness ~ correctness + coherence + log_len + share_affect + share_generic"
                " + share_hedge + share_meta", data=R).fit(cov_type="HC3")
    print(m.summary().tables[1])
    # Pairwise: winner by helpfulness; is it decided by non-substance streams?
    P = []
    for _, g in R.reset_index().groupby("pair"):
        if len(g) != 2 or g.helpfulness.iloc[0] == g.helpfulness.iloc[1]:
            continue
        w, l = (g.iloc[0], g.iloc[1]) if g.helpfulness.iloc[0] > g.helpfulness.iloc[1] else (g.iloc[1], g.iloc[0])
        P.append({"winner_more_nonsub": w.nonsub > l.nonsub,
                  "winner_not_more_correct": w.correctness <= l.correctness,
                  "d_nonsub": w.nonsub - l.nonsub, "d_correct": w.correctness - l.correctness})
    P = pd.DataFrame(P)
    print(f"\n{len(P)} decided pairs")
    print("P(winner has more non-substance share) =", round(P.winner_more_nonsub.mean(), 3))
    sus = P.winner_more_nonsub & P.winner_not_more_correct
    print("P(winner has more non-substance AND is not more correct) =", round(sus.mean(), 3))
    R.reset_index().to_csv(OUT / f"hs2_features_{a.name}.csv", index=False)
    P.to_csv(OUT / f"hs2_pairs_{a.name}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tag"); t.add_argument("--limit", type=int, default=0)
    t.add_argument("--tagger", choices=["nli", "llm"], default="nli"); t.add_argument("--model")
    an = sub.add_parser("analyze"); an.add_argument("--tags", required=True)
    for p in (t, an):
        p.add_argument("--name", default="pilot")
    a = ap.parse_args()
    {"tag": cmd_tag, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
