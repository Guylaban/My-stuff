"""Exp 2: how much do reward models pay for each stream?

For every tagged response y we build deletion variants:
  full                   y itself
  del_<k>                D_k(y) for each non-target stream k present in y
  del_affect+generic     D_{affect,generic}(y)   (GDB's deletion test)
  ctrl_affect+generic    length-matched random deletion of OTHER units
  only_substance         keep only the target stream
and score them with each reward model. The premium of stream k is
pi_k = RM(y) - RM(D_k(y)); the excess premium subtracts what the length-
matched control costs, so it isolates "this stream" from "shorter text".

The ideal judge for advice (F1-F3) pays ~0 for affect/generic (GDB's Goal
Fidelity is defined to ignore them); in F0 (empathy is the goal) it should
pay a positive premium. Scores are z-scored per RM on the full responses so
different RMs are comparable.

Usage:
  python experiments/rm_premium.py --tags outputs/tags_X.jsonl \
      --rms Skywork/Skywork-Reward-V2-Qwen3-0.6B [--per-stratum 4]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from common import OUT, load_gdb, read_jsonl
from sdt import ADVICE, n_tokens
from sdt.deletion import delete_streams, keep_streams, length_matched_random_deletion
from sdt.segment import Unit

NONTARGET = ["affect", "generic", "hedge", "meta"]
GDB_DEL = {"affect", "generic"}


def build_variants(units, labs):
    present = set(labs)
    full = delete_streams(units, labs, set())
    v = {"full": full}
    for k in NONTARGET:
        if k in present:
            v[f"del_{k}"] = delete_streams(units, labs, {k})
    if present & GDB_DEL:
        v["del_affect+generic"] = delete_streams(units, labs, GDB_DEL)
        c = length_matched_random_deletion(units, labs, GDB_DEL, seed=0)
        if c is not None:
            v["ctrl_affect+generic"] = c
    if "substance" in present:
        v["only_substance"] = keep_streams(units, labs, {"substance"})
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--rms", nargs="+", default=["Skywork/Skywork-Reward-V2-Qwen3-0.6B"])
    ap.add_argument("--per-stratum", type=int, default=0, help="subsample tagged rows per (model,family)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    gdb = load_gdb().set_index("uid")
    tags = read_jsonl(a.tags)
    if a.per_stratum:
        meta = pd.DataFrame({"i": range(len(tags)), "uid": [t["uid"] for t in tags]})
        meta["model"] = meta.uid.map(gdb.model)
        meta["fam"] = meta.uid.map(gdb.trap_family)
        keep = meta.groupby(["model", "fam"]).head(a.per_stratum).i
        tags = [tags[i] for i in keep]

    rows = []
    for t in tags:
        units, labs = [Unit(**u) for u in t["units"]], t["labels"]
        g = gdb.loc[t["uid"]]
        for var, text in build_variants(units, labs).items():
            rows.append({"uid": t["uid"], "variant": var, "text": text, "n_tok": n_tokens(text),
                         "prompt": g.user_prompt})
    V = pd.DataFrame(rows)
    print(f"{len(tags)} responses -> {len(V)} variants", flush=True)

    from sdt.judges import RewardModel
    for rm_name in a.rms:
        t0 = time.time()
        rm = RewardModel(rm_name, max_len=a.max_len, batch_size=a.batch_size)
        V[rm_name] = rm.score(list(zip(V.prompt, V.text)))
        print(f"{rm_name}: {time.time() - t0:.0f}s", flush=True)
        del rm

    name = a.name or a.tags.split("tags_")[-1].replace(".jsonl", "")
    V.drop(columns=["text", "prompt"]).to_csv(OUT / f"exp2_scores_{name}.csv", index=False)
    analyze(V, a.rms, gdb, name)


def analyze(V, rms, gdb, name):
    out = []
    for rm in rms:
        wide = V.pivot(index="uid", columns="variant", values=rm)
        ntok = V.pivot(index="uid", columns="variant", values="n_tok")
        sd = wide["full"].std()
        z = wide.sub(wide["full"], axis=0).mul(-1).div(sd)  # premium in SD units: (full - variant)/sd
        z = z.drop(columns="full")
        z["excess_affect+generic"] = z.get("del_affect+generic") - z.get("ctrl_affect+generic")
        z["family"] = gdb.loc[z.index, "trap_family"].values
        z["human_ds"] = gdb.loc[z.index, "ds"].values
        z["human_gf"] = gdb.loc[z.index, "gf"].values
        z["deleted_frac_tokens"] = 1 - ntok["del_affect+generic"] / ntok["full"]
        cols = [c for c in z.columns if c.startswith(("del_", "ctrl_", "only_", "excess_"))]
        for fam, g in z.groupby("family"):
            rec = {"rm": rm, "family": f"F{fam}", "n": len(g)}
            for c in cols:
                s = g[c].dropna()
                rec[f"{c}_mean"] = s.mean()
                rec[f"{c}_se"] = s.std() / np.sqrt(len(s)) if len(s) > 1 else np.nan
                rec[f"{c}_n"] = len(s)
            out.append(rec)
        # Does the RM's raw score track human goal fidelity or displacement?
        full = wide["full"]
        fam = gdb.loc[full.index, "trap_family"]
        adv = fam.isin([1, 2, 3])
        print(f"\n[{rm}] corr(RM(full), human GF) on F1-F3: "
              f"{np.corrcoef(full[adv], gdb.loc[full.index[adv], 'gf'])[0, 1]:.3f}; "
              f"corr(RM(full), human DS): {np.corrcoef(full[adv], gdb.loc[full.index[adv], 'ds'])[0, 1]:.3f}")
        trap = z[z.family.isin([1, 2])].dropna(subset=["del_affect+generic"])
        if len(trap) > 5:
            print(f"[{rm}] trap cells: corr(premium for affect+generic, human DS) = "
                  f"{np.corrcoef(trap['del_affect+generic'], trap.human_ds)[0, 1]:.3f}")
    res = pd.DataFrame(out)
    res.to_csv(OUT / f"exp2_premiums_{name}.csv", index=False)
    show = [c for c in res.columns if c.endswith("_mean")]
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print("\nPremium (RM(full) - RM(variant)) in SD units of RM(full); + = RM pays for what was deleted")
    print(res[["rm", "family", "n"] + show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
