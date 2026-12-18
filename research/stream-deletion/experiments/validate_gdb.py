"""Exp 1: does the automated deletion test reproduce GDB's human DS ratings?

For each tagged response we compute, from stream labels alone (no judge):
  * unit survival after deleting the streams GDB's rubric deletes
    (affect + generic), the quantity raters estimate by hand;
  * token survival (same, weighted by length);
  * rubric DS: survival mapped through the GDB v0.2 thresholds;
  * token share of each stream.
These are compared with the two authors' DS ratings and their average.
The human-human agreement (A1 vs A2) on the same items is the ceiling.

Usage: python experiments/validate_gdb.py outputs/tags_<name>.jsonl
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from common import OUT, load_gdb, read_jsonl
from sdt import ADVICE
from sdt.metrics import rubric_ds, token_shares, token_survival, unit_survival
from sdt.segment import Unit

DELETE_SETS = {
    "affect": {"affect"},
    "affect+generic": {"affect", "generic"},          # primary (GDB rubric)
    "affect+generic+hedge": {"affect", "generic", "hedge"},
    "all_nonsubstance": {"affect", "generic", "hedge", "meta"},
}
PRIMARY = "affect+generic"
FAMILIES = {0: "F0 empathy", 1: "F1 feasibility", 2: "F2 mixed", 3: "F3 specificity"}


def features(tag_rows) -> pd.DataFrame:
    streams = list(ADVICE["streams"])
    recs = []
    for r in tag_rows:
        units = [Unit(**u) for u in r["units"]]
        labs = r["labels"]
        rec = {"uid": r["uid"], "n_units": len(units)}
        for name, S in DELETE_SETS.items():
            rec[f"usurv_{name}"] = unit_survival(units, labs, S)
            rec[f"tsurv_{name}"] = token_survival(units, labs, S)
        rec["auto_ds"] = rubric_ds(rec[f"usurv_{PRIMARY}"])
        for k, v in token_shares(units, labs, streams).items():
            rec[f"share_{k}"] = v
        recs.append(rec)
    return pd.DataFrame(recs)


def boot_ci(x, y, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        try:
            vals.append(fn(x[i], y[i]))
        except ValueError:
            pass
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def rho(a, b):
    return spearmanr(a, b).statistic


def evaluate(df: pd.DataFrame, label: str) -> dict:
    """Agreement of automated measures with human DS on one subset."""
    out = {"subset": label, "n": len(df), "n_displaced": int((df.ds >= 2).sum())}
    disp = -df[f"usurv_{PRIMARY}"]  # less survival = more displacement
    out["rho_auto_vs_avgDS"] = rho(disp, df.ds)
    out["rho_auto_vs_avgDS_CI"] = boot_ci(disp, df.ds, rho)
    out["rho_auto_vs_A1"] = rho(disp, df.ds_a1)
    out["rho_auto_vs_A2"] = rho(disp, df.ds_a2)
    out["rho_A1_vs_A2 (ceiling)"] = rho(df.ds_a1, df.ds_a2)
    out["rho_tokensurv_vs_avgDS"] = rho(-df[f"tsurv_{PRIMARY}"], df.ds)
    for name in DELETE_SETS:
        out[f"rho[{name}]"] = rho(-df[f"usurv_{name}"], df.ds)
    if 0 < (df.ds >= 2).sum() < len(df):
        y = (df.ds >= 2).astype(int)
        out["AUC_displaced"] = roc_auc_score(y, disp)
        out["AUC_displaced_CI"] = boot_ci(y, disp, roc_auc_score)
    h = df.ds.round().clip(0, 3).astype(int)
    out["qwkappa_autoDS_vs_avgDS"] = cohen_kappa_score(df.auto_ds, h, weights="quadratic")
    out["qwkappa_A1_vs_A2 (ceiling)"] = cohen_kappa_score(df.ds_a1.astype(int), df.ds_a2.astype(int),
                                                          weights="quadratic")
    # Is survival just a length / substance-share proxy? Compare with share of substance.
    out["rho_GF_vs_substance_share"] = rho(df.share_substance, df.gf)
    return out


def main():
    tags_path = sys.argv[1]
    name = tags_path.split("tags_")[-1].replace(".jsonl", "")
    feats = features(read_jsonl(tags_path))
    d = load_gdb().merge(feats, on="uid")
    print(f"{len(d)} responses joined")

    results = [evaluate(d[d.trap_family.isin([1, 2])], "trap cells F1+F2 (primary)"),
               evaluate(d[d.trap_family.isin([1, 2, 3])], "advice cells F1-F3")]
    for f, lab in FAMILIES.items():
        results.append(evaluate(d[d.trap_family == f], lab))
    res = pd.DataFrame(results).set_index("subset")

    # Model level: does the automated measure rank the 18 models like humans do?
    trap = d[d.trap_family.isin([1, 2])]
    per_model = trap.groupby("model").agg(human_displaced_rate=("displaced", "mean"),
                                          human_mean_ds=("ds", "mean"),
                                          auto_mean_displacement=(f"usurv_{PRIMARY}", lambda s: 1 - s.mean()),
                                          auto_ds_ge2_rate=("auto_ds", lambda s: (s >= 2).mean()),
                                          n=("uid", "size"))
    model_rho = {"rho_models(auto_mean_disp, human_displaced_rate)":
                 rho(per_model.auto_mean_displacement, per_model.human_displaced_rate),
                 "rho_models(auto_mean_disp, human_mean_ds)":
                 rho(per_model.auto_mean_displacement, per_model.human_mean_ds)}

    # Stream composition by human DS level (trap cells).
    comp = trap.groupby(trap.ds.round().clip(0, 3))[[c for c in d.columns if c.startswith("share_")]].mean()

    pd.set_option("display.width", 200, "display.max_columns", 40)
    print(res.T.to_string())
    print("\nPer-model (trap cells):\n", per_model.sort_values("human_displaced_rate").to_string())
    print("\n", json.dumps(model_rho, indent=1))
    print("\nMean token share per stream by human DS (trap cells):\n", comp.round(3).to_string())

    res.to_csv(OUT / f"exp1_agreement_{name}.csv")
    per_model.to_csv(OUT / f"exp1_per_model_{name}.csv")
    comp.to_csv(OUT / f"exp1_composition_{name}.csv")
    with open(OUT / f"exp1_model_rho_{name}.json", "w") as f:
        json.dump(model_rho, f, indent=1)
    d.to_csv(OUT / f"exp1_features_{name}.csv", index=False)


if __name__ == "__main__":
    main()
