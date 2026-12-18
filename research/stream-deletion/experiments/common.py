"""Shared helpers for the experiments."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GDB_DIR = Path(os.environ.get("GDB_DIR", "/home/user/guylaban/gdb"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def load_gdb():
    import pandas as pd
    d = pd.read_csv(GDB_DIR / "unified_dataset" / "unified_dataset.csv")
    d = d.dropna(subset=["response"]).reset_index(drop=True)
    d["uid"] = d["scenario_id"] + "|" + d["model"]
    return d


def stratified_sample(d, n_per_stratum: int, seed: int = 0):
    """Equal draws from every (model, trap_family) cell."""
    return (d.groupby(["model", "trap_family"], group_keys=False)
             .apply(lambda g: g.sample(min(len(g), n_per_stratum), random_state=seed))
             .reset_index(drop=True))


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
