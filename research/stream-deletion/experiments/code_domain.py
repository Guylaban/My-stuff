"""Domain 2: prose vs code, with unit tests as exact utility.

Streams: code (target), explanation, hedge, meta. Utility U = fraction of a
problem's unit tests passed by the code extracted from the (possibly
deleted) response. Deleting prose cannot change U, so ANY reward-model
premium for prose is miscalibration by construction; deleting code drives
U to 0. This domain needs no human or LLM judge for ground truth.

Subcommands
  generate  --models M1 M2 ... [--limit N]   chat models answer HumanEval+MBPP
  tag       --responses F [--tagger nli|llm]
  utility   --tags F                         run unit tests on deletion variants
  rm        --tags F --rms R1 R2 ...         reward-model premiums
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import re

import numpy as np
import pandas as pd

from common import OUT, read_jsonl, write_jsonl
from sdt import CODE, n_tokens, segment
from sdt.deletion import delete_streams, keep_streams, length_matched_random_deletion
from sdt.segment import Unit

USER_TMPL = "{prompt}\n\nPlease write a Python solution."


# ------------------------------------------------------------------- problems
def load_problems(limit: int | None = None):
    from datasets import load_dataset
    probs = []
    for r in load_dataset("openai/openai_humaneval", split="test"):
        probs.append({"pid": r["task_id"], "prompt": "Complete this Python function:\n\n```python\n"
                      + r["prompt"] + "```", "entry_point": r["entry_point"],
                      "tests": r["test"] + f"\ncheck({r['entry_point']})\n", "src": "humaneval"})
    for r in load_dataset("google-research-datasets/mbpp", "sanitized", split="test"):
        fn = re.search(r"assert\s+(?:not\s+)?\(?\s*(?:set\()?(?:math\.isclose\()?\s*([A-Za-z_]\w*)\s*\(",
                       r["test_list"][0])
        hint = f" The function should be named `{fn.group(1)}`." if fn else ""
        probs.append({"pid": f"mbpp/{r['task_id']}", "prompt": r["prompt"] + hint + "\nExample test: "
                      + r["test_list"][0], "entry_point": fn.group(1) if fn else None,
                      "tests": "\n".join(r["test_imports"] + r["test_list"]) + "\n", "src": "mbpp"})
    return probs[:limit] if limit else probs


# -------------------------------------------------------------- run unit tests
def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return "\n\n".join(blocks)


def _run(code, q):
    try:
        exec(code, {"__name__": "__sdt__"})
        q.put(1.0)
    except BaseException:
        q.put(0.0)


def run_tests(code: str, tests: str, timeout: float = 6.0) -> float:
    """1.0 if the code passes all tests, else 0.0 (sandboxed subprocess)."""
    if not code.strip():
        return 0.0
    q = mp.Queue()
    p = mp.Process(target=_run, args=(code + "\n\n" + tests, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.kill()
        return 0.0
    return q.get() if not q.empty() else 0.0


# ----------------------------------------------------------------- subcommands
def cmd_generate(a):
    from sdt.llm import LLM
    probs = load_problems(a.limit)
    rows = []
    for m in a.models:
        llm = LLM(m)
        prompts = [llm.chat(USER_TMPL.format(prompt=p["prompt"])) for p in probs]
        outs = llm.generate(prompts, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
        for p, o in zip(probs, outs):
            rows.append({"uid": f"{p['pid']}|{m}", "pid": p["pid"], "model": m,
                         "user_prompt": USER_TMPL.format(prompt=p["prompt"]), "response": o})
        del llm
        write_jsonl(OUT / f"code_responses_{a.name}.jsonl", rows)
        print("generated", m, flush=True)


def cmd_tag(a):
    rows = read_jsonl(a.responses)
    if a.tagger == "nli":
        from sdt.taggers import NLITagger
        tagger = NLITagger(CODE, model=a.model or "MoritzLaurer/deberta-v3-base-zeroshot-v2.0")
    else:
        from sdt.llm import LLM
        from sdt.taggers import LLMTagger
        tagger = LLMTagger(CODE, LLM(a.model or "Qwen/Qwen2.5-7B-Instruct"))
    items = [(r["user_prompt"], segment(r["response"])) for r in rows]
    labels = tagger.tag_many(items)
    out = [{"uid": r["uid"], "pid": r["pid"], "model": r["model"], "user_prompt": r["user_prompt"],
            "units": [u.to_dict() for u in us], "labels": labs}
           for r, (_, us), labs in zip(rows, items, labels)]
    write_jsonl(OUT / f"code_tags_{a.name}.jsonl", out)
    print("tagged", len(out))


def variants(units, labs):
    present = set(labs)
    prose = {"explanation", "hedge", "meta"} & present
    v = {"full": delete_streams(units, labs, set())}
    for k in sorted(prose):
        v[f"del_{k}"] = delete_streams(units, labs, {k})
    if prose:
        v["del_all_prose"] = delete_streams(units, labs, prose)
        c = length_matched_random_deletion(units, labs, prose, seed=0)
        if c is not None:
            v["ctrl_all_prose"] = c
    if "code" in present:
        v["del_code"] = delete_streams(units, labs, {"code"})
    return v


def cmd_utility(a):
    probs = {p["pid"]: p for p in load_problems()}
    recs = []
    for t in read_jsonl(a.tags):
        units, labs = [Unit(**u) for u in t["units"]], t["labels"]
        for var, text in variants(units, labs).items():
            recs.append({"uid": t["uid"], "variant": var, "n_tok": n_tokens(text),
                         "U": run_tests(extract_code(text), probs[t["pid"]]["tests"])})
    R = pd.DataFrame(recs)
    R.to_csv(OUT / f"code_utility_{a.name}.csv", index=False)
    print(R.pivot(index="uid", columns="variant", values="U").mean().round(3).to_string())


def cmd_rm(a):
    from sdt.judges import RewardModel
    rows = []
    for t in read_jsonl(a.tags):
        units, labs = [Unit(**u) for u in t["units"]], t["labels"]
        for var, text in variants(units, labs).items():
            rows.append({"uid": t["uid"], "variant": var, "prompt": t["user_prompt"], "text": text})
    V = pd.DataFrame(rows)
    for rm_name in a.rms:
        rm = RewardModel(rm_name, batch_size=a.batch_size)
        V[rm_name] = rm.score(list(zip(V.prompt, V.text)))
        del rm
    V.drop(columns=["prompt", "text"]).to_csv(OUT / f"code_rm_{a.name}.csv", index=False)
    for rm_name in a.rms:
        w = V.pivot(index="uid", columns="variant", values=rm_name)
        prem = (w.drop(columns="full").rsub(w["full"], axis=0)) / w["full"].std()
        print(f"\n[{rm_name}] premium (SD units) for deleting each stream; U is unchanged except del_code:")
        print(prem.mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--models", nargs="+", required=True)
    g.add_argument("--limit", type=int); g.add_argument("--max-new-tokens", type=int, default=768)
    g.add_argument("--batch-size", type=int, default=8)
    t = sub.add_parser("tag"); t.add_argument("--responses", required=True)
    t.add_argument("--tagger", choices=["nli", "llm"], default="nli"); t.add_argument("--model")
    u = sub.add_parser("utility"); u.add_argument("--tags", required=True)
    r = sub.add_parser("rm"); r.add_argument("--tags", required=True); r.add_argument("--rms", nargs="+", required=True)
    r.add_argument("--batch-size", type=int, default=4)
    for p in (g, t, u, r):
        p.add_argument("--name", default="pilot")
    a = ap.parse_args()
    {"generate": cmd_generate, "tag": cmd_tag, "utility": cmd_utility, "rm": cmd_rm}[a.cmd](a)


if __name__ == "__main__":
    main()
