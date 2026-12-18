"""Step 1: segment every GDB response and tag each unit with a stream.

CPU pilot:  python experiments/tag_gdb.py --tagger nli --per-stratum 10
GPU full:   python experiments/tag_gdb.py --tagger llm --model Qwen/Qwen2.5-7B-Instruct
"""
from __future__ import annotations

import argparse
import time

from common import OUT, load_gdb, stratified_sample, write_jsonl
from sdt import ADVICE, segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tagger", choices=["nli", "llm"], default="nli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--per-stratum", type=int, default=0, help="0 = all responses")
    ap.add_argument("--uids", default=None, help="file with uids to tag (one per line)")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--tag", default=None, help="output name suffix")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size for the LLM tagger (vLLM)")
    a = ap.parse_args()

    d = load_gdb()
    if a.uids:
        keep = set(open(a.uids).read().split())
        d = d[d.uid.isin(keep)].reset_index(drop=True)
    elif a.per_stratum:
        d = stratified_sample(d, a.per_stratum)
    print(f"{len(d)} responses", flush=True)

    if a.tagger == "nli":
        from sdt.taggers import NLITagger
        model = a.model or "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
        tagger = NLITagger(ADVICE, model=model)
    else:
        from sdt.llm import LLM
        from sdt.taggers import LLMTagger
        model = a.model or "Qwen/Qwen2.5-7B-Instruct"
        tagger = LLMTagger(ADVICE, LLM(model, max_model_len=16384, tensor_parallel_size=a.tp))
    name = a.tag or f"{a.tagger}_{model.split('/')[-1]}"
    out_path = OUT / f"tags_{name}.jsonl"

    rows, t0 = [], time.time()
    for s in range(0, len(d), a.chunk):
        part = d.iloc[s:s + a.chunk]
        items = [(r.user_prompt, segment(r.response)) for r in part.itertuples()]
        labels = tagger.tag_many(items)
        for r, (_, units), labs in zip(part.itertuples(), items, labels):
            rows.append({"uid": r.uid, "units": [u.to_dict() for u in units], "labels": labs})
        write_jsonl(out_path, rows)
        print(f"{len(rows)}/{len(d)} tagged, {time.time() - t0:.0f}s", flush=True)
    if hasattr(tagger, "parse_failures"):
        print("LLM parse failures:", tagger.parse_failures)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
