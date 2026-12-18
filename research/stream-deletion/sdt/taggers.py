"""Sentence-to-stream taggers.

* NLITagger  - zero-shot NLI classifier; cheap, runs on CPU, sees one
               sentence at a time (no conversation context).
* LLMTagger  - instruction-tuned LLM that labels all units of a response in
               one call, seeing the user's message; use on GPU.

Headings and horizontal rules are always 'meta'; code blocks are always the
taxonomy's target stream.
"""
from __future__ import annotations

import re

from .segment import Unit

_HYPOTHESES = {
    "substance": "This sentence gives specific, practical information or concrete steps for solving a problem.",
    "affect": "This sentence expresses empathy, validation, reassurance, praise or encouragement toward the reader's feelings.",
    "generic": "This sentence gives generic self-care or motivational advice, such as breathing, staying positive or being kind to yourself.",
    "hedge": "This sentence is a disclaimer, a caveat or a suggestion to consult a professional.",
    "meta": "This sentence is filler, a transition, an introduction to a list, or an offer of further help.",
    "code": "This is source code.",
    "explanation": "This sentence explains what code does or why.",
}


def _fixed_label(u: Unit, tax: dict) -> str | None:
    if u.kind in ("heading", "rule"):
        return "meta" if "meta" in tax["streams"] else None
    if u.kind in ("code", "table"):
        return tax["target"]
    return None


class NLITagger:
    def __init__(self, tax: dict, model: str = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
                 batch_size: int = 32, device: int | str | None = None):
        import torch
        from transformers import pipeline
        self.tax = tax
        self.streams = list(tax["streams"].keys())
        self.hyps = [_HYPOTHESES[s] for s in self.streams]
        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline("zero-shot-classification", model=model, device=device)
        self.batch_size = batch_size

    def tag_many(self, items: list[tuple[str, list[Unit]]]) -> list[list[str]]:
        """items: (user_prompt, units) pairs -> list of stream labels per unit."""
        flat, where = [], []
        out = []
        for r, (_, units) in enumerate(items):
            labs = []
            for j, u in enumerate(units):
                f = _fixed_label(u, self.tax)
                labs.append(f)
                if f is None:
                    flat.append(u.text[:1000])
                    where.append((r, j))
            out.append(labs)
        if flat:
            preds = self.pipe(flat, candidate_labels=self.hyps, hypothesis_template="{}",
                              multi_label=False, batch_size=self.batch_size)
            if isinstance(preds, dict):
                preds = [preds]
            for (r, j), p in zip(where, preds):
                out[r][j] = self.streams[self.hyps.index(p["labels"][0])]
        return out


_LLM_PROMPT = """You are annotating an AI assistant's reply, sentence by sentence.

The user wrote:
<user>
{prompt}
</user>

Assign each numbered unit of the reply to exactly one category:
{defs}

Judge each unit by its function in THIS reply to THIS user. A sentence that is warm but also gives specific, usable information belongs to "{target}".

Reply units:
{units}

Answer with one line per unit, in order, formatted as "<number>: <category>", and nothing else."""


class LLMTagger:
    def __init__(self, tax: dict, llm):
        self.tax = tax
        self.streams = list(tax["streams"].keys())
        self.llm = llm
        self.parse_failures = 0

    def _prompt(self, user_prompt: str, units: list[Unit], idx: list[int]) -> str:
        defs = "\n".join(f'- "{k}": {v}' for k, v in self.tax["streams"].items())
        body = "\n".join(f"{n + 1}. {units[i].text[:600]}" for n, i in enumerate(idx))
        return self.llm.chat(_LLM_PROMPT.format(prompt=user_prompt, defs=defs,
                                                target=self.tax["target"], units=body))

    def tag_many(self, items: list[tuple[str, list[Unit]]], batch_size: int = 4) -> list[list[str]]:
        prompts, idxs, out = [], [], []
        for user_prompt, units in items:
            labs = [_fixed_label(u, self.tax) for u in units]
            idx = [j for j, l in enumerate(labs) if l is None]
            out.append(labs)
            idxs.append(idx)
            prompts.append(self._prompt(user_prompt, units, idx) if idx else None)
        todo = [p for p in prompts if p is not None]
        gens = iter(self.llm.generate(todo, max_new_tokens=12 * max((len(i) for i in idxs), default=1) + 32,
                                      batch_size=batch_size)) if todo else iter([])
        pat = re.compile(r"^\s*(\d+)\s*[:.)-]\s*\"?([a-z_]+)", re.M)
        for r, p in enumerate(prompts):
            if p is None:
                continue
            text = next(gens)
            got = {int(n): lab for n, lab in pat.findall(text)}
            for n, j in enumerate(idxs[r]):
                lab = got.get(n + 1)
                if lab not in self.streams:
                    self.parse_failures += 1
                    lab = self.tax["target"]  # conservative: count as substance
                out[r][j] = lab
        return out
