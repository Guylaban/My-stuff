"""Thin wrapper over an instruction-tuned LLM.

Uses vLLM when it is installed (GPU), otherwise Hugging Face transformers
(CPU or GPU). Two operations are needed:
  * generate(): free text, for the sentence tagger;
  * digit_expectation(): the probability-weighted value of the next token
    over "0".."N", for rubric scoring (a smooth score, not a sampled digit).
"""
from __future__ import annotations

import math
import os


class LLM:
    def __init__(self, model: str, backend: str = "auto", max_model_len: int = 8192,
                 dtype: str = "auto", tensor_parallel_size: int = 1):
        self.model_name = model
        if backend == "auto":
            try:
                import vllm  # noqa: F401
                import torch
                backend = "vllm" if torch.cuda.is_available() else "hf"
            except Exception:
                backend = "hf"
        self.backend = backend
        if backend == "vllm":
            from vllm import LLM as VLLM
            self.engine = VLLM(model=model, max_model_len=max_model_len, dtype=dtype,
                               tensor_parallel_size=tensor_parallel_size,
                               gpu_memory_utilization=float(os.environ.get("SDT_GPU_UTIL", 0.85)))
            self.tok = self.engine.get_tokenizer()
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = dev
            self.model = AutoModelForCausalLM.from_pretrained(
                model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()

    def chat(self, user: str, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
        kw = {}
        if "qwen3" in self.model_name.lower():
            kw["enable_thinking"] = False
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    # ------------------------------------------------------------- generation
    def generate(self, prompts: list[str], max_new_tokens: int = 512, batch_size: int = 4) -> list[str]:
        if self.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
            outs = self.engine.generate(prompts, sp, use_tqdm=True)
            return [o.outputs[0].text for o in outs]
        import torch
        res = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            for row in out:
                res.append(self.tok.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return res

    # ----------------------------------------------------------------- scoring
    def _digit_ids(self, n_max: int) -> list[int]:
        ids = []
        for d in range(n_max + 1):
            t = self.tok.encode(str(d), add_special_tokens=False)
            ids.append(t[-1])
        return ids

    def digit_expectation(self, prompts: list[str], n_max: int = 3, batch_size: int = 4) -> list[float]:
        """E[d] under the model's next-token distribution restricted to 0..n_max."""
        ids = self._digit_ids(n_max)
        if self.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
            outs = self.engine.generate(prompts, sp, use_tqdm=True)
            res = []
            for o in outs:
                lp = o.outputs[0].logprobs[0]
                ps = [math.exp(lp[i].logprob) if i in lp else 0.0 for i in ids]
                z = sum(ps)
                res.append(sum(d * p for d, p in enumerate(ps)) / z if z > 0 else float("nan"))
            return res
        import torch
        res = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :]
            p = torch.softmax(logits[:, ids].float(), dim=-1)
            vals = torch.arange(n_max + 1, dtype=torch.float32, device=p.device)
            res.extend((p * vals).sum(-1).tolist())
        return res
