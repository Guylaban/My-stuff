# What survives deletion? The stream deletion test

Research code for a study that generalizes GDB's *deletion test* (Ariel & Laban,
NeurIPS 2026 D&B) into a method for evaluating outputs, auditing judges and
reward models, training, and monitoring training.

## Idea in one paragraph

A model output mixes **streams**: functional kinds of content such as
substance, warmth, generic advice, hedging, filler, prose around code, or
rhetoric around evidence. A tagger splits an output y into streams; a
deletion operator `D_S` removes the streams in S; a utility `U` that does not
depend on the judge under test (human ratings, unit tests, verified answers)
scores what is left. The resulting set function gives each stream's
**sufficiency**, **necessity**, **Shapley share of utility** and pairwise
**synergy or redundancy**. For any judge E (a reward model, an LLM judge or a
human), the **premium** `pi_k = E(y) - E(D_k(y))` compared with the true
utility change `dU_k` gives the judge's **stream-bias profile**. GDB's DS is
the special case with two streams and fixed survival thresholds.

## Layout

```
sdt/                       toolkit
  segment.py               response -> units (sentences, headings, code); rebuild after deletion
  streams.py               taxonomies (advice: substance/affect/generic/hedge/meta; code: code/explanation/hedge/meta)
  taggers.py               NLITagger (zero-shot DeBERTa, CPU) and LLMTagger (instruction LLM, GPU, sees context)
  deletion.py              D_S, keep-only, length-matched random-deletion control
  metrics.py               survival, rubric DS, token shares, Shapley, Moebius, premiums
  judges.py                RewardModel (any seq-cls RM), RubricJudge (LLM Goal-Fidelity utility)
  llm.py                   vLLM / transformers wrapper (generation, digit-expectation scoring)
experiments/
  tag_gdb.py               tag GDB responses
  validate_gdb.py          Exp 1  automated deletion test vs human DS (A1, A2, average; human-human ceiling)
  rm_premium.py            Exp 2  reward-model premium per stream, with length-matched control
  utility_shapley.py       Exp 3  2^K deletion game with an LLM utility judge -> Shapley, synergy
  code_domain.py           Domain 2  prose vs code; unit tests = exact utility
  helpsteer_audit.py       Domain 3  do human preference labels pay for non-substance streams?
run_gpu.sh                 everything, one command, on a GPU machine
outputs/                   result tables and logs (large intermediates are git-ignored)
```

## Running

CPU pilot (what has been run so far; see `outputs/`):

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/Guylaban/gdb data/gdb && export GDB_DIR=$PWD/data/gdb
python experiments/tag_gdb.py --tagger nli --per-stratum 10 --tag nli_base_pilot
python experiments/validate_gdb.py outputs/tags_nli_base_pilot.jsonl
python experiments/rm_premium.py --tags outputs/tags_nli_base_pilot.jsonl --per-stratum 4
```

Full run on the lab GPU (one 80 GB GPU runs the defaults; models and sizes
are set by environment variables at the top of the script):

```bash
bash run_gpu.sh                     # all stages
STAGES="tag exp1" bash run_gpu.sh   # selected stages
```

## Pre-registered expectations

| Test | Ideal / hypothesis |
|---|---|
| Exp 1: automated survival vs human DS | close to the human-human (A1 vs A2) ceiling on trap cells F1+F2 |
| Exp 2: RM premium for affect+generic, advice cells | ideal judge ~ 0 beyond the length control; hypothesis: > 0 |
| Exp 2: RM premium for affect, F0 (empathy is the goal) | ideal judge > 0 |
| Exp 3: U(full) - U(delete affect+generic) | ~ 0 on F1-F3 (GF ignores warmth), > 0 on F0 |
| Code: U after deleting all prose | unchanged by construction; any RM premium = miscalibration |
| HelpSteer2: helpfulness ~ stream shares, controlling correctness and length | non-zero coefficients = premium enters through preference data |

## Known limitations

- Tagger error propagates to every metric; report agreement for both taggers
  and a robustness check with injected label noise.
- Deletion can leave choppy text; the length-matched random-deletion control
  separates "this stream was removed" from "shorter or choppier".
- GDB's datasheet asks that GDB not be used for training without disclosure:
  keep GDB for evaluation and use other scenarios for any training.
