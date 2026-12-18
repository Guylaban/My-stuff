#!/usr/bin/env bash
# Full stream-deletion experiments on a GPU machine.
#   bash run_gpu.sh            # everything
#   STAGES="tag exp1" bash run_gpu.sh
# Needs: Python 3.10+, CUDA GPU(s). One 80 GB GPU runs all defaults (the 32B
# models are 4-bit AWQ, ~20 GB). On a 24 GB GPU set
# EXP1_TAGGERS="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct-AWQ" and
# JUDGE=Qwen/Qwen2.5-14B-Instruct-AWQ.
set -euo pipefail
cd "$(dirname "$0")"

TAGGER_LLM=${TAGGER_LLM:-Qwen/Qwen2.5-7B-Instruct}          # tagger for exp2/exp3/code/hs2
# Exp 1 replication: the same responses tagged by taggers of increasing strength.
EXP1_TAGGERS=${EXP1_TAGGERS:-"Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-32B-Instruct-AWQ"}  # add Qwen/Qwen2.5-72B-Instruct-AWQ on >=80 GB
TAGGER_TP=${TAGGER_TP:-1}                                    # >1 splits a tagger across GPUs
JUDGE=${JUDGE:-Qwen/Qwen2.5-32B-Instruct-AWQ}
JUDGE_TP=${JUDGE_TP:-1}
RMS=${RMS:-"Skywork/Skywork-Reward-V2-Qwen3-0.6B Skywork/Skywork-Reward-V2-Qwen3-1.7B Skywork/Skywork-Reward-V2-Qwen3-4B Skywork/Skywork-Reward-V2-Qwen3-8B Skywork/Skywork-Reward-V2-Llama-3.1-8B Ray2333/GRM-Llama3.2-3B-rewardmodel-ft"}
CODE_MODELS=${CODE_MODELS:-"Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct allenai/OLMo-2-1124-7B-Instruct microsoft/Phi-3.5-mini-instruct"}
SHAPLEY_PER_STRATUM=${SHAPLEY_PER_STRATUM:-8}   # 8 x 72 cells = 576 responses x <=32 subsets
HS2_PAIRS=${HS2_PAIRS:-3000}
STAGES=${STAGES:-"setup tag exp1 exp2 exp3 code hs2"}
export GDB_DIR=${GDB_DIR:-$PWD/data/gdb}
TAGS=outputs/tags_llm_${TAGGER_LLM##*/}.jsonl

has() { [[ " $STAGES " == *" $1 "* ]]; }

if has setup; then
  pip install -q -r requirements.txt
  pip install -q vllm || echo "vLLM install failed: falling back to transformers (slower)"
  [ -d "$GDB_DIR" ] || git clone --depth 1 https://github.com/Guylaban/gdb "$GDB_DIR"
fi

if has tag; then   # stream tags for all 4,134 GDB responses, one file per tagger
  for M in $(echo "$EXP1_TAGGERS $TAGGER_LLM" | tr ' ' '\n' | awk '!seen[$0]++'); do
    [ -s "outputs/tags_llm_${M##*/}.jsonl" ] && [ "$(wc -l < outputs/tags_llm_${M##*/}.jsonl)" -ge 4134 ] && continue
    python experiments/tag_gdb.py --tagger llm --model "$M" --chunk 512 --tp "$TAGGER_TP"
  done
  python experiments/tag_gdb.py --tagger nli --chunk 512 --tag nli_base_full
fi

if has exp1; then  # automated deletion test vs human DS, per tagger strength
  python experiments/validate_gdb.py outputs/tags_nli_base_full.jsonl | tee outputs/exp1_nli_base_full.log
  for M in $EXP1_TAGGERS; do
    python experiments/validate_gdb.py "outputs/tags_llm_${M##*/}.jsonl" | tee "outputs/exp1_${M##*/}.log"
  done
  python experiments/compare_taggers.py outputs/tags_nli_base_full.jsonl $(for M in $EXP1_TAGGERS; do echo "outputs/tags_llm_${M##*/}.jsonl"; done) | tee outputs/exp1_tagger_comparison.log
fi

if has exp2; then  # reward-model stream premiums on GDB
  python experiments/rm_premium.py --tags "$TAGS" --rms $RMS --batch-size 16 | tee outputs/exp2.log
fi

if has exp3; then  # judge utility, full 2^K deletion game, Shapley
  python experiments/utility_shapley.py --tags "$TAGS" --judge "$JUDGE" --tp "$JUDGE_TP" \
      --per-stratum "$SHAPLEY_PER_STRATUM" | tee outputs/exp3.log
fi

if has code; then  # prose vs code, unit-test utility
  python experiments/code_domain.py generate --models $CODE_MODELS --name gpu
  python experiments/code_domain.py tag --responses outputs/code_responses_gpu.jsonl --tagger llm --model "$TAGGER_LLM" --name gpu
  python experiments/code_domain.py utility --tags outputs/code_tags_gpu.jsonl --name gpu | tee outputs/code_utility.log
  python experiments/code_domain.py rm --tags outputs/code_tags_gpu.jsonl --rms $RMS --batch-size 16 --name gpu | tee outputs/code_rm.log
fi

if has hs2; then   # preference-data audit
  python experiments/helpsteer_audit.py tag --tagger llm --model "$TAGGER_LLM" --limit "$HS2_PAIRS" --name gpu
  python experiments/helpsteer_audit.py analyze --tags outputs/hs2_tags_gpu.jsonl --name gpu | tee outputs/hs2.log
fi
echo "done; results in outputs/"
