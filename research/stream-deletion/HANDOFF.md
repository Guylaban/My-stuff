# Handoff: run the stream-deletion experiments on the lab GPU

For a Claude Code session on Guy's personal computer, which reaches the lab
GPU over Tailscale + SSH. The code and design are in `README.md`; this file
is only the run procedure.

## 0. Ask Guy for the SSH target
`<user>@<tailscale-host>` or an alias from `~/.ssh/config`. Check it works
without a password: `ssh -o BatchMode=yes <target> nvidia-smi`.

## 1. Set up on the lab machine (once)
```bash
ssh <target> '
  set -e
  cd ~ && [ -d my-stuff ] || git clone https://github.com/guylaban/my-stuff
  cd my-stuff && git fetch origin && git checkout claude/jolly-rubin-75h7eh && git pull
  cd research/stream-deletion
  python3 -m venv .venv && . .venv/bin/activate && pip install -U pip
  nvidia-smi --query-gpu=name,memory.total --format=csv'
```
Pick sizes from the GPU memory:
- 80 GB or more: defaults; for the strongest replication add the 72B tagger:
  `EXP1_TAGGERS="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-32B-Instruct-AWQ Qwen/Qwen2.5-72B-Instruct-AWQ"`;
- 40-48 GB: defaults (the 32B models are 4-bit AWQ, about 20 GB);
- 24 GB: `EXP1_TAGGERS="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct-AWQ"`,
  `JUDGE=Qwen/Qwen2.5-14B-Instruct-AWQ`, and drop the 8B reward models from `RMS`.

## 2. Run inside tmux, so a laptop disconnect does not stop it
```bash
ssh <target> 'cd ~/my-stuff/research/stream-deletion && tmux new -d -s sdt \
  ". .venv/bin/activate && STAGES=\"setup tag exp1\" bash run_gpu.sh 2>&1 | tee outputs/run_stage1.log"'
```
Check progress with `ssh <target> 'tail -n 30 ~/my-stuff/research/stream-deletion/outputs/run_stage1.log'`.

Then run the remaining stages the same way: `STAGES="exp2 exp3"`, then `STAGES="code hs2"`.

Stage 1 is the replication of Exp 1 with stronger taggers: it tags all
4,134 GDB responses with the 7B and 32B LLM taggers (and the CPU NLI
classifier), runs Exp 1 for each, and writes
`outputs/exp1_tagger_comparison.log` (agreement with human DS by tagger
strength, plus how often the taggers agree with each other).

## 3. Bring results back
Copy `outputs/*.csv`, `outputs/*.log` and `outputs/*.json` from the lab
machine (scp, or commit them there and push to the same branch), then
report per stage:
- Exp 1: rho(auto, human DS) vs. the human-human ceiling; AUC.
- Exp 2: reward-model premium per stream, F0 vs. F1-F3, and the excess over the length control.
- Exp 3: judge validity, then dU from deleting affect+generic by family.
- Code: utility after deleting prose; reward-model premiums.
- HelpSteer2: regression coefficients and the share of suspicious pairs.

## Notes
- A CPU pilot (DeBERTa NLI tagger, 720 stratified GDB responses) runs in the
  cloud session; its results land in `outputs/` on this branch.
- Hugging Face models used are ungated. Gated ones (Llama) need
  `huggingface-cli login` on the lab machine.
