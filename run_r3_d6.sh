#!/bin/zsh
# Deviation D6: verification of present calls only (see protocol_freeze.md). About 1,500 short prompts, roughly an hour, one model
# at a time. Resumable: replies are cached per prompt, so running it again only fills in what is missing.
cd "$(dirname "$0")"
mkdir -p logs cache_r3 results_r3 analysis_r3
for m in mmed_q3 mmed_q4 mmed_q8 mistral_q4; do python -W ignore -m r3.present_only --llm $m || exit 1; done
python -W ignore -m r3.present_only --analyse | tee logs/present_only.log
