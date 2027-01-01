#!/bin/zsh
# All remaining R3 LLM runs, strictly one model at a time. Resumable: replies are
# cached per prompt, so rerunning only fills in what is missing.
cd "$(dirname "$0")"
mkdir -p logs cache_r3 results_r3 analysis_r3
P=(python -W ignore -m)
# $1: process id of the shell running the first mmed_q3 job, if it is still active
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 15; done
job(){ echo "=== $(date '+%T') $*"; "${P[@]}" "$@" 2>&1 | grep -v -i warn; }
waitfor(){ for f in "$@"; do until [ -f "cache_r3/$f" ]; do sleep 20; done; done; }
job r3.diagnose --llm mmed_q3 --set main      # completes anything the first job left out
[ -f results_r3/audit__mmed_q3.json ] || job r3.audit --llm mmed_q3
for m in mmed_q8 mistral_q4 mmed_q4; do
  job r3.diagnose --llm $m --set core
  job r3.audit --llm $m
done
waitfor vision_ph2_monet.npz vision_derm7pt_monet.npz
job r3.diagnose --llm mmed_q3 --set encoder --encoder monet
job r3.diagnose --llm mmed_q3 --set retrieval
job r3.diagnose --llm mmed_q3 --set cot --datasets ph2
waitfor vision_ph2_dermlip.npz vision_derm7pt_dermlip.npz
job r3.diagnose --llm mmed_q3 --set encoder --encoder dermlip
waitfor vision_ph2_biomedclip_gscore.npz vision_ph2_biomedclip_occ.npz
job r3.diagnose --llm mmed_q3 --set attribution --datasets ph2
job r3.diagnose --llm mmed_q3 --set cot --datasets derm7pt
waitfor vision_derm7pt_biomedclip_gscore.npz vision_derm7pt_biomedclip_occ.npz
job r3.diagnose --llm mmed_q3 --set attribution --datasets derm7pt
echo "=== $(date '+%T') queue finished"
