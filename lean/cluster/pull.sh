#!/usr/bin/env bash
# Copy the small files of every run (config, events, summary, meta, eval cells) from runs/
# to results/runs/, which is what goes into git. Checkpoints and per-episode records stay in runs/.
set -euo pipefail
cd /engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean
for d in runs/*/ runs/smoke/*/; do
	[[ -f $d/config.yaml ]] || continue
	out=results/runs/${d#runs/}
	mkdir -p "$out/records"
	cp -u "$d"/{config.yaml,meta.json,events.jsonl} "$out"/ 2>/dev/null || true
	cp -u "$d"/summary.json "$out"/ 2>/dev/null || true
	cp -u "$d"/records/eval_cells.jsonl "$out"/records/ 2>/dev/null || true
done
ls results/runs | wc -l
