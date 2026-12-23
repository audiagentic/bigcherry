#!/bin/bash
# after the riser swap: the three starts the pause cut off
H=$(cd "$(dirname "$0")" && pwd)
export AGENT_INSTANCE=bigcherry-4
for cfg in flashnext-tp2xtx-r9700 qwen27b-tp3-long-q8 flashnext-4gpu; do
  agent-lease acquire gpu --ttl 60m --est 12m --wait --purpose "RSC47 start + depth check $cfg on 2.12.1 (bigcherry-4)" -- bash $H/layout.sh $cfg > $H/$cfg.log 2>&1
  echo "$cfg rc=$?" >> $H/all.log; grep -h 'found=\|START FAILED\|refused\|failed' $H/$cfg.log | cut -c1-200 >> $H/all.log
done
echo ALLDONE >> $H/all.log
