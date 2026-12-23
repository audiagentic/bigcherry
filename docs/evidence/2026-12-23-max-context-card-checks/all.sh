#!/bin/bash
# the rest of the RSC47 card list in its order, one gpu lease a layout so that others get their turn
H=$(cd "$(dirname "$0")" && pwd)
export AGENT_INSTANCE=bigcherry-4 R=<work-root>/builds/a7315aedfb16f6037e926d907c6f284c/2700f7ba78c1f9959ab617e8d77a56f2
for cfg in qwen4-tp2-xtx-iq4r qwen27b-tp3-q8 qwen27b-2xtx nemochonk-tp3-xtx qwen4-r9700-iq4r glimmer15-tp2-xtx-iq8r glimmer15-tp3-iq8r flashnext-tp2xtx flashnext-tp2xtx-r9700 qwen27b-tp3-long-q8 flashnext-4gpu; do
  agent-lease acquire gpu --ttl 60m --est 12m --wait --purpose "RSC47 start + depth check $cfg on 2.12.1 (bigcherry-4)" -- bash $H/layout.sh $cfg > $H/$cfg.log 2>&1
  echo "$cfg rc=$?"; grep -h 'found=\|START FAILED\|refused\|failed' $H/$cfg.log | cut -c1-200
done
echo ALLDONE
