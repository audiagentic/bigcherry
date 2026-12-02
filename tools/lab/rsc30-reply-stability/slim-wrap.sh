#!/bin/bash
# slim-wrap.sh SAMPLES_PREFIX cmd... : run cmd with the read-only sampler beside it
P=$1; shift
python3 $F/sampler.py $P.jsonl 1 & S=$!
"$@"; rc=$?
kill -TERM $S; wait $S 2>/dev/null
exit $rc
