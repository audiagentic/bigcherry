#!/bin/bash
# layout.sh CONFIG...: one start of each shipped config from the RSC47 branch on the 2120.6.4 release; limits, VRAM, depth check
H=$(cd "$(dirname "$0")" && pwd)
R=<work-root>/builds/a7315aedfb16f6037e926d907c6f284c/479447bec47e9af20472c1c4a6625deb; BS=$R/radiance_home/bin/bc-serve
export ROCM_PATH=/opt/rocm-7.2.4 LD_LIBRARY_PATH=/opt/ffmpeg6/lib:/opt/rocm-7.2.4/lib PYTHONDONTWRITEBYTECODE=1 BIGCHERRY_CONFIGS=$H/configs
mkdir -p $H/work
port() { python3 -c 'import socket
for p in range(18400,18420):
    s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try: s.bind(("0.0.0.0",p))
    except OSError: continue
    print(p); break'; }
for cfg in "$@"; do
  O=$H/run/$cfg-$(date +%H%M%S); mkdir -p $O; PORT=$(port); echo "== $cfg out=$O release=$(basename $R)"
  python3 $H/arm_yaml.py --base $H/configs/$cfg.yaml --out $H/run/$cfg.yaml --set server.port=$PORT >$O/serve.log 2>&1 || { echo "$cfg: config refused"; continue; }
  t0=$(date +%s)
  (cd $R && exec $BS serve $cfg --engine-binary $R/bin/radiance --native-config $H/run/$cfg.yaml --model-root <models-root> --run-dir $O/run --work-root $H/work) >>$O/serve.log 2>&1 & SP=$!
  up=1; until curl -sf -m 2 http://127.0.0.1:$PORT/health >/dev/null; do kill -0 $SP 2>/dev/null || { up=0; break; }; sleep 5; done
  if [ $up = 0 ]; then echo "$cfg: START FAILED after $(($(date +%s)-t0))s"; grep -hi 'refus\|error\|failed' $O/serve.log | tail -5 | cut -c1-300; continue; fi
  echo "$cfg: start_s=$(($(date +%s)-t0))"
  cat $O/serve.log $O/run/*.log 2>/dev/null | grep -h 'context limit\|kv capacity' | sed 's/^.*\] //' | sort -u | cut -c1-300 | tail -6
  rocm-smi --showmeminfo vram 2>/dev/null | grep 'Used' | awk '{printf "%s %.2fGiB; ", $1, $NF/2^30}'; echo
  PYTHONPATH=$H python3 $H/depth.py $PORT $O/depth.json || echo "$cfg: depth request failed"
  $BS stop --run-dir $O/run >$O/stop.log 2>&1; echo "$cfg: stop_rc=$?"; wait $SP
done
echo done
