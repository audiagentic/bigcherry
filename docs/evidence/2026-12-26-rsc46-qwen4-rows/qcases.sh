#!/usr/bin/env bash
# RSC46 step 3 B, checks 2 to 4: Qwen4's GQA8 rows, int8 (libr3d) against packed 16/8 (libr3d-exp) on one XTX.
# Run in the directory with the compiled harness. Argument: the radiance_home/kernels directory. Stops at the first failure.
set -euo pipefail
k="${1:?pass the radiance_home/kernels directory}"
i8() { echo "attn_${1}_h256_gqa8_bs4_i8"; }
b16() { echo "attn_${1}_h256_gqa8_b16i8_bc"; }
pair() {  # op cases: both formats on the same exactly representable inputs; output (and code) hashes must be equal
  local a b
  a=$(CASES="$2" ./packed "$k/libr3d.so" "$(i8 $1)" 0); echo "$a"; a=$(grep '^ALL' <<<"$a")
  b=$(CASES="$2" ./packed "$k/libr3d-exp.so" "$(b16 $1)" 0); echo "$b"; b=$(grep '^ALL' <<<"$b")
  if [ "$a" = "$b" ]; then echo "PAIR $1 cases=$2 NSEQ=${NSEQ:-2} SELECTED=${SELECTED:-} equal"; else echo "PAIR $1 cases=$2 DIFFER $a / $b"; return 1; fi
}
export REPS=3
# the gated row as a prompt step runs it, first: 2,048 sequences of one query each
NSEQ=2048 pair decode_ghq 1:64,1:257
./packed "$k/libr3d-exp.so" kv_store_b16i8_bc 0
for sel in "" 1; do
  if [ -n "$sel" ]; then export SELECTED=1; fi
  pair decode      1:31,2:64,4:129,8:2049
  pair decode_ghq  1:31,2:64,4:129,8:2049
  pair prefill     1:31,2:64,4:129,8:2049,9:100,48:2051,2048:2051
done
unset SELECTED
for op in decode decode_ghq prefill; do
  CASES=1:31,4:129,8:2049 RANDOM_KV=1 ./packed "$k/libr3d-exp.so" "$(b16 $op)" 0
  for m in key scale; do
    rc=0; CASES=4:129 MUTATE=$m ./packed "$k/libr3d-exp.so" "$(b16 $op)" 0 || rc=$?
    echo "$op $m mutant exit $rc"; test "$rc" = 6
  done
done
export SPEED=1 REPS=11
for op in decode decode_ghq prefill; do
  export CASES=1:8192,1:65536,1:262144,4:8192,4:65536,4:262144,8:8192,8:65536,8:262144
  if [ "$op" = prefill ]; then CASES=2048:8192,2048:65536,2048:262144; fi
  ./packed "$k/libr3d.so" "$(i8 $op)" 0
  ./packed "$k/libr3d-exp.so" "$(b16 $op)" 0
done
NSEQ=2048 CASES=1:512,1:2048 ./packed "$k/libr3d.so" "$(i8 decode_ghq)" 0
NSEQ=2048 CASES=1:512,1:2048 ./packed "$k/libr3d-exp.so" "$(b16 decode_ghq)" 0
echo CASES-DONE
