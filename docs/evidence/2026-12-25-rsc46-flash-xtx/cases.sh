#!/usr/bin/env bash
# Run in the directory containing the compiled packed harness.
set -eu
k="${1:?pass the radiance_home/kernels directory}"
exact_pairs() (
export REPS=5
./packed "$k/libr3d-bc.so" kv_store_b16i8_bc 0
for op in decode decode_gq prefill;do
  export CASES=1:31,4:129,5:2049
  if [ "$op" = prefill ];then CASES=1:31,4:129,5:2049,2048:2051;fi
  for type in i8 b16i8_bc;do
   lib=libr3d
   if [ "$type" = b16i8_bc ];then lib=libr3d-bc;fi
   ./packed "$k/$lib.so" "attn_${op}_h256_gqa12_$type" 0
  done
done
)
exact_pairs
SELECTED=1 exact_pairs
for op in decode decode_gq prefill; do
 row=attn_${op}_h256_gqa12_b16i8_bc
 CASES=1:31,4:129,5:2049 RANDOM_KV=1 ./packed "$k/libr3d-bc.so" "$row" 0
 for m in key scale;do
  rc=0;CASES=4:129 MUTATE=$m ./packed "$k/libr3d-bc.so" "$row" 0 || rc=$?
  echo "$row $m mutant exit $rc"
  test "$rc" = 6
 done
done
export SPEED=1 REPS=11
for op in decode decode_gq prefill;do
 export CASES=1:8192,1:65536,1:262144,5:8192,5:65536,5:262144
 if [ "$op" = prefill ];then CASES=2048:8192,2048:65536,2048:262144;fi
 ./packed "$k/libr3d.so" "attn_${op}_h256_gqa12_i8" 0
 ./packed "$k/libr3d-bc.so" "attn_${op}_h256_gqa12_b16i8_bc" 0
done
