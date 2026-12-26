"""Verify RSC46 paired outputs and print cold milliseconds and packed/control ratios."""
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
hashes = re.findall(r"^ALL hash=(\w+)", text, re.MULTILINE)
if len(hashes) != 21:
    raise SystemExit(f"Expected 12 exact, 3 random and 6 speed groups, got {len(hashes)}")
if hashes[:12:2] != hashes[1:12:2]:
    raise SystemExit("Output mismatch on exact inputs")
if text.count("bad_k_rows=0 bad_v_values=0") != 2:
    raise SystemExit("Missing or failed store check")
if len(re.findall(r"mutant exit 6", text)) != 6:
    raise SystemExit("Expected both negative controls on all three operations")
errors = [float(x) for x in re.findall(r"rel_l2=(\S+)", text)]
if len(errors) != 49 or not all(x < 0.005 for x in errors):
    raise SystemExit("Missing or failed reference comparison")
offset = 0
for count in (3, 3, 4) * 2:
    if errors[offset:offset + count] != errors[offset + count:offset + 2 * count]:
        raise SystemExit("Reference errors differ on exact inputs")
    offset += 2 * count

timings = {}
pattern = r"TIME attn_(\w+?)_h256_gqa12_(i8|b16i8_bc) window=0 q_len=(\d+) ctx=(\d+) ms=([.\d]+)"
for op, dtype, query, context, ms in re.findall(pattern, text):
    if int(context) in (8192, 65536, 262144):
        timings.setdefault((op, int(query), int(context)), {})[dtype] = float(ms)
if len(timings) != 15:
    raise SystemExit("Incomplete timing matrix")
for case, times in timings.items():
    ratio = times["b16i8_bc"] / times["i8"]
    print(*case, times["i8"], times["b16i8_bc"], round(ratio, 3), "investigate" if ratio > 1.52 else "")
