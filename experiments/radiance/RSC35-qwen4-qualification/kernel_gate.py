"""Run the fork's eight row selftests under a separately acquired GPU lease."""
import argparse
import json
from pathlib import Path
import subprocess

ROWS = [f"attn_{op}_h256_gqa8_bs4_{kv}"
        for kv in ("bf16kv", "i8")
        for op in ("prefill", "decode", "decode_gq", "decode_ghq")]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selftest", type=Path, required=True)
    p.add_argument("--plugin", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timeout", type=int, required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    results=[]
    for row in ROWS:
        try:
            r=subprocess.run([str(a.selftest.resolve()),str(a.plugin.resolve()),"--case",row],
                             capture_output=True,text=True,timeout=a.timeout)
            log=r.stdout+r.stderr
            rc=r.returncode
        except subprocess.TimeoutExpired as e:
            log=str(e)
            rc=124
        (a.output/(row+".log")).write_text(log)
        passed=rc==0 and any(line.startswith("  ok    "+row) for line in log.splitlines()) and not any(line.startswith(("  FAIL  ","  skip  ")) for line in log.splitlines())
        results.append(dict(row=row, returncode=rc, passed=passed))
        (a.output/"receipt.json").write_text(json.dumps(results,indent=2)+"\n")
    return 0 if all(r["passed"] for r in results) else 1

if __name__=="__main__":
    raise SystemExit(main())
