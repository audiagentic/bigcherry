"""Audit actual native owner/residency exports; never assign experts.

Input heat is an authenticated original rank histogram, not inverted heat.
JSON is a normalized export of matched owner plus per-rank placement
evidence, one record per logical routed expert (all 41 x 256):
  {"layer":0,"expert":0,"location":"xtx","resident_ranks":[0,1]}
location is xtx, r9700, 6900xt or host. xtx means both TP shards VRAM
resident; host means local with at least one shard host-tiered.
For helpers resident_ranks is empty: exclusive helper-owned full expert.
No fabricated owner map, no native runtime or launch attestation.
"""
import argparse
import array
import hashlib
import json
from pathlib import Path
import sys

LAYERS, EXPERTS = 41, 256
LOCATIONS = ("xtx","r9700","6900xt","host")

def audit(raw, rows):
    if len(raw)!=128*EXPERTS*4:
        raise ValueError("wrong Qwen4 heat length")
    heat=array.array("I")
    if heat.itemsize!=4:
        raise ValueError("native uint32 unavailable")
    heat.frombytes(raw)
    totals=[sum(heat[l*EXPERTS:(l+1)*EXPERTS]) for l in range(128)]
    if not all(totals[:LAYERS]) or any(totals[LAYERS:]):
        raise ValueError("missing active layer (including MTP) or nonzero padding")
    if not isinstance(rows,list) or len(rows)!=LAYERS*EXPERTS:
        raise ValueError("expected exactly 41x256 expert records")
    seen=set()
    report=[{loc:{"experts":0,"routes":0} for loc in LOCATIONS} for _ in range(LAYERS)]
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"layer","expert","location","resident_ranks"}:
            raise ValueError("invalid residency record")
        l,e,loc,ranks=(row[k] for k in ("layer","expert","location","resident_ranks"))
        if type(l)!=int or type(e)!=int or not 0<=l<LAYERS or not 0<=e<EXPERTS or (l,e) in seen:
            raise ValueError("invalid or duplicate logical expert")
        if loc not in LOCATIONS or not isinstance(ranks,list) or any(type(r)!=int or r not in (0,1) for r in ranks) or len(ranks)!=len(set(ranks)):
            raise ValueError("invalid location or rank set")
        if (loc=="xtx" and sorted(ranks)!=[0,1]) or (loc=="host" and len(ranks)==2) or (loc in ("r9700","6900xt") and ranks):
            raise ValueError("owner/residency contradiction")
        seen.add((l,e))
        report[l][loc]["experts"]+=1
        report[l][loc]["routes"]+=heat[l*EXPERTS+e]
    summary={loc:{k:sum(r[loc][k] for r in report) for k in ("experts","routes")} for loc in LOCATIONS}
    total=sum(totals[:LAYERS])
    for item in summary.values():
        item["route_fraction"]=item["routes"]/total
    # Best achievable route coverage for the same number of XTX experts
    # in each layer, ignoring actual layout/size constraints. Audit only.
    ideal=sum(sum(sorted(heat[l*EXPERTS:(l+1)*EXPERTS],reverse=True)[:report[l]["xtx"]["experts"]]) for l in range(LAYERS))
    return {"status":"offline_residency_audit_not_admission","total_routes":total,"summary":summary,
            "same_per_layer_count_hot_ideal_fraction":ideal/total,
            "xtx_hot_coverage_gap":(ideal-summary["xtx"]["routes"])/total,
            "per_layer":[{"layer":l,"total_routes":totals[l],"locations":r} for l,r in enumerate(report)],
            "warning":"owner/residency supplied by operator; verify against matched native owner and both ranks; route count is not time"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("histogram",type=Path)
    p.add_argument("residency",type=Path)
    a=p.parse_args()
    try:
        raw=a.histogram.read_bytes()
        evidence=a.residency.read_bytes()
        r=audit(raw,json.loads(evidence))
        r["heat_sha256"]=hashlib.sha256(raw).hexdigest()
        r["residency_sha256"]=hashlib.sha256(evidence).hexdigest()
        print(json.dumps(r,indent=2))
        return 0
    except (ValueError,OSError,TypeError) as e:
        print(f"audit_placement: {e}",file=sys.stderr)
        return 1
if __name__=="__main__":
    sys.exit(main())
