"""Planted facts for the recall check: generated from a fixed seed, so every run plants the same ones.
facts.py [N_CONVERSATIONS]: prints each conversation's facts, where they go, and the questions."""
import random, sys

KINDS = [  # (kind, sentence planting it, question, answer generator)
    ("date", "Record note {c}-{k}: the maintenance window for site {site} is booked for {v}.",
     "On what date is the maintenance window for site {site} booked? Give the date as YYYY-MM-DD.",
     lambda r: f"{r.randint(2031, 2039)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"),
    ("setting", "Record note {c}-{k}: the compression level for archive {site} was set to {v}.",
     "What compression level was archive {site} set to? Give the number only.",
     lambda r: str(r.randint(11, 97))),
    ("id", "Record note {c}-{k}: the support ticket for host {site} is number {v}.",
     "What is the support ticket number for host {site}?",
     lambda r: f"{r.randint(10000, 99999)}-{''.join(r.choice('ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(2))}"),
]
WHERE = ["early", "middle", "late"]          # 5%, 50% and 95% into the conversation's first prompt
SPOT = {"early": 0.05, "middle": 0.50, "late": 0.95}

def facts(conversations, seed=3107):
    r = random.Random(seed)
    out = []
    for c in range(conversations):
        rows = []
        for k, (kind, plant, ask, gen) in enumerate(KINDS):
            site = f"{r.choice(['north', 'east', 'south', 'west'])}-{r.randint(100, 999)}"
            v = gen(r)
            rows.append({"convo": c, "kind": kind, "where": WHERE[k], "at": SPOT[WHERE[k]], "site": site, "value": v,
                         "plant": plant.format(c=c, k=k, site=site, v=v), "question": ask.format(site=site)})
        out.append(rows)
    return out

# Which turn asks what (turns 1-3 plant and talk; 4-6 ask): t4 the early fact, t5 the middle, t6 the late.
ASK_TURN = {"early": 4, "middle": 5, "late": 6}

import re

def _near(value, cand):
    """Right digits in the wrong order, a number one off, or a date one off in one field."""
    if cand == value:
        return False
    dv, dc = re.sub(r"\D", "", value), re.sub(r"\D", "", cand)
    if dv and sorted(dv) == sorted(dc) and len(value) == len(cand):
        return True
    if value.isdigit() and cand.isdigit():
        return abs(int(value) - int(cand)) == 1
    mv, mc = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value), re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", cand)
    if mv and mc:
        d = [abs(int(a) - int(b)) for a, b in zip(mv.groups(), mc.groups())]
        return sorted(d) == [0, 0, 1]
    mv, mc = re.fullmatch(r"(\d{5})-([A-Z]{2})", value), re.fullmatch(r"(\d{5})-([A-Z]{2})", cand.upper())
    if mv and mc:
        return (mv[2] == mc[2] and abs(int(mv[1]) - int(mc[1])) == 1) or (mv[1] == mc[1] and sorted(mv[2]) == sorted(mc[2]))
    return False

SHAPE = {"date": r"\d{4}-\d{1,2}-\d{1,2}", "setting": r"\b\d{1,3}\b", "id": r"\d{5}\s*-\s*[A-Za-z]{2}"}

def score(answer, fact, planted, truncated):
    """invalid: truncated or empty. right: the exact value is in the final answer. near: no exact value, but a value
    of the fact's shape that is a near miss (digits reordered, one off). wrong: anything else. Always lists every
    planted value (any conversation) whose exact string appears, so a mix-up is visible."""
    has = lambda v: re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", answer) is not None
    out = {"present": [f["value"] for f in planted if has(f["value"])]}
    if truncated or not answer.strip():
        return {"verdict": "invalid", **out}
    if has(fact["value"]):
        return {"verdict": "right", **out}
    cands = [re.sub(r"\s+", "", c) for c in re.findall(SHAPE[fact["kind"]], answer)]
    near = [c for c in cands if _near(fact["value"], c)]
    return {"verdict": "near" if near else "wrong", "candidates": cands, **out}

if __name__ == "__main__":
    for rows in facts(int(sys.argv[1]) if len(sys.argv) > 1 else 6):
        for f in rows:
            print(f"c{f['convo']} {f['where']:6s} plant: {f['plant']}\n          ask t{ASK_TURN[f['where']]}: {f['question']}  -> {f['value']}")
