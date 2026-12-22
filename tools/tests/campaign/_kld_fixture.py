"""A radiance KL report and the reference manifest it reconciles with, for stand-ins of the KL run."""
import json
from pathlib import Path

REFERENCE = {"format": "radiance-kld-1", "model": "m", "corpus": "c.jsonl", "rows": 3,
             "docs": [{"source": "docs", "tokens": 4, "score_from": 0, "row0": 0}]}
#: a command that writes its second argument to its first
WRITE = "import sys;open(sys.argv[1],'w').write(sys.argv[2])"


def report(mean: float, top1: float = 0.968) -> str:
    return json.dumps({
        "reference": "m", "corpus": "c.jsonl", "docs": 1,
        "all": {"positions": 3, "kld": {"mean": mean, "median": mean / 2, "p99": mean * 8, "p99_9": mean * 30},
                "top1_agreement": top1, "ppl": {"candidate": 8.55, "reference": 8.56, "ratio": 0.9988}},
        "by_source": {"docs": {"positions": 3, "kld": {"mean": mean}}},
    })


def write_reference(directory: Path, **changes) -> None:
    (Path(directory) / "kld.json").write_text(json.dumps({**REFERENCE, **changes}), encoding="utf-8")
