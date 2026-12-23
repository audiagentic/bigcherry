"""List every stored Nano full-vocabulary score over the same 7,104 positions as TSV. CPU only."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("run\tmodel\treference\tmean\tmedian\tp99.9\ttop1")
for rows in sorted(root.rglob("*.json.rows")):
    path = rows.with_suffix("")
    if rows.stat().st_size != 7104 * 16 or not path.exists():
        continue
    data = json.loads(path.read_text())
    kld = data["all"]["kld"]
    model = "native" if "native" in Path(data["model"]).name else "iq8r"
    ref = Path(data["ref_dir"])
    ref = ref.relative_to(root) if ref.is_relative_to(root) else Path(ref.name)
    print(
        path.relative_to(root), model, ref, *(f"{kld[k]:.6f}" for k in ("mean", "median", "p99_9")),
        f"{data['all']['top1_agreement']:.4f}", sep="\t",
    )
