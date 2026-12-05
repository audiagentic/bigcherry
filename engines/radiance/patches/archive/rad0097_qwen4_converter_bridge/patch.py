"""RSC35: temporary Qwen4 bridge from zihaomu/radiance abfa948e, base fe12b49a."""
import json
import re
from pathlib import Path
from bigcherry.patcher import Edit, FilePatch

ROOT = Path(__file__).parent
EDITS = json.loads((ROOT / "fork-edits.json").read_text())
PATCHES = tuple(
    FilePatch(path=path, language="none", description="Pinned Qwen4 fork change",
        edits=tuple(Edit(id=f"qwen4-{Path(path).stem}-{i}", anchor=re.escape(before),
            mode="replace", text=after, guard=re.escape(after), expect_matches=1,
            max_span_lines=before.count("\n")+1,
            rationale="long-anchor: preserve exact contextual fork hunk and reject upstream drift")
            for i,(before,after) in enumerate(hunks)))
    for path,hunks in EDITS.items()
)
def _new(path):
    source = (ROOT / (Path(path).name + ".src")).read_text()
    return FilePatch(path=path, create=True, language="none",
        description="Pinned Qwen4 fork addition", edits=(Edit(
            id="qwen4-"+Path(path).stem, anchor=r"\A", mode="insert_after",
            text=source, guard=r"\A"+re.escape(source)+r"\Z",
            expect_matches=1, max_span_lines=1, rationale="Exact fork file"),))
PATCHES += tuple(_new(path) for path in (
    "libr4d/r4d_attn_paged_h256_gqa8_bs4.hip",
    "scripts/qwen4_35b_calibrate.py",
    "data/recipes/qwen4-35b-a3b-iqr-v4.recipe",
    "data/recipes/qwen4-35b-a3b-iqr-v4-protected.recipe",
    "docs/QWEN4-35B.md",
))
