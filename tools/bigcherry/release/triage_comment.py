"""Render a compact bump issue comment without quoting upstream text or compiler output."""
import json
from pathlib import Path
import sys


def render(report: dict, status: int) -> str:
    comp = report["composition"]
    if status not in (0, 1) or comp["ok"] is not (status == 0):
        raise ValueError("pin-triage exit status and composition disagree")
    counts = report["counts"]
    lines = [
        f"### Radiance pin triage · {report['verdict']}",
        f"`{report['current_sha'][:12]}` → `{report['target_sha'][:12]}` "
        f"({report['commit_count']} commits, {counts['changed_files']} changed files)",
        "",
        f"Patch targets {counts['patch_target_files']} · drift failures {counts['drift_failures']} · "
        f"coupling failures {counts['coupling_failures']}",
        f"Origins needing review {counts['origin_candidates']} · blocked {counts['origin_blocked']} · "
        f"ABI mismatches {len(comp['abi_mismatch'])} · shadow candidates {sum(map(len, comp['shadow_candidates'].values()))}",
        "",
        "| Source | Patches | Checks | Errors |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, cell in sorted(comp["sources"].items()):
        lines.append(f"| `{name}` | {cell['patches']} | {cell['checked']} | {len(cell['errors'])} |")
    lines.extend(["", "Composition stopped. Review the report before porting." if status else "Composition passed."])
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_text()), int(sys.argv[2])))
