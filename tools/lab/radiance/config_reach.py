#!/usr/bin/env python3
"""Which weight encodings, architectures and settings each shipped serving config reaches, without a card (RCS29).

  config_reach.py --info RAD_INFO --configs DIR --models-root DIR [--out FILE] [--check-absent FAMILY ...]

Runs `rad-info -v` (host only, GPU visibility cleared) on every model container the configs name and reads the encoding of each
weight tensor, the architecture, and the config's tp, kv-cache-dtype, speculation and kernel list. That is the evidence that a kernel
family is or is not reached by a production config: a unit whose only users are MXFP4 or DeepSeek-V4.1 containers is reached by no
config when no container carries those encodings. It is format-level, not a per-op graph (rad-kbench's host backend cannot list
two-plane containers); it answers "can this family be asked for", which is the question deleting a unit needs.
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bigcherry import serving_layouts  # noqa: E402

ENC = re.compile(r"^\s{6}\S+\s{2,}(\S+)\s{2,}")
FAMILIES = {
    "mxfp4": re.compile(r"e2m1|mxfp4", re.I),
    "ds41": re.compile(r"deepseek|ds41", re.I),
    }


def info(rad_info: Path, container: Path) -> tuple[str, list[str]]:
    env = dict(os.environ, ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, [env.get("LD_LIBRARY_PATH"), str(rad_info.parent.parent / "lib")]))
    out = subprocess.run([str(rad_info), "-v", str(container)], capture_output=True, text=True, env=env, timeout=300).stdout
    arch = next((l.split(None, 1)[1].strip() for l in out.splitlines() if l.startswith("  architecture")), "?")
    return arch, out.splitlines()


def encodings(lines: list[str]) -> collections.Counter:
    seen = collections.Counter()
    for line in lines:
        if line.startswith("      ") and not line.startswith("          plane") and ENC.match(line):
            if not ENC.match(line).group(1)[0].isdigit():
                seen[re.sub(r"\[[^\]]*\]|\{[^}]*\}", "", ENC.match(line).group(1))] += 1
    return seen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--info", type=Path, required=True)
    ap.add_argument("--configs", type=Path, required=True)
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check-absent", nargs="*", default=[], help="families that must not appear in any container: mxfp4, ds41")
    args = ap.parse_args()
    cache: dict[str, tuple[str, collections.Counter, list[str]]] = {}
    rows, bad = [], 0
    for cfg in sorted(args.configs.glob("*.yaml")):
        doc = yaml.safe_load(cfg.read_text())
        kernels = doc.get("server", {}).get("kernels", "")
        if "ranks" in doc.get("x-bigcherry", {}):
            kernels = serving_layouts.kernel_list(doc)
        for name, m in (doc.get("models") or {}).items():
            path = m.get("model")
            if not path:
                continue
            if path not in cache:
                arch, lines = info(args.info, args.models_root / path)
                enc = encodings(lines)
                hit = [f for f, rx in FAMILIES.items() if any(rx.search(e) for e in enc) or rx.search(arch)]
                cache[path] = (arch, enc, hit)
            arch, enc, hit = cache[path]
            rows.append((cfg.name, name, arch, m.get("tp", 1), m.get("kv-cache-dtype", "-"), m.get("num-speculative-tokens", 0),
                         kernels, ",".join(sorted(enc)), ",".join(hit) or "-"))
            for fam in args.check_absent:
                if fam in hit:
                    print(f"FAIL {cfg.name}: container carries {fam}", file=sys.stderr)
                    bad += 1
    text = ["| config | model | architecture | tp | kv | spec | kernels | encodings | families |", "|---|---|---|---|---|---|---|---|---|"]
    text += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    if args.out:
        args.out.write_text("\n".join(text) + "\n")
    else:
        print("\n".join(text))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
