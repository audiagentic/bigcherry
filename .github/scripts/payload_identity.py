"""Compute validation identities over the same runtime members a release packs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from bigcherry.release import runtime_assets


def packed_members_key(files: dict[str, Path]) -> str:
    if not files:
        raise ValueError("runtime payload is empty")
    members = {
        name: {
            "sha256": runtime_assets.digest(path),
            "size": path.stat().st_size,
            "mode": 0o755 if os.access(path, os.X_OK) else 0o644,
        }
        for name, path in sorted(files.items())
    }
    return hashlib.sha256(json.dumps(members, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def runtime_payload_identity(build: Path, root: Path, scratch: Path) -> dict[str, str]:
    """Bind the tested, unstripped payload and the deterministically stripped archive inputs."""
    files = runtime_assets.runtime_files(build, root)
    with tempfile.TemporaryDirectory(prefix="ci-payload-", dir=scratch) as directory:
        stripped, _ = runtime_assets.split_elf_debug(files, Path(directory))
        return {"tested": packed_members_key(files), "packaged": packed_members_key(stripped)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()

    seals = {}
    proof = {}
    try:
        seals = runtime_payload_identity(args.build, args.root, args.scratch)
        proof = json.loads(os.environ.get("CI_RUNTIME_PROOF", "{}"))
    except (OSError, ValueError, runtime_assets.BundleError) as exc:
        print(f"No exact payload proof: {exc}", flush=True)
    if (seals and isinstance(proof, dict) and type(proof.get("run")) is int
            and proof.get("tested") == seals["tested"] and proof.get("packaged") == seals["packaged"]):
        print(f"Component tests reused from run {proof['run']}, with identical staged and packaged payloads.")
        return
    if proof:
        print("Staged or packaged payload differs from the prior validation. Running component tests.", flush=True)
    subprocess.run(
        [sys.executable, "-m", "bigcherry", "--engine", "radiance",
         "component-tests", "--build", str(args.build), "--suite", "without-session"],
        cwd=args.root, check=True,
    )
    if seals:
        try:
            finished = packed_members_key(runtime_assets.runtime_files(args.build, args.root))
        except (OSError, ValueError, runtime_assets.BundleError) as exc:
            print(f"No completed runtime payload proof: {exc}", flush=True)
            return
        if finished == seals["tested"]:
            print(f"CI_VALIDATED_PAYLOAD tested={seals['tested']} packaged={seals['packaged']}", flush=True)
        else:
            print("Runtime files changed during validation. This run cannot provide payload reuse.", flush=True)


if __name__ == "__main__":
    main()
