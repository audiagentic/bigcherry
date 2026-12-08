"""A llama.cpp tree the autotune catalog can be built from: the pinned checkout's ggml-cuda with BigCherry's overlay files on top.

The vendor checkout stays pristine, and the catalog hashes files only BigCherry adds (hip-autotune-dispatch.cu among them)."""
import atexit
import shutil
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

_ROOT = None


def root() -> Path:
    global _ROOT
    if _ROOT is None:
        upstream = paths.cuda_dir(paths.llama_root(None))
        if not (upstream / "mmvq.cu").is_file():
            raise unittest.SkipTest(f"no llama.cpp checkout at {upstream}: python -m bigcherry --engine llamacpp pull")
        made = Path(tempfile.mkdtemp(prefix="bc-overlaid-llama-"))
        atexit.register(shutil.rmtree, made, ignore_errors=True)
        shutil.copytree(upstream, paths.cuda_dir(made))
        shutil.copytree(paths.LLAMACPP.overlay_root(paths.REPO_ROOT) / "ggml" / "src" / "ggml-cuda", paths.cuda_dir(made), dirs_exist_ok=True)
        _ROOT = made
    return _ROOT
