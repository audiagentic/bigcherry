"""Check the reference model inputs, independent of serving configuration."""

import argparse
import hashlib
from pathlib import Path

from draft_weights import directory

STOCK_PLANES = "075a9932eeb1619ab66a0e6e8351f4f9c7d305b6be99e9cac795aa3d1c8d704e"


def verify_inputs(model, heat):
    if heat.stat().st_size != 262144:
        raise ValueError("wrong expert heat map")
    # The DBlaze trial has the same model directory but different plane
    # bytes. Refuse it even though the locked target disables drafting.
    with model.open("rb") as stream:
        sha = hashlib.sha256()
        for sections in directory(stream).values():
            for offset, size in sections:
                stream.seek(offset)
                sha.update(stream.read(size))
        if sha.hexdigest() != STOCK_PLANES:
            raise ValueError("wrong stock DFly planes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("heat", type=Path)
    args = cli.parse_args()
    verify_inputs(args.model, args.heat)
