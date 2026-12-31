"""Give the 6900 XT cold whole experts evenly from three GPU ownership ranges."""
import argparse
import json
import struct
from pathlib import Path

SHAPE = struct.Struct("<65536I")


def cold(histogram, xtx=172):
    if xtx not in (172, 192, 204):
        raise ValueError("unknown owner map")
    counts = SHAPE.unpack(histogram)
    ranks = [0] * len(counts)
    spans = (0, 512 - 2*xtx, 512 - xtx, 512)
    # Layer first within each priority. A partial round can differ by one
    # expert per layer and device. The only helper fills from priority zero.
    for layer in range(1, 42):
        base = layer * 512
        for r in range(3):
            ids = range(base + spans[r], base + spans[r+1])
            for i, idx in enumerate(sorted(ids, key=lambda x: counts[x])):
                ranks[idx] = (3*i + r)*41 + layer - 1
    return SHAPE.pack(*ranks)


def concentrate(priority, layers):
    """Prefer evenly spaced layers, retaining the cold order inside each group."""
    if not 1 <= layers <= 41:
        raise ValueError("expected 1 to 41 routed layers")
    if layers == 41:
        return priority
    ranks = list(SHAPE.unpack(priority))
    # The input is already a priority order, never a count histogram here.
    # An oversized helper can take the remaining layers after this group.
    selected = {1 + (2 * i + 1) * 41 // (2 * layers) for i in range(layers)}
    ids = range(512, 42 * 512)
    if len({ranks[i] for i in ids}) != len(ids):
        raise ValueError("expected a unique priority for each routed expert")
    for key, idx in enumerate(sorted(ids, key=lambda i: (i // 512 not in selected, ranks[i]))):
        ranks[idx] = key
    return SHAPE.pack(*ranks)


def reserve_engine(priority, units):
    """Place the engine reservation ahead of the intended cold helper range."""
    if units == 0:
        return priority
    if not 0 < units < 41 * 512:
        raise ValueError("engine reservation leaves no helper range")
    ranks = list(SHAPE.unpack(priority))
    ids = range(512, 42 * 512)
    if len({ranks[i] for i in ids}) != len(ids):
        raise ValueError("expected unique priorities")
    ordered = sorted(ids, key=ranks.__getitem__)
    # The measured engine-first count is removed from the front at launch.
    # Reserve the lowest-priority suffix, leaving the cold prefix intact.
    for i, idx in enumerate(ordered[-units:][::-1] + ordered[:-units]):
        ranks[idx] = i
    return SHAPE.pack(*ranks)


def verify(priority, manifest, units):
    """Check exact whole-expert assignments in the final single-helper manifest."""
    spec = manifest["spec"]
    if spec["handoff"]["placement"].get("engine_resident_units", 0) != units:
        raise ValueError("engine reservation changed")
    helper, = spec["plan"]["owner_map"]["helpers"]
    n = helper["count"]
    slots = helper["experts"]
    if n <= 0 or len(slots) != n or any(
        not (1 <= layer <= 41 and 0 <= expert < 512) for layer, expert in slots
    ):
        raise ValueError("invalid helper assignments")
    ranks = SHAPE.unpack(priority)
    order = sorted(range(512, 42 * 512), key=ranks.__getitem__)
    actual = {512 * layer + expert for layer, expert in slots}
    if len(actual) != n or actual != set(order[units:units + n]):
        raise ValueError("helper does not own the intended experts")
    return n, len({i // 512 for i in actual})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("histogram", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--owner", type=int, choices=(172, 192, 204), default=172)
    cli.add_argument("--layers", type=int, default=41, help="prioritize N evenly spaced layers")
    cli.add_argument("--engine-units", type=int, default=0,
                     help="reservation reported by a pilot of this exact layout")
    cli.add_argument("--verify", type=Path, help="check an existing seed and final native manifest")
    args = cli.parse_args()
    order = concentrate(cold(args.histogram.read_bytes(), args.owner), args.layers)
    order = reserve_engine(order, args.engine_units)
    if args.verify:
        if args.output.read_bytes() != order:
            cli.error("seed differs from expected priorities")
        count, layers = verify(order, json.loads(args.verify.read_text()), args.engine_units)
        print(f"confirmed {count} experts on {layers} layers")
    else:
        with args.output.open("xb") as out:
            out.write(order)
