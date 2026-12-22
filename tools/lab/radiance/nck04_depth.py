"""Exact-depth Nano retrieval probe. Use under a GPU lease with a fresh server."""

import argparse
import hashlib
import json
import random
import re
import struct
import time
import urllib.request
from pathlib import Path

RESERVE = 512
DEPTHS = (10, 50, 90)


def post(url, route, **fields):
    req = urllib.request.Request(
        url + route,
        json.dumps({"model": "nemochonk", **fields}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=7200) as response:
        return json.load(response)


def encode(url, **body):
    result = post(url, "/tokenize", **body)
    ids = result["tokens"]
    if len(ids) != result["count"] or not ids:
        raise ValueError("unexpected tokenization")
    return ids


def template(url, intro, question):
    # Locate the replaceable span between fixed template boundaries. No
    # assumptions about BOS, assistant prefix, or the tokenizer's vocabulary.
    def render(marker):
        return encode(
            url,
            messages=[
                {"role": "user", "content": intro + "\n\n" + marker + "\n\n" + question}
            ],
        )

    a, b = render("Quartz"), render("777")
    left = 0
    while left < min(len(a), len(b)) and a[left] == b[left]:
        left += 1
    right = 0
    while right < min(len(a), len(b)) - left and a[-1 - right] == b[-1 - right]:
        right += 1
    if not left or not right or left + right >= min(len(a), len(b)):
        raise ValueError("failed to isolate the user content")
    return a[:left], a[-right:]


def assemble(size, prefix, suffix, filler, facts):
    if len(facts) != len(DEPTHS) or not filler:
        raise ValueError("expected three facts and nonempty distractors")
    limit = size - RESERVE
    ids = list(prefix)
    positions = []
    for depth, fact in zip(DEPTHS, facts):
        at = limit * depth // 100
        if at < len(ids):
            raise ValueError("overlapping facts")
        ids.extend(filler[len(ids) : at])
        positions.append(len(ids))
        ids.extend(fact)
    ids.extend(filler[len(ids) : limit - len(suffix)])
    ids.extend(suffix)
    if len(ids) != limit or positions != [limit * d // 100 for d in DEPTHS]:
        raise ValueError("insufficient filler or wrong token count")
    return ids, positions


def clear_fragments(ids, spans, filler, ending, newline, records):
    """Replace only clipped distractors with line breaks, keeping exact offsets."""
    boundaries = {0}
    for i in range(len(ending), len(filler) + 1):
        if filler[i - len(ending) : i] == ending:
            boundaries.add(i)
    if len(boundaries) != 1 + records or len(filler) not in boundaries:
        raise ValueError("unexpected record delimiter")
    for start, stop in spans:
        left, right = start, stop
        while left < stop and left not in boundaries:
            left += 1
        while right > start and right not in boundaries:
            right -= 1
        if left >= right:
            raise ValueError("no whole distractor in span")
        ids[start:left] = [newline] * (left - start)
        ids[right:stop] = [newline] * (stop - right)


def build(url, size, seed, *, whole_records=False):
    rng = random.Random(seed)
    codes = rng.sample(range(100000, 1000000), 3)
    target = f"Y{rng.randrange(100000, 1000000)}"
    depot = f"Z{rng.randrange(100000, 1000000)}"
    intro = f"Registry batch {seed}-{size}. Read the records and use only the matching entries."
    question = (
        f"What is the reference number of parcel {target}, its assigned depot's inspection number, "
        "and its final receipt number? Return just these three six-digit numbers in that order, separated by spaces."
    )
    prefix, suffix = template(url, intro, question)
    facts = [
        encode(url, content="\n" + fact + "\n", parse_special=False)
        for fact in (
            f"Parcel {target} has reference number {codes[0]} and was assigned to depot {depot}.",
            f"Depot {depot} has inspection number {codes[1]}.",
            f"Parcel {target} has final receipt number {codes[2]}.",
        )
    ]
    filler = []
    used = set(codes)

    def number():
        while (n := rng.randrange(100000, 1000000)) in used:
            pass
        used.add(n)
        return n

    records = 0
    while len(filler) < size:
        records += 1000
        chunk = "".join(
            f"Parcel P{number()} with reference number {number()} was assigned to depot D{number()}. "
            f"Its inspection number is {number()} and final receipt number is {number()}.\n"
            for _ in range(1000)
        )
        filler.extend(encode(url, content=chunk, parse_special=False))
    ids, positions = assemble(size, prefix, suffix, filler, facts)
    if whole_records:
        starts = [len(prefix)] + [a + len(f) for a, f in zip(positions, facts)]
        stops = positions + [len(ids) - len(suffix)]
        ending = encode(url, content=".\n", parse_special=False)
        (newline,) = encode(url, content="\n", parse_special=False)
        clear_fragments(ids, zip(starts, stops), filler, ending, newline, records)
    return ids, positions, codes


def score(answer, codes):
    numbers = re.findall(
        r"(?<!\d)\d{6}(?!\d)", answer.split("</think>")[-1].split("[/THINK]")[-1]
    )
    return numbers == list(map(str, codes))


def answer_text(url, choice, count):
    # The text completion API strips special tokens, joining reasoning and
    # answer without a delimiter. Locate the boundary in the generated IDs.
    ids = choice["token_ids"]
    if not ids or len(ids) != count:
        raise ValueError("completion token IDs missing or incomplete")
    end = encode(url, content="[/THINK]", parse_special=True)
    if len(end) != 1:
        raise ValueError("Nano thinking boundary is not a single special token")
    if end[0] in ids:
        ids = ids[ids.index(end[0]) + 1 :]
    return post(url, "/detokenize", tokens=ids)["content"] if ids else ""


def probe(url, size, seed, out, *, max_tokens=RESERVE, whole_records=False):
    # Keep size in the registry header and the exact input even on a budget retry.
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    ids, positions, codes = build(url, size, seed, whole_records=whole_records)
    signature = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
    start = time.monotonic()
    response = post(
        url,
        "/v1/completions",
        prompt=ids,
        temperature=0,
        max_tokens=max_tokens,
        return_token_ids=True,
    )
    elapsed = time.monotonic() - start
    usage = response["usage"]
    answer = answer_text(url, response["choices"][0], usage["completion_tokens"])
    ok = score(answer, codes) and response["choices"][0]["finish_reason"] != "length"
    cold = usage["prompt_tokens"] == len(ids) and not usage.get(
        "prompt_tokens_details", {}
    ).get("cached_tokens")
    result = {
        "size": size,
        "max_tokens": max_tokens,
        "whole_records": whole_records,
        "finish_reason": response["choices"][0]["finish_reason"],
        "seed": seed,
        "input_sha256": signature,
        "positions": positions,
        "expected": codes,
        "answer": answer,
        "usage": usage,
        "elapsed_s": elapsed,
        "cold": cold,
        "hit": ok,
    }
    with out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("answer", "expected")}
        ),
        flush=True,
    )
    return cold and ok


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18416)
    p.add_argument(
        "--size",
        type=int,
        choices=(32768, 34816, 250512, 262144, 1048576),
        required=True,
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=RESERVE,
        help="Generation budget. Keep --size fixed to repeat a prompt.",
    )
    p.add_argument(
        "--whole-records",
        action="store_true",
        help="Blank clipped distractors while preserving fact positions.",
    )
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raise SystemExit(
        0
        if probe(
            f"http://127.0.0.1:{args.port}",
            args.size,
            args.seed,
            args.out,
            max_tokens=args.max_tokens,
            whole_records=args.whole_records,
        )
        else 1
    )
