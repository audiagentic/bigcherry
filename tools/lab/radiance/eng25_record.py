"""Prepare ENG25 locally. Record only on an already running, isolated Flash-Next server."""

import argparse
import hashlib
import json
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

LIST = Path(__file__).with_name("eng25_texts.json")
TOKENS = 12288


class Paragraphs(HTMLParser):
    """Extract prose from a locally saved article, ignoring footnote markers."""

    active = False
    skip = False

    def __init__(self):
        super().__init__()
        self.lines = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.active = True
            self.lines.append("\n")
        if tag in ("sup", "style", "script"):
            self.skip = True

    def handle_endtag(self, tag):
        if tag == "p":
            self.active = False
        if tag in ("sup", "style", "script"):
            self.skip = False

    def handle_data(self, data):
        if self.active and not self.skip:
            self.lines.append(data)


def transcript(split):
    """Two independent synthetic tool sessions, with no real conversation data."""
    log = []
    for i in range(160):
        if split == "train":
            prompt = f"Audit shipment {i} at depot {i % 13}. List items below the weekly reserve."
            tool = "stock"
            values = {f"part-{j}": (i * 17 + j * 7) % 97 for j in range(25)}
            result = ", ".join(k for k, v in values.items() if v < 12)
        else:
            prompt = f"Which sensors on buoy {i + 300} saw the highest water temperature today?"
            tool = "daily_water_temperature"
            values = {
                f"probe-{j}": round(10 + (i * 3 + j * 13) % 79 / 4, 2)
                for j in range(18)
            }
            result = f"{max(values, key=values.get)} at {max(values.values())} degrees Celsius."
        log.append(
            f"User: {prompt}\nAssistant: call {tool}({i if split == 'train' else i + 300})\nTool: {json.dumps(values)}\nAssistant: {result}\n"
        )
    return "".join(log)


def source(books, entry):
    key = entry["id"]
    if entry["kind"] == "tools":
        return transcript(entry["split"])
    if entry["kind"].startswith("wiki"):
        parser = Paragraphs()
        parser.feed((books / f"{key}.html").read_text(encoding="utf-8"))
        parser.close()
        return "".join(parser.lines)
    return (books / f"{key}.txt").read_text(encoding="utf-8")


def prepare(books):
    samples = []
    seen = set()
    for index, entry in enumerate(
        json.loads(LIST.read_text(encoding="utf-8"))["texts"]
    ):
        text = source(books, entry)
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest != entry["sha256"] or digest in seen:
            raise ValueError(f"changed or repeated input {entry['id']}")
        seen.add(digest)
        body = text
        if isinstance(entry["id"], int):
            body = (
                text.split("*** START OF THE PROJECT GUTENBERG EBOOK", 1)[1]
                .split("\n", 1)[1]
                .split("*** END OF", 1)[0]
            )
        start = len(body) // 5 if isinstance(entry["id"], int) else 0
        excerpt = body[start : start + 90000]
        samples.append((entry, chr(65 + index) + "\n" + excerpt))
    return samples


def snapshot(path):
    return np.fromfile(path, "<u4").reshape(128, 512).astype(np.int64)


def completed(before, after):
    delta = after - before
    sums = delta[:48].sum(axis=1)
    if delta.min() < 0 or np.any(sums > TOKENS * 10) or delta[49:].any():
        raise ValueError("counter reset, unexpected routing or concurrent requests")
    return np.all(sums == TOKENS * 10)


def record(samples, heat, out, post):
    prompts = []
    starts = set()
    for item, text in samples:
        ids = post("/tokenize", content=text, parse_special=False)["tokens"][:TOKENS]
        if len(ids) != TOKENS or ids[0] in starts:
            raise ValueError("short or shared token prefix")
        starts.add(ids[0])
        prompts.append((item, ids))
    out.mkdir(exist_ok=False)
    before = snapshot(heat)
    before.astype("<u4").tofile(out / "baseline.bin")
    with (out / "manifest.jsonl").open("x", encoding="utf-8") as stream:
        for item, ids in prompts:
            usage = post("/v1/completions", prompt=ids, max_tokens=1, temperature=0)[
                "usage"
            ]
            if (
                usage["prompt_tokens"] != TOKENS
                or usage["prompt_tokens_details"]["cached_tokens"] != 0
                or usage["completion_tokens"] != 1
            ):
                raise ValueError("unexpected prompt usage")
            deadline = time.monotonic() + 15
            while not completed(before, after := snapshot(heat)):
                if time.monotonic() >= deadline:
                    raise TimeoutError("incomplete route counts")
                time.sleep(0.2)
            target = out / item["split"]
            target.mkdir(exist_ok=True)
            delta = (after - before).astype("<u4")
            delta.tofile(target / f"{item['id']}.bin")
            row = dict(
                item,
                usage=usage,
                tokens_sha256=hashlib.sha256(
                    np.asarray(ids, "<u4").tobytes()
                ).hexdigest(),
                counts_sha256=hashlib.sha256(delta.tobytes()).hexdigest(),
            )
            print(json.dumps(row), file=stream, flush=True)
            before = after
    (out / "complete").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("books", type=Path)
    parser.add_argument("--record", type=Path, metavar="NEW_DIR")
    parser.add_argument("--heat", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    samples = prepare(args.books)
    for item, _ in samples:
        print(item["split"], item["kind"], item["id"], item["title"])
    if args.record is None:
        return
    if not args.heat or not args.port:
        parser.error("--record needs --heat and --port")

    def post(path, **payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}" + path,
            json.dumps(dict(model="flashnext", **payload)).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.load(response)

    record(samples, args.heat, args.record, post)


if __name__ == "__main__":
    main()
