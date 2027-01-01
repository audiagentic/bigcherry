"""Exercise a precise cold prompt length on the loopback HY01 trial."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def post(data, suffix="", *, port):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions" + suffix,
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        return urllib.request.urlopen(request, timeout=10800)
    except urllib.error.HTTPError as exc:
        print(exc.read(4096).decode(), file=sys.stderr)
        raise


def prepare(target, key, position, output, *, port, lead="", verbatim=False):
    # Leave space to pad with a single-token word. Count the rendered chat
    # afresh to include all template markers and any boundary merges.
    n = target // 16 - 128
    text = "".join(
        f"Section {i}. This line describes the weather. Today it is cloudy.\n"
        for i in range(n)
    )
    split = len(text) * position // 100
    prefix = lead + text[:split] + f"\nThe retrieval key is {key}.\n" + text[split:]
    instruction = "What is the retrieval key? Return the key alone."
    if verbatim:
        instruction = ("What is the retrieval key? Copy it exactly, preserving uppercase "
                       "letters and digits. Output the key alone.")
    pad = 0
    for _ in range(6):
        prompt = (
            prefix
            + " rain" * pad
            + "\n" + instruction
        )
        body = {
            "model": "hy41",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": output,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        with post(body, "/input_tokens", port=port) as response:
            count = json.load(response)["input_tokens"]
        print(f"measured {count} target {target}", file=sys.stderr, flush=True)
        if count == target:
            return body
        pad += target - count
        if pad < 0:
            raise ValueError("base text exceeds target")
    raise ValueError("prompt sizing failed")


def run(body, *, port):
    body.update(
        stream=True, return_progress=True, stream_options={"include_usage": True}
    )
    start = time.monotonic()
    text = ""
    result = {}
    with post(body, port=port) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line.strip() == b"data: [DONE]":
                break
            item = json.loads(line[5:])
            if "error" in item:
                raise ValueError(item["error"])
            if "prompt_progress" in item:
                print(
                    round(time.monotonic() - start, 2),
                    item["prompt_progress"],
                    file=sys.stderr,
                    flush=True,
                )
            for choice in item.get("choices", []):
                text += choice.get("delta", {}).get("content") or ""
                if choice.get("finish_reason"):
                    result["finish"] = choice["finish_reason"]
            for field in ("usage", "timings"):
                if item.get(field):
                    result[field] = item[field]
    result.update(answer=text.strip(), elapsed=time.monotonic() - start)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=int, default=1048570)
    parser.add_argument("--output", type=int, default=6)
    parser.add_argument("--position", type=int, default=33)
    parser.add_argument("--key", default="LEMON-7193")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if not (
        4096 <= args.prompt < 1048576
        and 0 < args.output <= 1048576 - args.prompt
        and 0 < args.position < 100
    ):
        parser.error("invalid prompt, output budget or position")
    result = run(prepare(args.prompt, args.key, args.position, args.output, port=args.port), port=args.port)
    print(json.dumps(result), flush=True)
    usage = result["usage"]
    if (
        result["answer"] != args.key
        or usage["prompt_tokens"] != args.prompt
        or usage["prompt_tokens_details"]["cached_tokens"] != 0
    ):
        raise SystemExit("retrieval, length or cold prefix check failed")
