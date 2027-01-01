"""Check a freshly started HY01 instance with one cold synthetic retrieval."""

import argparse
import json
import urllib.request


def retrieve(sections, timeout, port):
    text = "".join(
        f"Section {i}. This line describes the weather. Today it is cloudy.\n"
        for i in range(sections)
    )
    split = len(text) // 3
    key = "LEMON-7193"
    prompt = (
        text[:split]
        + f"\nThe retrieval key is {key}.\n"
        + text[split:]
        + "\nWhat is the retrieval key? Return the key alone."
    )
    body = {
        "model": "hy41",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 24,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    print(json.dumps(result))
    if result["choices"][0]["message"]["content"].strip() != key:
        raise SystemExit("wrong retrieval key")
    if result["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise SystemExit("warm prefix, repeat with a fresh session")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sections", type=int, default=2110)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    retrieve(args.sections, args.timeout, args.port)
