"""Fixed Qwen4 synthetic traffic. Run only against a private, leased lab endpoint."""
import argparse
import json
from pathlib import Path
import urllib.request

TRAIN = (
    "Write a long report about the history of spaceflight.",
    "Explain how photosynthesis works in detail.",
    "Write a C++ implementation of heapsort, with tests.",
    "Write a python program implementing a chess engine.",
    "Give a detailed proof that the square root of 2 is irrational.",
    "Write a short story about a cat catching a fish.",
)


def trials():
    prompts = {
        "writing": "Write a numbered list of 100 ways to improve a community garden. "
                   "Give detailed instructions for each item.",
        "code": "Implement a complete Python decimal calculator parser with precedence, "
                "parentheses, unary minus, comments, tests and examples.",
    }
    for i in range(3):
        for name, text in prompts.items():
            for repeat in range(2):
                yield f"{name}-{i}-{repeat}", f"{i} {name}. {text}", 128
    for repeat in range(2):
        yield f"retrieve-{repeat}", (
            "The hidden code is ZX94173.\n" + " The sky is blue." * 6250 +
            "\nReturn only the hidden code."
        ), 16


def run(port, output, train):
    output.mkdir(exist_ok=False)
    jobs = ((f"train{i}", text, 160) for i, text in enumerate(TRAIN)) if train else trials()
    for name, text, limit in jobs:
        body = dict(model="qwen4", messages=[dict(role="user", content=text)],
                    temperature=0, max_tokens=limit, chat_template_kwargs=dict(enable_thinking=False))
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as reply:
            result = json.load(reply)
        (output / (name + ".json")).write_text(json.dumps(result) + "\n")
        timing = result["timings"]
        print(name, timing["cache_n"], timing["ttft_ms"], timing["predicted_per_second"], flush=True)
        if name.startswith("retrieve"):
            if result["choices"][0]["message"]["content"].strip() != "ZX94173":
                raise ValueError(f"{name}: incorrect retrieval")
            if (timing["cache_n"] > 0) != name.endswith("-1"):
                raise ValueError(f"{name}: unexpected cache state")
        elif not train and (result["usage"]["completion_tokens"] != limit or
                            (name.endswith("-0") and timing["cache_n"])):
            raise ValueError(f"{name}: early stop or cached first trial")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    run(args.port, args.output, args.train)
