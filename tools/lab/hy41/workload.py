"""Single-client workload for separate prefill and decode profiles on HY01."""

import argparse
import json

from capacity import post


def request(phase, trial=0, held_out=False, *, port=18441):
    prompt = (
        (
            "".join(
                f"Section {i}. This line describes the weather. Today it is cloudy.\n"
                for i in range(570)
            )
            + "What is the weather? Reply with one word."
        )
        if phase == "prefill"
        else (
            "Write an extensive numbered list of 100 ways to improve a community garden. "
            "Give a full sentence with specific implementation details for each item."
        )
    )
    if held_out:
        prompt = (
            "".join(
                f"def square_{i}(x):\n    return x*x + {i}\n"
                for i in range(501)
            ) + "Return only the integer output of square_5(1)."
            if phase == "prefill"
            else "Implement a full Python decimal arithmetic parser with precedence, parentheses, unary minus, comments, examples and unit tests."
        )
    if trial:
        prompt = f"Trial {trial}. " + prompt
    limit = 1 if phase == "prefill" else 128
    body = {
        "model": "hy41",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    with post(body, port=port) as reply:
        data = json.load(reply)
    print(json.dumps(data), flush=True)
    if (
        data["usage"]["completion_tokens"] != limit
        or data["usage"]["prompt_tokens_details"]["cached_tokens"]
    ):
        raise SystemExit("output ended early or prompt already cached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prefill", "decode"))
    parser.add_argument("--port", type=int, default=18441)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    request(args.phase, args.trial, args.held_out, port=args.port)
