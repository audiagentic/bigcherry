"""Compare short greedy proposals across Engram formats at identical prompts."""

import argparse
import json

from capacity import post


def prompts():
    for i in range(8):
        yield f"Case {i}. Continue the integer sequence in comma-separated form. {i}, {i+3}, {i+6},"
        yield f"Sample {i}. Write a Python function that returns the input multiplied by {i+2}."
        yield f"Record {i}. In one paragraph, explain how a bird navigates over the ocean."
        yield f"Exercise {i}. Translate into French. The student had {i+2} books in a blue bag."
        yield f"Row {i}. Write a JSON object with fields id and enabled. The ID is {i+5}."


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=18441)
    args = cli.parse_args()
    for index, text in enumerate(prompts()):
        with post({
            "model": "hy41",
            "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 4,
            "chat_template_kwargs": {"enable_thinking": False},
        }, port=args.port) as response:
            data = json.load(response)
        print(json.dumps({
            "case": index,
            "answer": data["choices"][0]["message"]["content"],
            "tokens": data["usage"]["completion_tokens"],
            "draft": data["timings"].get("draft_n", 0),
            "accepted": data["timings"].get("draft_n_accepted", 0),
        }), flush=True)
