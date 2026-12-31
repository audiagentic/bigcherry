"""Single-request DFly acceptance across different kinds of Hy4.1 output."""

import argparse
import hashlib
import json
from pathlib import Path

from capacity import post
from free_clients import TOPICS
from traffic import snapshot


def workloads(trial):
    words = ("books", "badges", "parcels")[trial]
    code = ("temperature", "speed", "distance")[trial]
    yield "writing", (
        f"Project {100 + trial * 10}. Write an extensive numbered list of 100 ways to improve {TOPICS[0]}. "
        "Give a full sentence with specific implementation details for each item."
    )
    yield "math", (
        f"Lesson {trial}. A shop receives {12 + trial} boxes of {words}, each containing {28 + trial} items. "
        f"It sells {15 + trial} items, then divides the rest equally among 7 tables. "
        "Explain each step to a student, check by multiplication and describe any remainder. "
        "Write at least 200 words."
    )
    yield "code", (
        f"Module {trial}. Write a Python {code} unit conversion library with functions for each direction, "
        "docstrings, input validation, and ten unittest cases. Only output Python code."
    )
    yield "copy", (
        f"Archive {trial}. Copy the following records verbatim, one per line, with no introduction.\n"
        + "\n".join(f"Entry {i} contains {i * 3 + trial} {words}." for i in range(40))
    )


def measure(port, prompt, limit):
    body = {
        "model": "hy41", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": limit, "chat_template_kwargs": {"enable_thinking": False},
    }
    with post(body, port=port) as response:
        result = json.load(response)
    text = result["choices"][0]["message"]["content"]
    usage, t = result["usage"], result["timings"]
    if not text or usage["prompt_tokens_details"]["cached_tokens"] or usage["completion_tokens"] < 2:
        raise ValueError(usage)
    return {
        "input": usage["prompt_tokens"], "output": usage["completion_tokens"],
        "proposed": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0),
        "ttft_ms": t["ttft_ms"], "decode_ms": t["predicted_ms"], "decode_tps": t["predicted_per_second"],
        "digest": hashlib.sha256(text.encode()).hexdigest(),
    }


def run(port, out):
    with (out / "work.jsonl").open("x") as stream:
        measure(port, "Warmup. List the planets in the solar system.", 16)
        for trial in range(3):
            prompts = list(workloads(trial))
            for task, prompt in prompts[trial:] + prompts[:trial]:
                base = out / f"{task}-{trial}"
                snapshot(port, base.with_suffix(".before"))
                row = measure(port, prompt, 128)
                snapshot(port, base.with_suffix(".after"))
                print(json.dumps({"task": task, "trial": trial, **row}), file=stream, flush=True)
                print(task, trial, row["output"], row["accepted"], row["proposed"], round(row["decode_tps"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=18417)
    args = parser.parse_args()
    run(args.port, args.out)
