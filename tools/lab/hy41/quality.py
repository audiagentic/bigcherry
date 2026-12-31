"""Small deterministic text checks for Hy4.1 and Qwen4 scheduling trials, loopback only."""

import argparse
import json
import time
from pathlib import Path

from capacity import post

CASES = {
    "sum": ("What is 37 + 45?", "82"),
    "minus": ("Subtract 217 from 500.", "283"),
    "product": ("Multiply 17 by 12.", "204"),
    "order": ("Which is larger, 0.09 or 0.101? Give the number.", "0.101"),
    "time": ("What time is 95 minutes after 14:45 in 24-hour HH:MM format?", "16:20"),
    "sort": (
        "Sort these integers ascending with commas and no spaces: 8,3,1,4.",
        "1,3,4,8",
    ),
    "python": ("What does Python print for print(sum(range(6)))?", "15"),
    "slice": ("What does print('blueberry'[1:4]) print in Python?", "lue"),
    "loop": (
        "What does this print in Python?\na=3\nfor i in range(4): a+=i\nprint(a)",
        "9",
    ),
    "json": ('Read {"a":{"b":[2,17,8]}} and give the second value in a.b.', "17"),
    "unicode": ("用阿拉伯数字回答：三十二加十七是多少？", "49"),
    "french": ("Réponds avec un chiffre. Combien de côtés a un triangle ?", "3"),
    "es": ("¿Cuál es la capital de Perú? Solo el nombre.", "Lima"),
    "color": (
        "A blue box is inside a red box inside a green one. What color is the innermost box?",
        "blue",
    ),
    "state": (
        "Ada put a pen in drawer A. Bea moved it to drawer C. Where is the pen now? Letter only.",
        "C",
    ),
    "identifier": (
        "Copy exactly the string between brackets: [Crane-A730-009].",
        "Crane-A730-009",
    ),
    "lookup": (
        "In this list, which ID belongs to Pine? Oak 3902, Pine 9213, Ash 9023.",
        "9213",
    ),
    "units": ("How many millimetres in 2.75 metres? Digits only.", "2750"),
    "calendar": ("What day of the week follows Friday?", "Saturday"),
    "logic": (
        "Every dax is blue. No blue things are green. Can a dax be green? Answer yes or no.",
        "no",
    ),
}


def check(name, question, expected, model="hy41", port=None):
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": question
                + "\nReturn only the answer, no explanation or punctuation around it.",
            }
        ],
        "temperature": 0,
        "max_tokens": 32,
        "logprobs": True,
        "top_logprobs": 5,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if port is None:
        port = 36080 if model == "qwen4" else 18441
    with post(body, port=port) as response:
        data = json.load(response)
    choice = data["choices"][0]
    actual = choice["message"]["content"].strip()
    scores = choice["logprobs"]["content"]
    return {
        "case": name,
        "expected": expected,
        "actual": actual,
        "pass": actual.casefold() == expected.casefold(),
        "first": scores[0]["top_logprobs"],
        "usage": data["usage"],
        "timings": data["timings"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", choices=("hy41", "qwen4"), default="hy41")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    passed = 0
    start = time.monotonic()
    with args.results.open("x") as out:
        for name, pair in CASES.items():
            row = check(name, *pair, model=args.model, port=args.port)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            passed += row["pass"]
    print(f"{passed}/{len(CASES)} in {time.monotonic() - start:.2f} s")


if __name__ == "__main__":
    main()
