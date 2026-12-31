"""Verify the model can select a declared tool and consume a synthetic response."""

import argparse
import json

from capacity import post


def main(port=18441):
    body = {
        "model": "hy41",
        "temperature": 0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_bin",
                    "description": "Get the current storage bin for an inventory item.",
                    "parameters": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}},
                        "required": ["sku"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": "Use lookup_bin for SKU G17. Reply with the bin code only after the tool reports it.",
            }
        ],
    }
    with post(body, port=port) as response:
        message = json.load(response)["choices"][0]["message"]
    print(json.dumps(message))
    calls = message.get("tool_calls", [])
    if len(calls) != 1 or calls[0]["function"]["name"] != "lookup_bin":
        raise SystemExit("tool selection failed")
    call = calls[0]
    if json.loads(call["function"]["arguments"]) != {"sku": "G17"}:
        raise SystemExit("unexpected tool arguments")
    body["messages"].extend(
        [
            message,
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": '{"bin":"PINE-492"}',
            },
        ]
    )
    with post(body, port=port) as response:
        answer = json.load(response)["choices"][0]["message"]["content"]
    print(answer)
    if answer.strip() != "PINE-492":
        raise SystemExit("tool result retrieval failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=18441)
    main(cli.parse_args().port)
