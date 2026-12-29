"""Check a real RAM restore after pressure in Gate E or a model switch in the comparison gate."""
import json
import sys
import urllib.request
from pathlib import Path

import arm_yaml
import gate_e_load
import needle_probe

CAP = 16384


def capped(base, dest, port):
    import yaml
    model, = yaml.safe_load(base.read_text())["models"]
    arm_yaml.write_arm(base, dest, ["x-bigcherry.power.profile=stock", f"server.port={port}",
                                    f"models.{model}.kv-cache-tokens={CAP}",
                                    f"models.{model}.max-model-len={CAP}",
                                    "x-bigcherry.memory.host-kv-mib=4096"])


def read(url, path):
    with urllib.request.urlopen(url + path, timeout=30) as response:
        return json.load(response)


def snapshot(url, overlap=True):
    state = read(url, "/sessions?fresh=1")
    if overlap and state["cache_method"] != "overlap":
        raise ValueError(f"expected overlap, got {state['cache_method']}")
    if not state["tiers"]["host"] or state["reclaim_waits"] or state["moved"]["failures"]:
        raise ValueError("RAM tier missing, failed or blocked")
    return state


def conversation(url, model, number, notes, word, *, returning=False, overlap=True):
    prompt = (f"File {number}. " + notes +
              f"\nEnd of notes. The code word is {word}. What is the code word? Answer with that one word.")
    if returning:
        before = snapshot(url, overlap)["moved"]["restored_tokens"]
    reply, _ = needle_probe.chat(url, model, prompt, 512, 300)
    usage = reply["usage"]
    if reply["choices"][0]["message"]["content"].strip().lower().strip(" .!") != word:
        raise ValueError(f"wrong answer for conversation {number}")
    tokens = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if returning:
        restored = snapshot(url, overlap)["moved"]["restored_tokens"] - before
        if restored <= 0 or cached < tokens // 2:
            raise ValueError(f"lost conversation {number}: {cached}/{tokens} reused, {restored} restored")
        print(f"return={number} reused={cached} restored={restored}", flush=True)
    return tokens - cached


def probe(url):
    model = read(url, "/v1/models")["data"][0]["id"]
    capacity = snapshot(url)["pool"]["tokens_total"]
    if not 0 < capacity <= CAP + 1024:
        raise ValueError(f"unexpected capped pool: {capacity}")
    notes = "\n".join(gate_e_load.REAL * 24)[:20500]
    conversation(url, model, 0, notes, "juniper")
    pressure = 0
    for number in range(1, 12):
        pressure += conversation(url, model, number, notes, "falcon")
        if pressure > capacity:
            break
    else:
        raise ValueError("insufficient eviction pressure")
    conversation(url, model, 0, notes, "juniper", returning=True)


if __name__ == "__main__":
    if sys.argv[1] == "arm":
        capped(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        probe(f"http://127.0.0.1:{int(sys.argv[1])}")
