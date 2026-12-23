# RSC47 depth check: depth.py PORT OUT. One cold prompt at 95% of the served length with keys at 5/25/50/75/95%.
# Filler and keys are recall.py's (imported); only the number of keys and the request differ.
import json, random, sys, time, urllib.request
import recall

url, out = f"http://127.0.0.1:{sys.argv[1]}", sys.argv[2]
DEPTHS = (5, 25, 50, 75, 95)
rng = random.Random(recall.FILL_SEED ^ 0xD3E9)
KEYS = list(zip(rng.sample(range(100, 1000), 5), [f"{rng.getrandbits(32):08x}" for _ in range(5)]))

def call(path, body=None, timeout=3600):
    req = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

info = call("/v1/models")["data"][0]
model, served = info["id"], info["max_model_len"]

def ask(prompt, limit):
    return call("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": limit, "temperature": 0})

def prompt(n):
    sents = recall.filler(n)
    for (room, code), depth in sorted(zip(KEYS, DEPTHS), key=lambda x: -x[1]):
        sents.insert(int(n * depth / 100), recall.needle_text(room, code))
    rooms = ", ".join(str(r) for r, _ in KEYS)
    return ("Read the following archive notes carefully; some of them state vault codes.\n\n" + " ".join(sents) +
            f"\n\nQuestion: What are the vault codes for rooms {rooms}? Answer with the five codes, one per line, as 'room: code'.")

canary = ask("What is the capital of France? Answer in one word.", 2000)["choices"][0]["message"]
print(f"served={served} model={model} canary={(canary.get('content') or '')[:40]!r}", flush=True)
p0, p1 = (ask(prompt(n), 1)["usage"]["prompt_tokens"] for n in (0, 2000))
target = int(served * 0.95)
n = int((target - p0) / ((p1 - p0) / 2000))
start = time.monotonic()
r = ask(prompt(n), 4096)
m = r["choices"][0]["message"]
text = m.get("content") or ""
found = [code in text for _, code in KEYS]
u = r["usage"]
json.dump({"served": served, "usage": u, "seconds": time.monotonic() - start, "found": found, "keys": KEYS, "reply": text,
           "reasoning": (m.get("reasoning_content") or "")[-2000:], "finish": r["choices"][0]["finish_reason"]}, open(out, "w"), indent=1)
print(f"prompt={u['prompt_tokens']} ({u['prompt_tokens'] / served:.3f}) cached={(u.get('prompt_tokens_details') or {}).get('cached_tokens')} "
      f"completion={u['completion_tokens']} seconds={time.monotonic() - start:.0f} finish={r['choices'][0]['finish_reason']} found={sum(found)}/5 {found}")
