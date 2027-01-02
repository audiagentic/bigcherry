"""load.py PORT CLIENTS ROUNDS SET: fixed prompts, 512 tokens each; tok/s and step time from /metrics."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "tools/lab/radiance")
from gate_e_load import EASY, REAL

port, clients, rounds, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
base = f"http://127.0.0.1:{port}"
get = lambda p: urllib.request.urlopen(base + p, timeout=60).read().decode()
model = json.loads(get("/v1/models"))["data"][0]["id"]


def metrics():
    out = {}
    for line in get("/metrics").splitlines():
        if line.startswith(("radiance:engine_step_seconds_decode_total", "radiance:engine_steps_decode_total")):
            key = line.split("{")[0].split()[0]
            out[key] = out.get(key, 0.0) + float(line.split()[-1])
    return out


def one(text):
    body = {"model": model, "max_tokens": 512, "temperature": 0, "ignore_eos": True,
            "messages": [{"role": "user", "content": text}]}
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=900))["usage"]["completion_tokens"]


prompts = {"easy": EASY, "real": REAL}[name]
before, begin, total = metrics(), time.monotonic(), 0
with ThreadPoolExecutor(clients) as pool:
    for r in range(rounds):
        total += sum(pool.map(one, [prompts[(r * clients + i) % 8] for i in range(clients)]))
wall, after = time.monotonic() - begin, metrics()
d = {k: after[k] - before.get(k, 0) for k in after}
steps = d.get("radiance:engine_steps_decode_total", 0)
print(json.dumps({"set": name, "clients": clients, "tokens": total, "tok_s": round(total / wall, 1), "steps": steps,
                  "ms_step": round(1000 * d.get("radiance:engine_step_seconds_decode_total", 0) / steps, 3) if steps else None,
                  "tok_step": round(total / steps, 2) if steps else None}))
