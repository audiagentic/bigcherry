"""Decode-only load at 1 and then 8 clients; the stamp file is split where the first load ended."""
import json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

port, out = sys.argv[1], sys.argv[2]
base = f"http://127.0.0.1:{port}"
TOPICS = ("a suspension bridge", "a jet engine", "a nuclear reactor", "a combustion engine", "a heat pump",
          "a gyroscope", "a violin", "a refrigerator")


def get(path):
    return urllib.request.urlopen(base + path, timeout=60).read().decode()


def counter(name):
    return sum(float(v) for v in re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? (\S+)$", get("/metrics"), re.M))


model = json.loads(get("/v1/models"))["data"][0]["id"]


def one(topic, tokens):
    body = {"model": model, "temperature": 0, "max_tokens": tokens, "ignore_eos": True,
            "messages": [{"role": "user", "content": f"Explain in detail how {topic} works."}]}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    n = json.load(urllib.request.urlopen(req, timeout=900))["usage"]["completion_tokens"]
    if n < tokens:
        raise SystemExit(f"{n} of {tokens} tokens")


def stamps():
    try:
        with open(out + "/run/dispatch-stamps.csv") as f:
            return f.readlines()
    except OSError:
        return []


one(TOPICS[0], 32)  # warm
done = len(stamps())
for clients, tokens in ((1, 800), (8, 400)):
    steps, seconds = counter("radiance:engine_steps_decode_total"), counter("radiance:engine_step_seconds_decode_total")
    with ThreadPoolExecutor(clients) as pool:
        list(pool.map(lambda t: one(t, tokens), TOPICS[:clients]))
    time.sleep(3)
    steps = counter("radiance:engine_steps_decode_total") - steps
    seconds = counter("radiance:engine_step_seconds_decode_total") - seconds
    lines = stamps()
    with open(f"{out}/stamps-{clients}.csv", "w") as f:
        f.writelines(lines[:1] + lines[max(done, 1):])
    print(f"{clients} clients: {int(steps)} decode steps, {1000 * seconds / steps:.2f} ms a step (stamped run), "
          f"{len(lines) - done} stamp lines", flush=True)
    with open(f"{out}/steps-{clients}.txt", "w") as f:
        f.write(f"{int(steps)} {1000 * seconds / steps:.3f}\n")
    done = len(lines)
