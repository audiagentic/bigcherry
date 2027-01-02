"""long.py PORT N TAG: N cold long prompts; time to first token and the reply."""
import json, sys, time, urllib.request
sys.path.insert(0, "<checkout>/tools/lab/radiance")
from gate_e_load import long_prompt
port, n, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
base = f"http://127.0.0.1:{port}"
model = json.load(urllib.request.urlopen(base + "/v1/models", timeout=60))["data"][0]["id"]
for i in range(n):
    body = {"model": model, "max_tokens": 32, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"Set {i}. " + long_prompt().split("\n\n", 1)[0] + "\n\n" + "\n\n".join([long_prompt().split("\n\n", 1)[1]] * 5)}]}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    begin, first, text, used = time.monotonic(), None, "", None
    for raw in urllib.request.urlopen(req, timeout=900):
        if not raw.startswith(b"data: ") or raw.startswith(b"data: [DONE]"):
            continue
        d = json.loads(raw[6:])
        used = d.get("usage") or used
        for c in d.get("choices", []):
            piece = c["delta"].get("content") or c["delta"].get("reasoning_content") or ""
            if piece and first is None:
                first = time.monotonic() - begin
            text += piece
    print(json.dumps({"tag": tag, "i": i, "first_s": round(first, 3), "prompt_tokens": used and used["prompt_tokens"], "reply": text}))
