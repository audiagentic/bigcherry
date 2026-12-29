"""Live checks. Each measurement gets private state and the same stock layout on both builds."""
import contextlib
import io
import json
import math
import random
import re
import struct
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import arm_yaml
import cache_restore
import flashnext_parity
import gate_e_load
import needle_probe
import yaml
from bigcherry.bench import reuse, served_run, workloads
from bigcherry.bench.served_model import served_model
from comparison_records import HERE, SETTINGS, loads

ROOT = HERE.parents[2] / "layouts/radiance"
PRODUCTION = ROOT / "production"
SWITCH_WORDS = ("juniper", "falcon", "cobalt")


def config(name, quality=False):
    path = PRODUCTION / f"{name}.yaml"
    doc = yaml.safe_load(path.read_bytes())
    spec = SETTINGS["layout"][name]
    if quality and "quality_layout" in spec:
        model, = doc["models"].values()
        doc = yaml.safe_load((ROOT / spec["quality_layout"]).read_bytes())
        # Keep the reference topology but score the weights being shipped.
        target, = doc["models"].values()
        target["model"] = model["model"]
    if quality:
        # A KL run is text only, with no drafting: the engine refuses a placement for an encoder it does not build, and
        # a coupled draft chain (draft-verify block turns coupling on) without a drafter.
        for target in doc["models"].values():
            for key in ("vision-tower-placement", "draft-coupling", "draft-verify"):
                target.pop(key, None)
    return doc


@dataclass(frozen=True, kw_only=True)
class SwitchArm(served_run.Arm):
    ram: str
    disk: str | None

    def command(self, run_dir):
        command = super().command(run_dir) + ["--keep-cache-dir", self.ram]
        return command + ["--keep-cache-disk-dir", self.disk] if self.disk else command


def arm(args, build, name, folder, cache=None, quality=False, step=None, default_power=False):
    doc = config(name, quality)
    doc["server"]["port"] = SETTINGS["port"]
    if step:
        model, = doc["models"].values()
        model["max-num-batched-tokens"] = step
    arm_file = folder / f"{name}.yaml"
    arm_file.write_text(yaml.safe_dump(doc, sort_keys=False))
    arm_yaml.resolve_bundle_seeds(PRODUCTION / arm_file.name, arm_file, ROOT)
    if default_power:
        return served_run.Arm(build, name, arm_file, PRODUCTION, args.model_root, args.work_root, allow_power_apply=True)
    pinned = served_run.pin_power_profile(arm_file, "stock", folder / "stock.yaml")
    common = build, name, pinned, PRODUCTION, args.model_root, args.work_root
    return SwitchArm(*common, ram=cache[0], disk=cache[1]) if cache else served_run.Arm(*common)


def counters(url, keys=("engine_step_seconds_decode_total", "engine_steps_decode_total")):
    with urllib.request.urlopen(url + "/metrics", timeout=30) as response:
        lines = response.read().decode().splitlines()
    return tuple(sum(float(line.split()[-1]) for line in lines if line.startswith("radiance:" + key))
                 for key in keys)


def token_count(url, model, prompt):
    request = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "chat_template_kwargs": {"enable_thinking": False}}
    count = reuse.post(url, "/tokenize", request, 300)["count"]
    if count <= 0:
        raise ValueError("invalid token count")
    return count


def hidden_fact(url, model, target):
    """Size a fixed passage with the serving tokenizer before doing any inference."""
    text = needle_probe.corpus()
    rng = random.Random(42)
    code = f"{rng.choice(needle_probe.WORDS)}-{rng.randrange(1000, 9999)}-{rng.choice(needle_probe.WORDS)}"
    chars = 3 * target
    for _ in range(12):
        # Keep the start fixed. Changing regions between estimates changes the token density.
        passage = text[:chars]
        prompt = needle_probe.build(passage, 1, len(passage) + 400, .5, rng, code)
        body, question = prompt.rsplit("\n\n", 1)
        for _ in range(3):
            prompt = body + "\n\n" + question
            count = token_count(url, model, prompt)
            if count == target:
                return prompt, code
            if not 0 < target - count <= 64:
                break
            body += " ." * (target - count)
        chars = int(len(passage) * (target - 32) / count)
    raise ValueError(f"cannot size hidden fact prompt to {target} tokens (last count {count})")


def context(url, model, reply_tokens, chat_overhead):
    target = SETTINGS["context_tokens"]
    prompt, code = hidden_fact(url, model, target - chat_overhead)
    seconds, steps = counters(url)
    response, _ = needle_probe.chat(url, model, prompt, reply_tokens, 300)
    end, count = counters(url)
    answer = response["choices"][0]["message"]["content"] or ""
    if code not in answer:
        raise ValueError(f"WRONG_ANSWER hidden fact: expected {code}, got {answer[:120]}")
    actual = response["usage"]["prompt_tokens"]
    if actual != target:
        raise ValueError(f"hidden fact expected {target} prompt tokens, got {actual}")
    if count <= steps or end <= seconds:
        raise ValueError("decode counters did not advance")
    return {"context_ms_step": 1000 * (end - seconds) / (count - steps), "prompt_tokens": actual}


def quick(url, reply_tokens):
    model = served_model(url)

    def ask(word, follow=False):
        prompt = f"The code word is {word}. What is the code word? Answer with just the word."
        messages = [{"role": "user", "content": prompt}]
        for _ in range(2 if follow else 1):
            response = needle_probe.post(url, {"model": model, "messages": messages, "temperature": 0,
                                         "max_tokens": reply_tokens, "stream": False,
                                         "chat_template_kwargs": {"enable_thinking": False}}, 300)
            answer = response["choices"][0]["message"]["content"] or ""
            if not re.search(rf"\b{word}\b", answer, re.IGNORECASE):
                raise ValueError(f"WRONG_ANSWER expected {word}, got {answer[:120]}")
            messages.extend([{"role": "assistant", "content": answer},
                             {"role": "user", "content": "What was the code word again?"}])

        return prompt, response["usage"]["prompt_tokens"]

    # Chat and /tokenize can render different template delimiters. Measure that difference
    # on the short request and verify the actual long request independently.
    prompt, used = ask("apricot")
    timing = context(url, model, reply_tokens, used - token_count(url, model, prompt))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(ask, ("ruby", "plum", "peach", "elm", "pine", "oak", "lime", "olive")))
    ask("cobalt", follow=True)
    return timing


def read_scores(path):
    scores = json.loads(path.read_bytes())["all"]
    # KLD stores NLL for the actual next token. At probability >= .9 the
    # reference winner is known even without the rest of the distribution.
    raw = path.with_suffix(".json.rows").read_bytes()
    if len(raw) != 16 * scores["positions"]:
        raise ValueError("incomplete KLD position report")
    sure = changed = 0
    for _, _, nll, agrees in struct.iter_unpack("<ffff", raw):
        if nll <= -math.log(.9):
            sure += 1
            changed += int(agrees == 0)
    return {"mean": scores["kld"]["mean"], "p99": scores["kld"]["p99"],
            "top1": 100 * scores["top1_agreement"], "ppl": scores["ppl"]["candidate"],
            "sure": sure, "sure_changed": changed}


def quality(args, build, name, folder, ref, step):
    folder.mkdir()
    a = arm(args, build, name, folder, quality=True, step=step)
    output = folder / "score.json"
    with (folder / "quality.log").open("w") as log:
        subprocess.run([a.bc_serve, "quality", name, "--native-config", a.native_config, "--configs", a.configs,
                        "--model-root", a.model_root, "--engine-binary", a.engine_binary, "--run-dir", folder / "run",
                        "--kld-ref", ref, "--kld-out", output], stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=5400)
    return read_scores(output)


def bounded_save(folder):
    state = json.loads((folder / served_run.RUN_SUBDIR / "session.json").read_text())
    result = state.get("cache_save", "")
    fields = dict(part.split("=", 1) for part in result.split()[1:] if "=" in part)
    print(result, flush=True)
    if (not result.startswith("saved ") or fields["limit"] != "mailbox"
            or not 0 < int(fields["kept"]) < int(fields["held"])):
        raise ValueError("expected a partial RAM save with helper mailbox space reserved")
    return fields


def switch(args, build, name, folder):
    full = getattr(args, "full_switch", False)
    away = SETTINGS["switch_to"]
    notes = gate_e_load.long_prompt()
    count = SETTINGS["fill_conversations"] if full else 3
    with tempfile.TemporaryDirectory(dir="/dev/shm") as ram, tempfile.TemporaryDirectory(dir=folder) as disk:
        if full:
            # Let the owner learn the actual helper mailbox size before filling the folder.
            warm = folder / "mailbox"
            warm.mkdir()
            a = arm(args, build, away, warm, (ram, None))
            with served_run.served(a, warm, start_timeout_s=600) as (url, _):
                cache_restore.snapshot(url)
        for index, layout in enumerate((name, away, name)):
            path = folder / str(index)
            path.mkdir()
            a = arm(args, build, layout, path, (ram, None if full else disk))
            start = time.monotonic()
            with served_run.served(a, path, start_timeout_s=600) as (url, _):
                reload_s = time.monotonic() - start
                # A new server reused this port. Its model ID can differ from the previous leg.
                model = served_model(url)
                # Change the requested answer after the common prefix to catch stale replies.
                word = SWITCH_WORDS[index]
                numbers = (range(count), range(1), range(count - 3, count))[index]
                for number in numbers:
                    body = (notes * 20)[:105000] if full and index != 1 else notes
                    added = cache_restore.conversation(url, model, number, body, word, returning=index == 2,
                                                       overlap=full)
                    print(layout, number, "fresh tokens", added, flush=True)
                cache_restore.snapshot(url, full)
                stop = time.monotonic()
            if index == 0:
                stop_s = time.monotonic() - stop
                if full:
                    fields = bounded_save(path)
                    print("save GiB/s over stop", int(fields["bytes"]) / 2**30 / stop_s, flush=True)
    return {"stop_s": stop_s, "reload_s": reload_s}


def watch_progress(finished, read):
    """Watch the active request, including the long prefill before its first token."""
    last = read()
    changed = time.monotonic()
    while not finished():
        now = time.monotonic()
        current = read()
        if any(new > old for new, old in zip(current, last, strict=True)):
            changed = now
        elif now - changed >= 60:
            raise RuntimeError("prefill and decode stalled for 60 s at maximum context")
        last = current


def soak(url):
    """Fill the 27B context once. A cold prefill alone can take over ten minutes."""
    from recall import served_max_len

    model = served_model(url)
    limit = served_max_len(url, 30)
    reply = 128
    sample, _ = needle_probe.chat(url, model, "Count to ten.", reply, 120)
    overhead = sample["usage"]["prompt_tokens"] - token_count(url, model, "Count to ten.")
    prompt, code = hidden_fact(url, model, limit - reply - overhead)

    def read():
        return counters(url, ("prefill_tokens_total", "decode_tokens_total"))

    before = read()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        request = pool.submit(needle_probe.chat, url, model, prompt, reply, 3600)
        watch_progress(lambda: wait([request], timeout=5).done, read)
        response, seconds = request.result()
    finally:
        # On a stall let served() stop the server before waiting for the HTTP client.
        pool.shutdown(wait=False)
    usage = response["usage"]
    choice = response["choices"][0]
    if (usage["prompt_tokens"] != limit - reply or not 0 < usage["completion_tokens"] <= reply
            or choice["finish_reason"] not in ("length", "stop")):
        raise ValueError(f"expected {limit - reply} prompt tokens and a complete reply, got {usage}")
    if any(end <= start for start, end in zip(before, read(), strict=True)):
        raise RuntimeError("prefill or decode stalled at maximum context")
    prompt_s = response["timings"]["ttft_ms"] / 1000
    reply_s = seconds - prompt_s
    found = code in (choice["message"]["content"] or "")
    print(f"27B maximum context: prompt {prompt_s:.2f} s, reply {reply_s:.2f} s, hidden word found={found}", flush=True)
    return {"context": limit, "seconds": seconds, "prompt_s": prompt_s, "reply_s": reply_s,
            "prompt_tokens": usage["prompt_tokens"], "reply_tokens": usage["completion_tokens"]}


def measure(args, build, name, checks, ref):
    folder = Path(tempfile.mkdtemp(prefix=name + "-", dir=args.out))
    print(build.name, name, checks, folder, flush=True)
    result = {}
    if "soak" in checks:
        try:
            with served_run.served(arm(args, build, name, folder, default_power=True),
                                   folder, start_timeout_s=600) as (url, _):
                result["soak"] = soak(url)
        except Exception as exc:
            raise RuntimeError(f"{name}/soak: {exc}") from exc
    shared = set(checks) - {"quality", "switch", "soak"}
    if shared:
        a = arm(args, build, name, folder)
        with served_run.served(a, folder, start_timeout_s=600) as (url, manifest):
            runtime = workloads.manifest_info(manifest)
            if not runtime["manifest"]:
                raise ValueError(f"{name}: missing start report")
            print("Runtime", runtime["options"], flush=True)
            if "long-prompt" in shared:
                _, seconds = flashnext_parity._completion(url, "\n".join(reversed(gate_e_load.REAL * 12)), 300)
                result["long-prompt"] = {"cold_first_s": seconds}
            if "speed" in shared:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    if gate_e_load.main(SETTINGS["port"]):
                        raise ValueError("Gate E load failed")
                result["speed"] = next(loads("load sample: " + out.getvalue()))[1]
            if "quick" in shared:
                result["quick"] = quick(url, SETTINGS["layout"][name].get("reply_tokens", 40))
                if getattr(args, "save_graphs", False):
                    graphs = args.out / "graphs"
                    graphs.mkdir(exist_ok=True)
                    with urllib.request.urlopen(url + "/graph", timeout=60) as response:
                        graph = json.load(response)
                    if not graph.get("ops"):
                        raise ValueError(f"{name}: empty graph")
                    (graphs / (name + ".json")).write_text(json.dumps(graph) + "\n")
    if "quality" in checks:
        result["quality"] = quality(args, build, name, folder / "quality", ref, None)
        step = SETTINGS["layout"][name].get("other_step")
        if step:
            other = quality(args, build, name, folder / "other", ref, step)
            result["quality"].update({"other_" + k: v for k, v in other.items()})
    if "switch" in checks:
        result["switch"] = switch(args, build, name, folder)
    print(result, flush=True)
    return result
