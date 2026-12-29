"""Live checks. Each measurement gets private state and the same stock layout on both builds."""
import contextlib
import io
import json
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import arm_yaml
import flashnext_parity
import gate_e_load
import needle_probe
import yaml
from bigcherry.bench import served_run, workloads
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
    disk: str

    def command(self, run_dir):
        return super().command(run_dir) + ["--keep-cache-dir", self.ram, "--keep-cache-disk-dir", self.disk]


def arm(args, build, name, folder, cache=None, quality=False, step=None):
    doc = config(name, quality)
    doc["server"]["port"] = SETTINGS["port"]
    if step:
        model, = doc["models"].values()
        model["max-num-batched-tokens"] = step
    arm_file = folder / f"{name}.yaml"
    arm_file.write_text(yaml.safe_dump(doc, sort_keys=False))
    arm_yaml.resolve_bundle_seeds(PRODUCTION / arm_file.name, arm_file, ROOT)
    pinned = served_run.pin_power_profile(arm_file, "stock", folder / "stock.yaml")
    common = build, name, pinned, PRODUCTION, args.model_root, args.work_root
    return SwitchArm(*common, ram=cache[0], disk=cache[1]) if cache else served_run.Arm(*common)


def counters(url):
    with urllib.request.urlopen(url + "/metrics", timeout=30) as response:
        lines = response.read().decode().splitlines()
    return tuple(sum(float(line.split()[-1]) for line in lines if line.startswith("radiance:" + key))
                 for key in ("engine_step_seconds_decode_total", "engine_steps_decode_total"))


def context(url, reply_tokens=40):
    model, text = served_model(url), needle_probe.corpus()
    ratio = needle_probe.chars_per_token(url, model, text, 300)
    seconds, steps = counters(url)
    result = needle_probe.case(url, model, text, ratio, SETTINGS["context_tokens"], .5, 0, 42, 300,
                              reply_tokens=reply_tokens)
    end, count = counters(url)
    if not result["hit"] or count <= steps or end <= seconds:
        raise ValueError("long-context retrieval or step counters failed")
    return {"context_ms_step": 1000 * (end - seconds) / (count - steps)}


def quality(args, build, name, folder, ref, step):
    folder.mkdir()
    a = arm(args, build, name, folder, quality=True, step=step)
    output = folder / "score.json"
    with (folder / "quality.log").open("w") as log:
        subprocess.run([a.bc_serve, "quality", name, "--native-config", a.native_config, "--configs", a.configs,
                        "--model-root", a.model_root, "--engine-binary", a.engine_binary, "--run-dir", folder / "run",
                        "--kld-ref", ref, "--kld-out", output], stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=5400)
    scores = json.loads(output.read_text())["all"]
    return {"mean": scores["kld"]["mean"], "p99": scores["kld"]["p99"], "top1": 100 * scores["top1_agreement"]}


def switch(args, build, name, folder):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as ram, tempfile.TemporaryDirectory(dir=folder) as disk:
        for index, layout in enumerate((name, SETTINGS["switch_to"], name)):
            path = folder / str(index)
            path.mkdir()
            a = arm(args, build, layout, path, (ram, disk))
            start = time.monotonic()
            with served_run.served(a, path, start_timeout_s=600) as (url, _):
                reload_s = time.monotonic() - start
                model = served_model(url)
                # Each leg asks for its own word, so an answer left from an earlier one cannot pass. The word comes
                # last: the third leg still shares the first one's long prefix, which is what the cache check needs.
                word = SWITCH_WORDS[index]
                for number in range(3 if index != 1 else 1):
                    prompt = (f"File {number}. " + gate_e_load.long_prompt() +
                              f"\nEnd of notes. The code word is {word}. What is the code word? Answer with that one word.")
                    reply, _ = needle_probe.chat(url, model, prompt, 12, 300)
                    usage = reply["usage"]
                    if reply["choices"][0]["message"]["content"].strip().lower() != word:
                        raise ValueError("wrong switch answer")
                    if index == 2 and usage["prompt_tokens_details"]["cached_tokens"] < usage["prompt_tokens"] // 2:
                        raise ValueError(f"lost conversation {number}")
                with urllib.request.urlopen(url + "/sessions?fresh=1", timeout=30) as response:
                    status = json.load(response)
                if (status["moved"]["failures"] or status["reclaim_waits"]
                        or (index == 2 and not status["moved"]["restored_tokens"])):
                    raise ValueError("cache restore failed or blocked")
                stop = time.monotonic()
            if index == 0:
                stop_s = time.monotonic() - stop
    return {"stop_s": stop_s, "reload_s": reload_s}


def measure(args, build, name, checks, ref):
    folder = Path(tempfile.mkdtemp(prefix=name + "-", dir=args.out))
    print(build.name, name, checks, folder, flush=True)
    result = {}
    shared = set(checks) - {"quality", "switch"}
    if shared:
        a = arm(args, build, name, folder)
        with served_run.served(a, folder, start_timeout_s=600) as (url, manifest):
            print("Runtime", workloads.manifest_info(manifest)["options"], flush=True)
            if "long-prompt" in shared:
                _, seconds = flashnext_parity._completion(url, "\n".join(reversed(gate_e_load.REAL * 12)), 300)
                result["long-prompt"] = {"cold_first_s": seconds}
            if "speed" in shared:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    if gate_e_load.main(SETTINGS["port"]):
                        raise ValueError("Gate E load failed")
                result["speed"] = next(loads("load sample: " + out.getvalue()))[1]
            if "long-context" in shared:
                result["long-context"] = context(url, SETTINGS["layout"][name].get("reply_tokens", 40))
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
