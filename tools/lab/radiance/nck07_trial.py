"""Run Nano A then B under a whole-machine gpu lease. See RADIANCE_EXTENSIONS.md.

Each trial has a fresh native owner and evidence directory. Never pool a profiled
run with throughput samples. Use --explain-only for a card-free config check.
"""

import argparse
import errno
import json
import re
import resource
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[2] / "engines/radiance/configs"
PORT = 18416
URL = f"http://127.0.0.1:{PORT}"
DENSE = ("pair", "three")


def schedule(mode):
    if mode == "quality":
        return [(a, "quality") for a in ("reference", "pair", "three")]
    if mode == "repeat":
        return [(a, "repeat") for a in DENSE]
    if mode == "abba":
        return [(a, "wall") for a in ("pair", "three", "three", "pair")]
    return [
        (a, kind)
        for kind in (["decode", "prefill"] if mode == "profile" else ["wall"])
        for a in DENSE
    ]


def config(arm, kind):
    reference = arm == "reference"
    name = "nemochonk-r9700" if reference else f"nemochonk-tp3-{arm}"
    path = CONFIGS / "candidates" / f"{name}.yaml"
    text = path.read_text()
    if kind in ("prefill", "decode"):
        text = text.replace("    tp: 3\n", "    tp: 3\n    profile-ops: true\n")
    doc = yaml.safe_load(text)
    model = doc["models"]["nemochonk"]
    if kind == "quality":
        model.update(
            {"num-speculative-tokens": 0, "max-model-len": 8192, "max-num-seqs": 1}
        )
        doc["server"]["port"] = PORT
        text = yaml.safe_dump(doc, sort_keys=False)
    if (
        doc["cards"] != ([0] if reference else [0, 1, 2])
        or doc["server"]["host"] != "127.0.0.1"
        or doc["server"]["port"] != PORT
        or model.get("profile-ops", False) != (kind in ("prefill", "decode"))
    ):
        raise ValueError(f"unexpected candidate settings in {name}")
    return name, text, model


def check_spans(log, arm):
    expected = set()
    model = config(arm, "wall")[2]
    layout = dict(entry.split("=") for entry in model["tp-ownership"].split(";"))
    widths = list(map(int, layout["ffn"].split(",")))
    for i, dense in enumerate(widths):
        expected.add(
            f"Nano rank {i} q={16 if i == 2 else 0} gdp={4 if i == 2 else 10}@{10 * i} "
            f"dense={dense}@{sum(widths[:i])} shared={1024 if i == 2 else 1536}@{1536 * i} "
            f"experts={104 if i == 2 else 204}@{204 * i}"
        )
    found = set(
        re.findall(
            r"Nano rank \d+ q=\d+ gdp=\d+@\d+ dense=\d+@\d+ shared=\d+@\d+ experts=\d+@\d+",
            log,
        )
    )
    if found != expected:
        raise RuntimeError(f"unexpected rank geometry {found ^ expected}")


def ready(proc, session, arm):
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"owner exited {proc.returncode}, see {session.parent}")
        try:
            with urllib.request.urlopen(URL + "/v1/models", timeout=3) as response:
                ids = {m["id"] for m in json.load(response)["data"]}
        except OSError:
            time.sleep(2)
            continue
        if "nemochonk" not in ids:
            raise RuntimeError(f"unexpected model list {ids}")
        logs = list(session.glob("engine-*.log"))
        if len(logs) != 1:
            raise RuntimeError(f"expected a single engine log, found {logs}")
        check_spans(logs[0].read_text(errors="replace"), arm)
        return logs[0]
    raise TimeoutError(f"readiness timeout in {session}")


def snapshot(path):
    with path.open("w") as f:
        subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--showpids"], stdout=f, check=True
        )


def check_quality(result):
    scores = result["all"]
    mean = scores["kld"]["mean"]
    tail = scores["kld"]["p99_9"]
    top = scores["top1_agreement"]
    return (
        scores["positions"] > 0
        and 0 <= mean <= 0.00307
        and 0 <= tail <= 0.084
        and 0.968 <= top <= 1
    )


def quality(args, run, arm, owner, common):
    ref = args.out / "ref"
    if arm == "reference":
        ref.mkdir()
        flags = ["--kld-record", ref, "--kld-corpus", args.corpus.resolve()]
    else:
        flags = ["--kld-ref", ref, "--kld-out", run / "kld.json"]
    with (run / "quality.log").open("w") as f:
        subprocess.run(
            [owner, "quality", *common, "--run-dir", run / "session", *flags],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1200,
        )
    if arm != "reference":
        logs = list((run / "session").glob("engine-*.log"))
        if len(logs) != 1:
            raise RuntimeError(f"expected one KLD engine log in {run}")
        check_spans(logs[0].read_text(errors="replace"), arm)


def repeat(run):
    payload = {
        "model": "nemochonk",
        "messages": [{"role": "user", "content": "What is the capital of Norway?"}],
        "max_tokens": 1,
        "temperature": 0,
        "seed": 1,
        "logprobs": True,
        "top_logprobs": 1,
    }
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    first = set()
    with (run / "repeat.jsonl").open("w") as f:
        for _ in range(100):
            with urllib.request.urlopen(req, timeout=120) as res:
                choice = json.load(res)["choices"][0]
            token = choice["logprobs"]["content"][0]
            entry = (token["token"], token["logprob"])
            first.add(entry)
            print(json.dumps(entry, allow_nan=False), file=f, flush=True)
    (run / "distinct.txt").write_text(str(len(first)) + "\n")


def load(run, kind):
    if kind == "repeat":
        repeat(run)
        return
    if kind == "wall":
        with (run / "control.jsonl").open("w") as f:
            subprocess.run(
                [sys.executable, HERE / "nck02_control.py", str(PORT)],
                stdout=f,
                check=True,
                timeout=1800,
            )
        return
    length, count = (32, 256) if kind == "decode" else (8192, 1)
    payload = {
        "model": "nemochonk",
        "prompt": [1000 + i % 27000 for i in range(length)],
        "max_tokens": count,
        "temperature": 0,
        "ignore_eos": True,
    }
    req = urllib.request.Request(
        URL + "/v1/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as res:
        usage = json.load(res)["usage"]
    if (
        usage["completion_tokens"] != count
        or usage["prompt_tokens"] != length
        or usage.get("prompt_tokens_details", {}).get("cached_tokens")
    ):
        raise RuntimeError(f"unexpected profile workload {usage}")
    (run / "usage.json").write_text(json.dumps(usage) + "\n")


def wait_for_port():
    # A previous owner's rank processes may still be shutting down.
    for attempt in range(61):
        try:
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", PORT))
            return
        except OSError as err:
            if err.errno != errno.EADDRINUSE or attempt == 60:
                raise
            time.sleep(1)


def helper_config(text, run, budget):
    doc = yaml.safe_load(text)
    model = doc["models"]["nemochonk"]
    if budget not in (2, 4, 6, 8) or model["tp"] != 3:
        raise ValueError("expected TP3 and a 2/4/6/8 GiB helper")
    # The native heat ABI stores uint32 keys for kMaxLayers x experts.
    # Select high expert IDs across trunk layers before touching the draft.
    experts = sum(map(int, model["expert-split"].split(",")))
    seed = run / "id-order.hot-first"
    row = struct.Struct(f"<{experts}I")
    with seed.open("xb") as out:
        for layer in range(128):
            offset = experts if layer >= 72 else 0
            out.write(row.pack(*(offset + i for i in reversed(range(experts)))))
    bc = doc["x-bigcherry"]
    bc["helpers"] = [
        {
            "arch": "gfx1030",
            "count": 1,
            "placement": "head",
            "budget-mib": budget * 1024,
        }
    ]
    bc["handoff"] = {
        "heat": str(seed.resolve()),
        "heat-form": "hot-first",
        "histogram-period-s": 1,
    }
    return yaml.safe_dump(doc, sort_keys=False)


def trial(args, run, arm, kind):
    run.mkdir()
    name, text, model = config(arm, kind)
    budget = getattr(args, "helper_gib", 0)
    if budget and arm != "reference":
        text = helper_config(text, run, budget)
    cfg = run / (name + ".yaml")
    cfg.write_text(text)
    owner = args.build / "radiance_home/bin/bc-serve"
    common = [
        name,
        "--native-config",
        cfg,
        "--configs",
        CONFIGS,
        "--model-root",
        args.model_root,
        "--engine-binary",
        args.build / "bin/radiance",
    ]
    explain = subprocess.check_output([owner, "explain", *common, "--json"], text=True)
    (run / "explain.json").write_text(explain)
    values = json.loads(explain)["values"]
    if budget and arm != "reference":
        layout = values["layout"]
        cards, helpers = layout["engine_cards"], layout["helper_cards"]
        if len(cards) != 3 or len(helpers) != 1 or len(set(cards + helpers)) != 4:
            raise RuntimeError(f"unexpected helper topology {layout}")
    tuning = values.get("tuning", {})
    for key in () if arm == "reference" else ("expert-split", "tp-ownership"):
        if tuning[key.replace("-", "_")] != model[key]:
            raise ValueError(f"{name} lost {key}")
    if args.explain_only:
        return
    session = run / "session"
    snapshot(run / "before.log")
    wait_for_port()
    if kind == "quality":
        quality(args, run, arm, owner, common)
        return
    with (run / "owner.log").open("w") as f:
        proc = subprocess.Popen(
            [owner, "serve", *common, "--run-dir", session],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        try:
            (run / "owner.pid").write_text(f"{proc.pid}\n")
            log = ready(proc, session, arm)
            snapshot(run / "loaded.log")
            for phase in ("before", "after"):
                with urllib.request.urlopen(URL + "/metrics", timeout=10) as response:
                    (run / (phase + ".metrics")).write_bytes(response.read())
                if phase == "before":
                    load(run, kind)
            snapshot(run / "after.log")
        finally:
            if proc.poll() is None:
                try:
                    subprocess.run(
                        [owner, "stop", "--run-dir", session], timeout=90, check=True
                    )
                finally:
                    if proc.poll() is None:
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            proc.wait(timeout=60)
    if kind in ("prefill", "decode"):
        summary = subprocess.check_output(
            [sys.executable, HERE / "tp-profile-split.py", log, "--top", "12"],
            text=True,
        )
        (run / "profile.txt").write_text(summary)
        if set(re.findall(r"^  rank (\d+):", summary, re.MULTILINE)) != {"0", "1", "2"}:
            raise RuntimeError(f"incomplete profile in {log}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("build", "model-root", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--mode", choices=["ab", "abba", "profile", "quality", "repeat"], default="ab"
    )
    p.add_argument("--helper-gib", type=int, choices=(0, 2, 4, 6, 8), default=0)
    p.add_argument("--explain-only", action="store_true")
    p.add_argument("--corpus", type=Path, help="KLD corpus, required for quality mode")
    args = p.parse_args()
    if (
        args.mode == "quality"
        and not args.explain_only
        and (not args.corpus or not args.corpus.is_file())
    ):
        p.error("quality needs an existing --corpus")
    for attr in ("build", "model_root", "out"):
        setattr(args, attr, getattr(args, attr).resolve())
    args.out.mkdir(parents=True)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < 65536 and hard >= 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))
    for i, (arm, kind) in enumerate(schedule(args.mode)):
        run = args.out / f"{i + 1}-{arm}-{kind}"
        print(run, flush=True)
        trial(args, run, arm, kind)
    if args.mode == "quality" and not args.explain_only:
        outcomes = {
            path.parent.name: check_quality(json.loads(path.read_text()))
            for path in args.out.glob("*-quality/kld.json")
        }
        (args.out / "gates.json").write_text(json.dumps(outcomes) + "\n")
        if len(outcomes) != 2 or not all(outcomes.values()):
            raise SystemExit(f"quality failed {outcomes}")


if __name__ == "__main__":
    main()
