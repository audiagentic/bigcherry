"""Run Nano A then B under a whole-machine gpu lease. See RADIANCE_EXTENSIONS.md.

Each trial has a fresh native owner and evidence directory. Never pool a profiled
run with throughput samples. Use --explain-only for a card-free config check.
"""

import argparse
import errno
import json
import math
import re
import resource
import socket
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[2] / "layouts/radiance/production"
PORT = 18416


def endpoint(port):
    return f"http://127.0.0.1:{port}"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


DENSE = ("pair", "three")


def schedule(mode):
    if mode == "quality":
        return [(a, "quality") for a in ("reference", "pair", "three")]
    if mode in ("repeat", "depth", "load", "stats"):
        return [(a, mode) for a in DENSE]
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
        # Native KL evaluation disables media and declares no encoder tower.
        model.pop("vision-tower-placement", None)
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


def check_spans(log, model):
    expected = set()
    layout = dict(entry.split("=") for entry in model["tp-ownership"].split(";"))
    layout["experts"] = model["expert-split"]
    for i in range(3):

        def span(key, i=i):
            widths = list(map(int, layout[key].split(",")))
            return f"{widths[i]}@{sum(widths[:i])}"

        expected.add(
            f"Nano rank {i} q={16 if i == 2 else 0} gdp={span('lk')} "
            f"dense={span('ffn')} shared={span('shx')} experts={span('experts')}"
        )
    found = set(
        re.findall(
            r"Nano rank \d+ q=\d+ gdp=\d+@\d+ dense=\d+@\d+ shared=\d+@\d+ experts=\d+@\d+",
            log,
        )
    )
    if found != expected:
        raise RuntimeError(f"unexpected rank geometry {found ^ expected}")


def ready(proc, session, model, port=PORT):
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"owner exited {proc.returncode}, see {session.parent}")
        # The engine advertises /v1/models before the owner has finished
        # its canary. Occupying every slot then can starve that request.
        try:
            state = json.loads((session / "session.json").read_text())["state"]
        except FileNotFoundError:
            state = None
        if state != "running":
            time.sleep(1)
            continue
        try:
            with urllib.request.urlopen(
                endpoint(port) + "/v1/models", timeout=3
            ) as response:
                ids = {m["id"] for m in json.load(response)["data"]}
        except OSError:
            time.sleep(2)
            continue
        if "nemochonk" not in ids:
            raise RuntimeError(f"unexpected model list {ids}")
        logs = list(session.glob("engine-*.log"))
        if len(logs) != 1:
            raise RuntimeError(f"expected a single engine log, found {logs}")
        check_spans(logs[0].read_text(errors="replace"), model)
        return logs[0]
    raise TimeoutError(f"readiness timeout in {session}")


def snapshot(path):
    with path.open("w") as f:
        subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--showpids"], stdout=f, check=True
        )


def check_quality(result, mixed=False):
    scores = result["all"]
    mean = scores["kld"]["mean"]
    tail = scores["kld"]["p99_9"]
    top = scores["top1_agreement"]
    if mixed:
        return (
            scores["positions"] > 0
            and 0 <= mean <= 0.003
            and 0 <= tail <= 0.08
            and 0.97 <= top <= 1
        )
    return (
        scores["positions"] > 0
        and 0 <= mean <= 0.00307
        and 0 <= tail <= 0.084
        and 0.968 <= top <= 1
    )


def quality(args, run, arm, owner, common, model):
    ref = args.out / "ref"
    if (
        arm == "reference"
        or (
            args.mode == "helper"
            and (not args.helper_gib or getattr(args, "helper_record", False))
        )
        or (args.mode == "cache" and args.cache == "bf16")
    ):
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
        check_spans(logs[0].read_text(errors="replace"), model)


def check_answer(run, port):
    """Reject runaway decode before timing forced-length responses."""
    payload = {
        "model": "nemochonk",
        "messages": [
            {"role": "user", "content": "What is 2 plus 2? Answer with one digit."}
        ],
        "max_tokens": 128,
        "temperature": 0,
    }
    req = urllib.request.Request(
        endpoint(port) + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as res:
        result = json.load(res)
    choice = result["choices"][0]
    receipt = {
        "correct": (choice["message"]["content"] or "").strip() == "4",
        "finish_reason": choice["finish_reason"],
        "tokens": result["usage"]["completion_tokens"],
    }
    (run / "answer.json").write_text(json.dumps(receipt) + "\n")
    if not receipt["correct"] or receipt["finish_reason"] != "stop":
        raise RuntimeError(f"decode smoke failed before timing {receipt}")


def repeat(run, port=PORT):
    payload = {
        "model": "nemochonk",
        "messages": [{"role": "user", "content": "What is the capital of Norway?"}],
        "max_tokens": 1,
        "temperature": 0,
        "seed": 1,
        "logprobs": True,
        "top_logprobs": 1,
        "return_token_ids": True,
    }
    req = urllib.request.Request(
        endpoint(port) + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    first = set()
    with (run / "repeat.jsonl").open("w") as f:
        for _ in range(100):
            with urllib.request.urlopen(req, timeout=120) as res:
                choice = json.load(res)["choices"][0]
            token = choice["logprobs"]["content"][0]
            # The first reasoning token may have an empty display string.
            ids = choice.get("token_ids")
            if (
                not isinstance(ids, list)
                or len(ids) != 1
                or type(ids[0]) is not int
                or ids[0] < 0
            ):
                raise RuntimeError(f"expected one raw token ID, got {ids}")
            entry = (ids[0], token["logprob"])
            first.add(entry)
            print(json.dumps(entry, allow_nan=False), file=f, flush=True)
    (run / "distinct.txt").write_text(str(len(first)) + "\n")


def load(run, kind, port=PORT):
    if kind == "repeat":
        repeat(run, port)
        return
    if kind in ("wall", "stats"):
        with (run / "control.jsonl").open("w") as f:
            subprocess.run(
                [sys.executable, HERE / "nck02_control.py", str(port)],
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
        endpoint(port) + "/v1/completions",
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


def wait_for_port(port=PORT):
    # A previous owner's rank processes may still be shutting down.
    for attempt in range(61):
        try:
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
            return
        except OSError as err:
            if err.errno != errno.EADDRINUSE or attempt == 60:
                raise
            time.sleep(1)


def routes(data, phase):
    if (
        data["format"] != "radiance-expert-stats/1"
        or data["tp"] != 3
        or data["final"] is not True
    ):
        raise ValueError("need final TP3 expert statistics")
    for key in ("unmapped", "dropped", "unclassified"):
        if data["ranks"][key] != [0, 0, 0]:
            raise ValueError(f"incomplete rank coverage {key}")
    tokens = data["tokens"][phase]
    if type(tokens) is not int or tokens <= 0:
        raise ValueError(f"missing {phase} tokens")
    layers = {}
    for layer in range(data["n_trunk_layers"]):
        if data["layer_experts"][layer] == 0:
            continue
        counts = data["counts"][phase][layer]
        if (
            len(counts) != 512
            or data["layer_experts"][layer] != 512
            or data["top_k"][layer] != 10
            or any(type(v) is not int or not 0 <= v <= tokens for v in counts)
            or data["observed_tokens"][phase][layer] != tokens
            or sum(counts) != tokens * 10
            or data["selections"][phase][layer] != tokens * 10
        ):
            raise ValueError(f"incomplete {phase} routes on layer {layer}")
        layers[layer] = counts
    if len(layers) != 28:
        raise ValueError(f"expected 28 routed trunk layers, found {len(layers)}")
    return layers


def reserved_order(
    stats, reserve, split, *, cold=False, layered=False, layers=None, unrouted=False
):
    """Leave the measured engine prefix on XTX, then select global R9700 IDs."""
    if (
        stats["format"] != "radiance-expert-stats/1"
        or stats["final"] is not True
        or stats["tp"] != 3
        or stats["n_trunk_layers"] != 72
        or len(stats["layer_experts"]) < 72
    ):
        raise ValueError("expected final Nano TP3 layer map")
    active = [i for i, n in enumerate(stats["layer_experts"][:72]) if n]
    if len(active) != 28 or any(
        stats["layer_experts"][i] != 512 or stats["top_k"][i] != 10 for i in active
    ):
        raise ValueError("expected 28 top-10 routed layers")
    a, b, c = map(int, split.split(","))
    if (
        min(a, b, c) <= 0
        or a + b + c != 512
        or not 0 < reserve <= (a + b) * len(active)
    ):
        raise ValueError("reservation exceeds the two XTX spans")
    order = [(layer, e) for e in range(a + b) for layer in active]
    candidates = [(layer, e) for e in range(511, a + b - 1, -1) for layer in active]
    if (layered or layers is not None or unrouted) and not cold:
        raise ValueError("helper filters require measured heat")
    if layers is not None and (
        not layers or not set(layers) <= set(active) or len(set(layers)) != len(layers)
    ):
        raise ValueError("expected distinct routed trunk layers")
    if cold:
        if stats["arch"] != "mistrallarge5":
            raise ValueError("expected Nano heat")
        phases = [
            routes(stats, p)
            for p in ("decode", "prefill", "mixed")
            if stats["tokens"][p]
        ]
        if (
            not phases
            or not stats["tokens"]["decode"]
            or not stats["tokens"]["prefill"]
        ):
            raise ValueError("need both decode and prefill heat")
        # Give each populated phase equal weight despite the longer prefill prompts.
        totals = [sum(next(iter(phase.values()))) for phase in phases]

        heat = {
            cell: sum(
                phase[cell[0]][cell[1]] / n
                for phase, n in zip(phases, totals, strict=True)
            )
            for cell in candidates
        }
        # Use equal phase weights in both arms. Concentrating on the
        # least-used R9700 spans trades route count for fewer handoffs.
        candidates.sort(key=lambda cell: (heat[cell], cell))
        if layered:
            total = {l: sum(heat[l, e] for e in range(a + b, 512)) for l in active}
            candidates.sort(key=lambda cell: (total[cell[0]], cell[0]))
        candidates = [
            (layer, e)
            for layer, e in candidates
            if (layers is None or layer in layers)
            and (not unrouted or heat[layer, e] == 0)
        ]
        if not candidates:
            raise ValueError("no matching experts")
    # Never give the remainder of the XTX span a valid handoff key.
    # A larger actual handoff than the eligible set fails verify_cold_map.
    if unrouted and not layered:
        # Spread the idle-cost probe across every eligible layer before
        # taking a second expert from any one layer.
        from itertools import zip_longest

        groups = [[cell for cell in candidates if cell[0] == layer] for layer in active]
        candidates = [
            cell for row in zip_longest(*groups) for cell in row if cell is not None
        ]
    order[reserve:] = candidates
    keys = [[1 << 20] * 512 for _ in range(128)]
    for index, (layer, e) in enumerate(order):
        keys[layer][e] = index
    return keys


def helper_config(
    text,
    run,
    budget,
    *,
    reserve=None,
    stats=None,
    cold=False,
    layered=False,
    layers=None,
    unrouted=False,
):
    doc = yaml.safe_load(text)
    model = doc["models"]["nemochonk"]
    if (
        budget not in (2, 4, 6, 8)
        and not (unrouted and 0 < budget <= 8 and int(budget * 1024) == budget * 1024)
    ) or model["tp"] != 3:
        raise ValueError("expected TP3 and a 2/4/6/8 GiB helper")
    # The native heat ABI stores uint32 keys for kMaxLayers x experts.
    # Select high expert IDs across trunk layers before touching the draft.
    experts = sum(map(int, model["expert-split"].split(",")))
    seed = run / ("cold-tail.hot-first" if cold else "id-order.hot-first")
    if layered and not cold:
        raise ValueError("layered placement needs measured heat")
    if cold and stats is None:
        raise ValueError("cold placement requires measured expert statistics")
    row = struct.Struct(f"<{experts}I")
    if (stats is None) != (reserve is None):
        raise ValueError("need both the measured reservation and the layer map")
    if stats is not None:
        data = json.loads(stats.read_text())
        if cold and data["container"] != model["model"]:
            raise ValueError("heat was recorded on another model")
        keys = reserved_order(
            data,
            reserve,
            model["expert-split"],
            cold=cold,
            layered=layered,
            layers=layers,
            unrouted=unrouted,
        )
    else:
        keys = [
            [i + (experts if layer >= 72 else 0) for i in reversed(range(experts))]
            for layer in range(128)
        ]
    with seed.open("xb") as out:
        for values in keys:
            out.write(row.pack(*values))
    bc = doc["x-bigcherry"]
    bc["helpers"] = [
        {
            "arch": "gfx1030",
            "count": 1,
            "placement": "head",
            "budget-mib": int(budget * 1024),
        }
    ]
    bc["handoff"] = {
        "heat": str(seed.resolve()),
        "heat-form": "hot-first",
        "histogram-period-s": 1,
    }
    return yaml.safe_dump(doc, sort_keys=False)


def variant(args, arm, kind):
    name, text, model = config(arm, kind)
    doc = yaml.safe_load(text)
    model = doc["models"]["nemochonk"]
    model["max-num-batched-tokens"] = getattr(args, "chunk", 2048)
    # The KL reference stays BF16 and undrafted on the same head.
    if arm != "reference":
        count = getattr(args, "experts", 204)
        model["expert-split"] = f"{count},{count},{512 - 2 * count}"
        layout = dict(entry.split("=") for entry in model["tp-ownership"].split(";"))
        if getattr(args, "even", False):
            if arm != "three":
                raise ValueError("even endpoint is a separate three-rank trial")
            layout.update(
                lk="8,8,8", lv="8,8,8", ffn="4096,4096,4096", shx="1280,1280,1536"
            )
        if getattr(args, "gdp_pair", False):
            layout["lk"] = layout["lv"] = "12,12,0"
        if getattr(args, "shared_pair", False):
            layout["shx"] = "2048,2048,0"
        model["tp-ownership"] = ";".join(f"{k}={v}" for k, v in layout.items())
        if getattr(args, "interleave", None) is not None and kind == "load":
            model["prefill-interleave"] = args.interleave
        if getattr(args, "busy_chunk", None) is not None and kind == "load":
            model["busy-prefill-chunk"] = args.busy_chunk
        model["kv-cache-dtype"] = getattr(args, "cache", "bf16")
        if kind != "quality":
            model["num-speculative-tokens"] = getattr(args, "draft", 0)
        if kind in ("depth", "load"):
            sizes = args.sizes if kind == "load" else [args.depth]
            model["max-model-len"] = max(sizes)
            model["max-num-seqs"] = len(sizes)
            if max(sizes) == 1048576:
                # Reserve overflow room during the common TP split. Verify
                # actual local expert residency after the per-rank split.
                doc["x-bigcherry"]["memory"]["host-pool-mib"] = 16384
    return name, yaml.safe_dump(doc, sort_keys=False), model


def resident(log):
    # Wait for the owner to stop before using the mover shutdown summaries.
    rows = re.findall(
        r"I\[(\d+)\] mover: (\d+) dispatches, (\d+) promotions, (\d+) demotions, (\d+) staged",
        log,
    )
    return (
        sorted(r[0] for r in rows) == ["0", "1", "2"]
        and all(int(r[1]) > 0 and not any(map(int, r[2:])) for r in rows)
        and "note experts-from-host:" not in log
    )


def measured_reservation(run):
    """Prefer the sealed reservation, including carried and refined plans."""
    manifests = list(
        (run / "session").glob(
            "manifest-native-????????-????-????-????-????????????.json"
        )
    )
    if len(manifests) > 1:
        raise ValueError("ambiguous native manifest")
    if manifests:
        handoff = json.loads(manifests[0].read_text())["spec"].get("handoff")
        if handoff:
            value = handoff["placement"]["engine_resident_units"]
            if type(value) is not int or value <= 0:
                raise ValueError("invalid engine reservation")
            return value
    log = run / "quality.log"
    if not log.exists():
        log = run / "owner.log"
    matches = re.findall(
        r"engine-first derived engine_units=(\d+)", log.read_text(errors="replace")
    )
    if len(matches) != 1:
        raise ValueError("missing or ambiguous engine reservation")
    return int(matches[0])


def verify_cold_map(run, reserve):
    """Check the final native plan against the requested slice of the ranking."""
    (manifest,) = (run / "session").glob(
        "manifest-native-????????-????-????-????-????????????.json"
    )
    (helper,) = json.loads(manifest.read_text())["spec"]["plan"]["owner_map"]["helpers"]
    keys = struct.unpack("<65536I", (run / "cold-tail.hot-first").read_bytes())
    derived = measured_reservation(run)
    count = helper["count"]
    expected = {
        divmod(i, 512) for i, key in enumerate(keys) if reserve <= key < reserve + count
    }
    if (
        derived != reserve
        or count <= 0
        or len(expected) != count
        or len(helper["experts"]) != count
        or {tuple(x) for x in helper["experts"]} != expected
    ):
        raise ValueError(
            f"cold helper ownership mismatch in {run}, measured reservation {derived}"
        )


def trial(args, run, arm, kind):
    run.mkdir()
    name, text, model = variant(args, arm, kind)
    port = free_port() if getattr(args, "auto_port", False) else PORT
    if port != PORT or kind == "stats":
        doc = yaml.safe_load(text)
        doc["server"]["port"] = port
        if kind == "stats":
            doc["models"]["nemochonk"]["expert-stats"] = str(run / "experts.json")
        text = yaml.safe_dump(doc, sort_keys=False)
    budget = getattr(args, "helper_gib", 0)
    if budget and arm != "reference":
        text = helper_config(
            text,
            run,
            budget,
            reserve=getattr(args, "helper_reserve", None),
            stats=getattr(args, "helper_layout", None),
            cold=getattr(args, "helper_cold", False),
            layered=getattr(args, "helper_layered", False),
            layers=getattr(args, "helper_layers", None),
            unrouted=getattr(args, "helper_unrouted", False),
        )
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
    for key in (
        "kv-cache-dtype",
        "max-model-len",
        "max-num-seqs",
        "num-speculative-tokens",
        "max-num-batched-tokens",
    ):
        if values["engine"][key.replace("-", "_")] != model[key]:
            raise ValueError(f"{name} lost {key}")
    tuning = values.get("tuning", {})
    for key in () if arm == "reference" else ("expert-split", "tp-ownership"):
        if tuning[key.replace("-", "_")] != model[key]:
            raise ValueError(f"{name} lost {key}")
    for key in ("prefill-interleave", "busy-prefill-chunk"):
        if key in model and str(tuning.get(key.replace("-", "_"))) != model[key]:
            raise ValueError(f"{name} lost {key}")
    if args.explain_only:
        return
    session = run / "session"
    snapshot(run / "before.log")
    wait_for_port(port)
    if kind == "quality":
        quality(args, run, arm, owner, common, model)
        if budget and arm != "reference" and getattr(args, "helper_cold", False):
            verify_cold_map(run, args.helper_reserve)
        return
    with (run / "owner.log").open("w") as f:
        proc = subprocess.Popen(
            [owner, "serve", *common, "--run-dir", session],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        try:
            (run / "owner.pid").write_text(f"{proc.pid}\n")
            log = ready(proc, session, model, port)
            snapshot(run / "loaded.log")
            if kind == "wall":
                check_answer(run, port)
            for phase in ("before", "after"):
                with urllib.request.urlopen(
                    endpoint(port) + "/metrics", timeout=10
                ) as response:
                    (run / (phase + ".metrics")).write_bytes(response.read())
                if phase == "before":
                    if kind == "load":
                        subprocess.run(
                            [
                                sys.executable,
                                HERE / "nck11_load.py",
                                *(["--reuse"] if args.reuse else []),
                                "--port",
                                str(port),
                                "--sizes",
                                *map(str, args.sizes),
                                "--output",
                                str(args.output),
                                "--seed",
                                str(args.seed % 29984),
                                "--out",
                                run / "load.jsonl",
                            ],
                            check=True,
                            timeout=7800,
                        )
                    elif kind == "depth":
                        subprocess.run(
                            [
                                sys.executable,
                                HERE / "nck04_depth.py",
                                "--port",
                                str(port),
                                "--size",
                                str(args.depth),
                                "--seed",
                                str(args.seed),
                                "--out",
                                run / "retrieval.json",
                            ],
                            check=True,
                            timeout=7800,
                        )
                    else:
                        load(run, kind, port)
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
    if budget and arm != "reference" and getattr(args, "helper_cold", False):
        verify_cold_map(run, args.helper_reserve)
    if kind == "stats" and not json.loads((run / "experts.json").read_text()).get(
        "final"
    ):
        raise RuntimeError(f"missing final expert counts in {run}")
    if kind in ("load", "depth", "stats"):
        if not resident(log.read_text(errors="replace")):
            raise RuntimeError(f"expert residency unconfirmed in {log}")
        for metric in (
            "vllm:num_preemptions_total",
            "radiance:preempt_forced_total",
            "radiance:kv_stream_misses_total",
            "radiance:kv_stream_bytes_total",
        ):

            def value(phase, key=metric):
                rows = [
                    float(line.split()[-1])
                    for line in (run / (phase + ".metrics")).read_text().splitlines()
                    if line.startswith(key + "{")
                ]
                if len(rows) != 1:
                    raise RuntimeError(f"expected one {key} in {run}")
                return rows[0]

            if value("before") != value("after"):
                raise RuntimeError(f"{metric} changed in {run}")
    if kind in ("prefill", "decode"):
        summary = subprocess.check_output(
            [sys.executable, HERE / "tp-profile-split.py", log, "--top", "12"],
            text=True,
        )
        (run / "profile.txt").write_text(summary)
        if set(re.findall(r"^  rank (\d+):", summary, re.MULTILINE)) != {"0", "1", "2"}:
            raise RuntimeError(f"incomplete profile in {log}")


def abba_summary(root):
    """Use three paired blocks, not twelve correlated observations."""
    runs = []
    for i, (arm, kind) in enumerate(schedule("abba") * 3, start=1):
        run = root / f"{i}-{arm}-{kind}"
        rows = [
            json.loads(line)
            for line in (run / "control.jsonl").read_text().splitlines()
        ]
        if [r.get("clients", r.get("target")) for r in rows] != [1, 4, 8192, 32768]:
            raise ValueError(f"unexpected control order in {run}")
        if not resident(
            next((run / "session").glob("engine-*.log")).read_text(errors="replace")
        ):
            raise ValueError(f"unconfirmed resident experts in {run}")
        metrics = {
            "single_tps": rows[0]["wall_tps"],
            "four_tps": rows[1]["wall_tps"],
            "single_ms_step": rows[0]["decode_ms_step"],
            "four_ms_step": rows[1]["decode_ms_step"],
            "first_8k_s": rows[2]["first_s"],
            "first_32k_s": rows[3]["first_s"],
        }
        if not all(v and math.isfinite(v) and v > 0 for v in metrics.values()):
            raise ValueError(f"invalid timing in {run}")
        runs.append(metrics)

    def stats(values):
        mean = statistics.mean(values)
        # Student t, two-sided 95%, df=2. A small sample gives a wide interval.
        half = 4.30265273 * statistics.stdev(values) / math.sqrt(3)
        return {"blocks": values, "mean": mean, "ci95": [mean - half, mean + half]}

    report = {}
    for key in runs[0]:
        blocks = [runs[i : i + 4] for i in range(0, 12, 4)]
        a = [(u[key] + z[key]) / 2 for u, _, _, z in blocks]
        b = [(v[key] + w[key]) / 2 for _, v, w, _ in blocks]
        report[key] = {
            "A": stats(a),
            "B": stats(b),
            "B_minus_A": stats([y - x for x, y in zip(a, b, strict=True)]),
        }
    return report


def helper_receipt(control, run, reserve=None):
    """Check actual worker service and identify whose slots were released."""

    def slots(directory):
        (engine,) = (directory / "session").glob("engine-*.log")
        matches = re.findall(
            r"I\[(\d+)\] mover: (\d+) slab slots", engine.read_text(errors="replace")
        )
        if sorted(i for i, _ in matches) != ["0", "1", "2"]:
            raise ValueError(f"missing or ambiguous movers in {directory}")
        return [int(n) for _, n in sorted(matches)]

    receipt = worker_service(run)
    owned = receipt["owned"]
    released = [a - b for a, b in zip(slots(control), slots(run), strict=True)]
    if min(released) < 0 or sum(released) != owned:
        raise ValueError(f"unconfirmed helper residency in {run}")
    if reserve is not None:
        reservations = measured_reservation(run)
        if reservations != reserve or released != [0, 0, int(owned)]:
            raise ValueError(
                f"R9700 helper placement mismatch in {run}: {reservations} {released}"
            )
    return {"slabs_released": released, **receipt}


def worker_service(run):
    (worker,) = (run / "session").glob("helper0-[0-9]*.log")
    text = worker.read_text(errors="replace")
    (owned,) = re.findall(r"runtime map owns (\d+) experts", text)
    (service,) = re.findall(r"served (\d+) requests, (\d+) rows, (\d+) routes", text)
    requests, rows, routes = map(int, service)
    if min(int(owned), requests, rows, routes) <= 0:
        raise ValueError(f"no confirmed helper service in {run}")
    return {"owned": int(owned), "requests": requests, "rows": rows, "routes": routes}


def incremental_kl(args):
    """Measure one change against the identical TP3 geometry."""
    option, values = (
        ("helper_gib", (0, 2, 4, 6, 8))
        if args.mode == "helper"
        else ("cache", ("bf16", "bf16_i8"))
    )
    compare = getattr(args, "helper_compare", False)
    if compare:
        values = (0, "cold", "layered")
    for value in values:
        params = {**vars(args), option: value}
        if compare:
            params.update(
                helper_gib=2 if value else 0, helper_layered=value == "layered"
            )
        entry = argparse.Namespace(**params)
        run = args.out / f"{value}-{args.arm}-{args.mode}"
        print(run, flush=True)
        trial(entry, run, args.arm, "quality")
    if args.explain_only:
        return
    outcomes = {}
    for path in sorted(args.out.glob(f"*-{args.mode}/kld.json")):
        if args.mode == "helper":
            receipt = helper_receipt(
                args.out / f"0-{args.arm}-helper",
                path.parent,
                getattr(args, "helper_reserve", None),
            )
            (path.parent / "helper-receipt.json").write_text(json.dumps(receipt) + "\n")
        result = json.loads(path.read_text())
        outcomes[path.parent.name] = check_quality(
            result, args.mode == "cache" or args.cache == "bf16_i8"
        )
    (args.out / "incremental-gates.json").write_text(json.dumps(outcomes) + "\n")
    if len(outcomes) != len(values) - 1 or not all(outcomes.values()):
        raise SystemExit(f"{args.mode} incremental quality failed {outcomes}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("build", "model-root", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=[
            "ab",
            "abba",
            "profile",
            "quality",
            "repeat",
            "stats",
            "depth",
            "load",
            "helper",
            "cache",
        ],
        default="ab",
    )
    p.add_argument(
        "--experts",
        type=int,
        choices=(150, 154, 164, 184, 194, 204, 214),
        default=204,
        help="experts per XTX",
    )
    p.add_argument(
        "--blocks",
        type=int,
        choices=(1, 3),
        default=1,
        help="three ABBA blocks also report paired 95%% intervals",
    )
    p.add_argument("--chunk", type=int, choices=(2048, 4096), default=2048)
    p.add_argument(
        "--even",
        action="store_true",
        help="run the near-even endpoint on the three arm",
    )
    p.add_argument("--gdp-pair", action="store_true", help="12/12/0 GDP heads")
    p.add_argument("--shared-pair", action="store_true", help="2048/2048/0 shared FFN")
    p.add_argument("--cache", choices=("bf16", "bf16_i8"), default="bf16")
    p.add_argument("--draft", type=int, choices=(0, 3), default=0)
    p.add_argument("--depth", type=int, choices=(32768, 262144, 1048576), default=32768)
    p.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        choices=(32768, 131072, 262144, 1048576),
        help="one token budget per concurrent request in load mode",
    )
    p.add_argument(
        "--output", type=int, default=512, help="generated tokens per load client"
    )
    p.add_argument(
        "--interleave",
        choices=("0", "1", "2", "auto:0.25", "auto:1"),
        help="decode-only steps after each prefill chunk in load mode",
    )
    p.add_argument(
        "--busy-chunk",
        choices=("256", "512", "1024"),
        help="bound mixed prefill chunks while clients decode",
    )
    p.add_argument(
        "--reuse",
        action="store_true",
        help="test cancellation, resume and shared prefix in load mode",
    )
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument(
        "--arm", choices=DENSE, help="limit depth or load testing to a validated arm"
    )
    p.add_argument(
        "--helper-reserve",
        type=int,
        help="observed engine-first unit count before R9700 handoff",
    )
    p.add_argument(
        "--helper-layout",
        type=Path,
        help="matching final TP3 expert-stats file for the layer map",
    )
    p.add_argument(
        "--helper-cold",
        action="store_true",
        help="select cold R9700 experts from measured phase counts",
    )
    placement = p.add_mutually_exclusive_group()
    placement.add_argument(
        "--helper-layered",
        action="store_true",
        help="concentrate cold R9700 assignments by layer",
    )
    placement.add_argument(
        "--helper-compare",
        action="store_true",
        help="helper mode: off, 2 GiB globally cold, 2 GiB concentrated by layer",
    )
    size = p.add_mutually_exclusive_group()
    size.add_argument(
        "--helper-mib",
        type=int,
        help="fine-grained idle probe budget, requires --helper-unrouted",
    )
    size.add_argument("--helper-gib", type=int, choices=(0, 2, 4, 6, 8), default=0)
    p.add_argument(
        "--auto-port",
        action="store_true",
        help="pick a free loopback port for each sequential trial",
    )
    p.add_argument("--explain-only", action="store_true")
    p.add_argument("--corpus", type=Path, help="KLD corpus, required for quality mode")
    p.add_argument(
        "--helper-layers",
        nargs="+",
        type=int,
        help="restrict helper ownership to listed trunk layer IDs",
    )
    p.add_argument(
        "--helper-unrouted",
        action="store_true",
        help="require zero observed prefill, mixed and decode routes",
    )
    p.add_argument(
        "--helper-record",
        action="store_true",
        help="record one helper arm for paired BF16 scoring in nck13_paired.py",
    )
    args = p.parse_args()
    if args.helper_mib is not None:
        if not args.helper_unrouted or not 0 < args.helper_mib <= 8192:
            p.error("--helper-mib requires --helper-unrouted and 1 to 8192 MiB")
        args.helper_gib = args.helper_mib / 1024
    if args.helper_record and (
        args.mode != "helper"
        or not args.arm
        or not args.helper_gib
        or args.helper_compare
    ):
        p.error("--helper-record needs helper mode, --arm and a fixed --helper-gib")
    if args.helper_unrouted or args.helper_layers or args.helper_record:
        args.helper_cold = True
    if args.helper_compare and args.mode != "helper":
        p.error("--helper-compare requires helper mode")
    if args.helper_compare or args.helper_layered:
        args.helper_cold = True
    if (
        args.mode in ("quality", "helper", "cache")
        and not args.explain_only
        and (not args.corpus or not args.corpus.is_file())
    ):
        p.error("quality needs an existing --corpus")
    for attr in ("build", "model_root", "out"):
        setattr(args, attr, getattr(args, attr).resolve())
    if args.even and (
        args.gdp_pair or args.shared_pair or args.arm == "pair" or args.mode == "abba"
    ):
        p.error("--even is a separate three-way experiment")
    if (
        args.helper_cold
        or args.helper_reserve is not None
        or args.helper_layout is not None
    ) and not (
        args.helper_reserve
        and args.helper_reserve > 0
        and args.helper_layout
        and args.helper_layout.is_file()
        and (args.mode == "helper" or args.helper_gib)
    ):
        p.error(
            "targeted handoff needs a helper, positive --helper-reserve and existing --helper-layout"
        )
    if (
        args.mode == "helper"
        and not args.helper_record
        and (not args.arm or args.helper_gib or args.experts > 204)
    ):
        p.error(
            "helper mode needs an --arm, at most 204 experts per XTX and no fixed budget"
        )
    if args.mode == "cache" and (
        not args.arm or args.helper_gib or args.cache != "bf16"
    ):
        p.error("cache mode needs --arm and sets both cache types with helpers off")
    if args.arm and args.mode not in (
        "ab",
        "depth",
        "load",
        "helper",
        "cache",
        "stats",
    ):
        p.error("--arm requires ab, depth, load, stats, cache or helper mode")
    if (args.interleave or args.busy_chunk) and args.mode != "load":
        p.error("scheduler options require load mode")
    if (args.mode == "load") != bool(args.sizes):
        p.error("--sizes is required only in load mode")
    if args.sizes and (len(args.sizes) > 16 or not 2 <= args.output < min(args.sizes)):
        p.error(
            "use at most 16 clients and reserve at least 2 output tokens inside each window"
        )
    if args.reuse and (
        not args.sizes or args.output < 512 or min(args.sizes) - args.output < 3072
    ):
        p.error(
            "--reuse requires load mode with at least 3072 prompt and 512 generated tokens"
        )
    if args.draft and args.mode in ("quality", "helper", "cache"):
        p.error("quality mode always disables MTP")
    if args.blocks != 1 and args.mode != "abba":
        p.error("--blocks 3 requires --mode abba")
    args.out.mkdir(parents=True)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < 65536 and hard >= 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))
    if args.helper_record:
        run = args.out / "helper"
        trial(args, run, args.arm, "quality")
        if not args.explain_only:
            (run / "helper-receipt.json").write_text(
                json.dumps(worker_service(run)) + "\n"
            )
        return
    if args.mode in ("helper", "cache"):
        return incremental_kl(args)
    for i, (arm, kind) in enumerate(schedule(args.mode) * args.blocks):
        if args.even and arm == "pair":
            continue
        if args.arm and arm != args.arm:
            continue
        run = args.out / f"{i + 1}-{arm}-{kind}"
        print(run, flush=True)
        trial(args, run, arm, kind)
    if args.blocks == 3 and not args.explain_only:
        (args.out / "abba.json").write_text(
            json.dumps(abba_summary(args.out), indent=2) + "\n"
        )
    if args.mode == "quality" and not args.explain_only:
        outcomes = {
            path.parent.name: check_quality(
                json.loads(path.read_text()), args.cache == "bf16_i8"
            )
            for path in args.out.glob("*-quality/kld.json")
        }
        (args.out / "gates.json").write_text(json.dumps(outcomes) + "\n")
        if len(outcomes) != (1 if args.even else 2) or not all(outcomes.values()):
            raise SystemExit(f"quality failed {outcomes}")


if __name__ == "__main__":
    main()
