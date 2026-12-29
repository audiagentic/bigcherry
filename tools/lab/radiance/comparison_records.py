"""Comparison series and the advisory Gate E speed flag."""
import datetime
import hashlib
import json
import os
import re
import statistics
import sys
import tomllib
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from bigcherry.core.results import _worse

SETTINGS = tomllib.loads((HERE / "comparison_gate.toml").read_text())
STORE = HERE / "comparison_gate.jsonl"
LOAD = HERE / "gate_e_load.py"


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()).hexdigest()


def layout_key(raw, heat):
    doc = yaml.safe_load(raw)
    doc["server"].pop("port", None)
    model, = doc["models"].values()
    doc["models"] = model
    x = doc["x-bigcherry"]
    for name in ("description", "variant-of", "differs", "recommended", "min-release"):
        x.pop(name, None)
    x.setdefault("power", {})["profile"] = "stock"
    handoff = x.get("handoff", {})
    if "heat" in handoff:
        handoff["heat"] = digest(heat(handoff["heat"]))
    key = digest(doc)
    for pair in SETTINGS.get("equivalent", []):
        if key == pair["old"] and pair["reason"] and pair["pr"]:
            key = pair["new"]
    return key


def load_version(raw):
    return SETTINGS["load"][digest(raw)]


def loads(line):
    for part in line.split("; "):
        match = re.match(r"(?:load (\S+)|([\w-]+) [\d-]+ s, .*?load): (.*easy1_tps=.*)", part)
        if match:
            yield match[1] or match[2], {k: float(x) for k, x in re.findall(
                r"(\w+_(?:ms_step|tok_step|tps)|mixed_first_s)=([0-9.]+)", match[3])}


def groups(check, drafting=False):
    if check == "speed":
        for sample in ("easy1", "easy8", "real1", "real8"):
            yield (sample + "_ms_step",)
            if drafting:
                yield (sample + "_tps", sample + "_tok_step")
        yield ("mixed_first_s",)
    else:
        for name in SETTINGS["metrics"][check]:
            yield (name,)


def lower(name):
    return not name.endswith(("_tps", "_tok_step", "top1"))


def needs_old(history, old):
    """Whether the old build has to be measured: neither it (under any of its names) nor three others have a record."""
    return len(history) < 3 and not any(row["build"] in old for row in history)


def outside(now, history, checks, tolerance=0):
    def worse(key):
        worst = (max if lower(key) else min)(x[key] for x in history[-5:])
        return _worse(now[key], worst, "lower" if lower(key) else "higher", tolerance)
    return {"+".join(group) for group in checks if all(map(worse, group))}


def drift(history, checks):
    def shifted(key):
        a, b = ([x[key] for x in block] for block in (history[:3], history[-3:]))
        delta = statistics.median(b) - statistics.median(a)
        return (delta if lower(key) else -delta) > max(max(a) - min(a), max(b) - min(b))
    return {"+".join(group) for group in checks if all(map(shifted, group))} if len(history) >= 6 else set()


def records(path=STORE):
    return [json.loads(line) for line in path.read_text().splitlines()]


def flags(line, root, rows):
    for name, now in loads(line):
        path = root / "production" / (name + ".yaml")
        if not path.exists():
            continue
        layout = layout_key(path.read_bytes(), lambda ref: (root / "heat" / Path(ref).name).read_bytes())
        for row in reversed(rows):
            if (row["passed"] and row["layout"] == name and row["check"] == "speed"
                    and row["build"] != line.split(" | ")[0] and row["settings"] == layout
                    and row.get("source") == "Gate E" and row["load"] == load_version(LOAD.read_bytes())):
                for key in ("easy1_ms_step", "real1_ms_step", "easy8_tps", "real8_tps"):
                    old = row["values"][key]
                    if _worse(now[key], old, "lower" if lower(key) else "higher", .10):
                        yield f"CHECK SPEED: {name} {key} {old} -> {now[key]}"
                break


def platform():
    def read(name):
        return Path(name).read_text().strip()
    return {"cards": digest([read(p) for p in sorted(Path("/sys/class/drm").glob("card*/device/unique_id"))]),
                "driver": read("/sys/module/amdgpu/srcversion"), "rocm": read(SETTINGS["sdk"] + "/.info/version")}


def identity(layout, model, env, check, **extra):
    load = load_version(LOAD.read_bytes())
    return {"settings": layout, "load": load, "key": digest(dict(layout=layout, model=model, environment=env,
                power="default" if check == "soak" else "stock", cache=SETTINGS["cache_format"], load=load, check=check, **extra))}


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))
    tmp.replace(path)

def model_stamp(path):
    stat = path.stat()
    return digest([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])


def combined(rows, staged):
    """A retry supersedes an earlier failure. Never erase a passing observation with a failure."""
    index = {}
    for row in rows + staged:
        key = row["key"], row["build"]
        if key not in index or not index[key]["passed"]:
            index[key] = row
    return list(index.values())


def stage(line, root, models, env):
    """Leave Gate E rows outside the checkout until a comparison can attest the weights."""
    version = line.split(" | ")[0]
    for name, values in loads(line):
        if name not in SETTINGS["layout"]:
            continue
        required = {f"{sample}_{metric}" for sample in ("easy1", "easy8", "real1", "real8")
                    for metric in ("ms_step", "tok_step", "tps")}
        if not required.union({"mixed_first_s"}) <= values.keys():
            continue
        raw = (root / "production" / (name + ".yaml")).read_bytes()
        layout = layout_key(raw, lambda ref: (root / "heat" / Path(ref).name).read_bytes())
        model, = yaml.safe_load(raw)["models"].values()
        stamp = model_stamp(models / model["model"])
        yield dict(build=version, date=datetime.date.today().isoformat(), layout=name, source="Gate E",
                   check="speed", passed=" | PASS " in line, values=values, stamp=stamp, env=env,
                   **identity(layout, stamp, env, "speed"))


def pending(folder):
    return sorted((row for path in folder.glob("comparison-*.jsonl") for row in records(path)),
                  key=lambda row: (row["date"], tuple(map(int, row["build"].split(".")))))


def import_rows(staged, models):
    for item in staged:
        row = item.copy()
        stamp = row.pop("stamp")
        env = row.pop("env")
        if stamp in models and row["key"] == identity(row["settings"], stamp, env, "speed")["key"]:
            row.update(identity(row["settings"], models[stamp], env, "speed"))
            yield row


if __name__ == "__main__":
    line, root, folder = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    print("; ".join(flags(line, root, combined(records(), pending(folder)))), flush=True)
    batch = list(stage(line, root, Path(os.environ["BC_MODEL_ROOT"]), platform()))
    if batch:
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / f"comparison-{digest(line)}.jsonl", batch)
