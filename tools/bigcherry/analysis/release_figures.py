"""The front-page figures of the newest release test (RUM88).

`feature-report --release-figures --from RESULT` takes the Gate E result line, records it in the Gate E record, keeps
it with each layout's settings digest, and writes the tables of the repository README and the fork's front page. Every
figure in those tables comes from that one line.
"""
import datetime
import json
import re
import subprocess
import tomllib
from pathlib import Path

import yaml

from . import model_diagrams, public_pages

DATA = Path("tools/bigcherry/analysis/release_figures.json")
RECORD = Path("docs/evidence/2026-11-24-gate-e-runs/README.md")
README = Path("README.md")
KV_TYPES = {"bf16_i8": "bf16 keys, int8 values", "i8": "int8", "bf16": "bf16"}
# load figure -> (clients, what was asked)
DECODE = {"easy1_tps": (1, "repetitive text"), "easy8_tps": (8, "repetitive text"),
          "real1_tps": (1, "everyday prompts"), "real8_tps": (8, "everyday prompts"),
          "quick_decode": (1, "one short prompt")}
BLOCK = re.compile(r"(<!-- generated:peaks -->\n)(.*?)(<!-- /generated -->)", re.S)
NUMBER = r"([0-9.]+)"
ROW = re.compile(r"\s*(\|\s*)?\d+\.\d+\.\d+ \|")


def result(root: Path, line: str) -> tuple[str, dict[str, dict]]:
    """Everything a result line holds: the release and each layout's figures."""
    records = public_pages._records_module(root)
    found = {name: dict(values) for name, values in records.loads(line)}
    joint = re.search(r"decode tok/s: ([^;]+); prefill tok/s at about 1k tokens: ([^;]+);", line)
    if joint:
        for decode, prefill in zip(joint[1].split(", "), joint[2].split(", ")):
            name, value = decode.rsplit(" ", 1)
            for key, text in (("quick_decode", value), ("quick_prefill", prefill)):
                if text != "-":
                    found.setdefault(name, {})[key] = float(text)
    for name, decode, prefill in re.findall(rf"; ([\w.-]+) [\d-]+ s, decode {NUMBER}, prefill {NUMBER},", line):
        found.setdefault(name, {}).update(quick_decode=float(decode), quick_prefill=float(prefill))
    for name, prefill, prompt, kv in re.findall(r"; long ([\w.-]+): prefill=(\d+) prompt=(\d+) kv=(\d+)", line):
        found.setdefault(name, {}).update(long_prefill=float(prefill), long_prompt=int(prompt), kv_tokens=int(kv))
    return line.split(" | ")[0].strip("| "), found


def settings_key(root: Path, layout: str) -> str:
    records = public_pages._records_module(root)
    return records.layout_key(public_pages.layout_path(root, layout).read_bytes(),
                              lambda ref: (root / public_pages.LAYOUTS / "heat" / Path(ref).name).read_bytes())


def tested_settings(root: Path, line: str) -> dict[str, str]:
    """Each layout's settings digest as the release test ran it: from the commit its result line names."""
    named = re.search(r"\blayouts ([0-9a-f]{7,40})(\+local)?", line)
    if not named or named[2]:
        raise ValueError("the result does not name a committed layouts revision")

    def at(path: Path) -> bytes:
        shown = subprocess.run(["git", "-C", str(root), "show", f"{named[1]}:{path.as_posix()}"], capture_output=True)
        if shown.returncode:
            raise ValueError(f"{path} is not in layouts revision {named[1]}")
        return shown.stdout

    records = public_pages._records_module(root)
    return {model["layout"]: records.layout_key(
        at(public_pages.LAYOUTS / "production" / f"{model['layout']}.yaml"),
        lambda ref: at(public_pages.LAYOUTS / "heat" / Path(ref).name)) for model in public_pages.models(root)}


def missing(root: Path, line: str) -> list[str]:
    """What the tables need and the line does not have."""
    _, found = result(root, line)
    need = [*DECODE, "quick_prefill", "long_prefill", "long_prompt", "kv_tokens", "real1_ms_step", "real8_ms_step",
            "mixed_first_s"]
    return [f"{model['layout']}: {key}" for model in public_pages.models(root)
            for key in need if key not in found.get(model["layout"], {})]


def passed_rows(root: Path) -> list[str]:
    """The result lines of the Gate E record that passed, oldest first, without the table's outer bars. Markdown allows a
    row without them, so a row is known by its release number."""
    text = (root / RECORD).read_text(encoding="utf-8")
    return [row.strip().strip("|").strip() for row in text.splitlines() if ROW.match(row) and "| PASS " in row]


def data(root: Path) -> dict | None:
    path = root / DATA
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def cells(root: Path, model: dict, kept: dict) -> dict[str, str]:
    """One model's row. A figure taken with other settings than the layout has today is not shown."""
    raw = public_pages.layout_path(root, model["layout"]).read_text(encoding="utf-8")
    kv = re.search(r"^\s+kv-cache-dtype: (\S+)", raw, re.M)[1]
    row = {"weights": model["weights"], "kv_type": KV_TYPES[kv], "cards": model["cards"]}
    if kept["settings"].get(model["layout"]) != settings_key(root, model["layout"]):
        return row | {"decode": "not measured yet with today's settings", "prefill": "-", "kv_tokens": "-"}
    figures = result(root, kept["line"])[1][model["layout"]]
    best = max(DECODE, key=lambda key: figures[key])
    clients, asked = DECODE[best]
    prompt, prefill = max((("1K", figures["quick_prefill"]), (f"{figures['long_prompt'] / 1000:.0f}K",
                          figures["long_prefill"])), key=lambda pair: pair[1])
    decode = f"{figures[best]:,.0f} ({clients} client{'s' if clients > 1 else ''}, {asked})"
    if asked != "everyday prompts":
        # the peak first, then what ordinary requests got
        real = max(("real1_tps", "real8_tps"), key=lambda key: figures[key])
        same = DECODE[real][0] == clients
        decode += f"; everyday prompts {figures[real]:,.0f}" + ("" if same else f" ({DECODE[real][0]} clients)")
    return row | {"decode": decode,
                  "prefill": f"{prefill:,.0f} (1 client, {prompt}-token prompt)",
                  "kv_tokens": f"{figures['kv_tokens']:,}"}


def longest(root: Path, model: dict, kv: int) -> int:
    """The longest session the production layout allows: the model's window (YaRN and a stated length included), or
    what the whole cache holds."""
    doc = yaml.safe_load(public_pages.layout_path(root, model["layout"]).read_text(encoding="utf-8"))
    labels = tomllib.loads((model_diagrams.DATA / f"{model['slug']}.toml").read_text(encoding="utf-8"))
    return min(int(model_diagrams.facts(doc, labels)["window"].replace(",", "")), kv)


def reference_block(root: Path, model: dict, kept: dict) -> str:
    """The release test of one model, on its page in the repository's own documents."""
    if kept["settings"].get(model["layout"]) != settings_key(root, model["layout"]):
        return public_pages.NOT_MEASURED
    release, found = result(root, kept["line"])
    v = found[model["layout"]]
    day = datetime.date.fromisoformat(kept["date"])
    kv = v["kv_tokens"]
    return (
        f"[Release test](../../../../evidence/2026-11-24-gate-e-runs/README.md) of BC Radiance "
        f"[{release}]({public_pages.feature_page.TAGS}bc-radiance-{release}), {day.day} {day:%B %Y}, stock power, "
        f"production layout.\n\n"
        f"Shared KV cache: {kv:,} tokens. Longest session: {longest(root, model, kv):,} tokens.\n\n"
        "| Quick decode (t/s) | Quick prefill, 1K prompt (t/s) | Long prefill (t/s) | Long prompt (tokens) |\n"
        "| ---: | ---: | ---: | ---: |\n"
        f"| {v['quick_decode']:.1f} | {v['quick_prefill']:.0f} | {v['long_prefill']:.0f} | {v['long_prompt']:,} |\n\n"
        "| Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | "
        "Mixed first token (s) |\n| ---: | ---: | ---: | ---: | ---: |\n"
        f"| {v['real1_tps']:.1f} | {v['real8_tps']:.1f} | {v['easy1_tps']:.1f} | {v['easy8_tps']:.1f} | "
        f"{v['mixed_first_s']:.2f} |\n\n"
        "Quick decode is a 128-token completion timed at the client. Eight-request throughput is aggregate client "
        "output. The test does not check output quality or how many full-length sessions run at once.\n"
    )


def sizes_block(root: Path, kept: dict) -> str:
    """Cache and longest session of every production layout, for the models index."""
    found = result(root, kept["line"])[1]
    release = result(root, kept["line"])[0]
    rows = []
    for model in public_pages.models(root):
        current = kept["settings"].get(model["layout"]) == settings_key(root, model["layout"])
        kv = found[model["layout"]]["kv_tokens"] if current else 0
        rows.append(f"| [{model['title']}]({model['slug']}.md) | {kv:,} | {longest(root, model, kv):,} |"
                    if current else f"| [{model['title']}]({model['slug']}.md) | not measured | not measured |")
    return (f"Production layouts in the release test of {release}. Eight sessions share the cache.\n\n"
            "| Model | Shared KV cache (tokens) | Longest session (tokens) |\n| --- | ---: | ---: |\n"
            + "\n".join(rows) + "\n")


def reference_pages(root: Path) -> dict[Path, str]:
    """The repository's model pages with their release blocks written. A tree without them has none."""
    kept = data(root)
    folder = root / public_pages.REFERENCE
    if kept is None or not folder.is_dir():
        return {}
    out = {}
    blocks = {f"{m['slug']}.md": ("release", lambda m=m: reference_block(root, m, kept))
              for m in public_pages.models(root)}
    blocks["README.md"] = ("sizes", lambda: sizes_block(root, kept))
    for name, (block, body) in blocks.items():
        path = folder / name
        if path.exists():
            pattern = re.compile(rf"(<!-- generated:{block} -->\n)(.*?)(<!-- /generated -->)", re.S)
            text = path.read_text(encoding="utf-8")
            out[public_pages.REFERENCE / name] = pattern.sub(lambda m: m[1] + body() + m[3], text)
    return out


def stale_reference_pages(root: Path) -> dict[Path, str]:
    return {path: text for path, text in reference_pages(root).items()
            if (root / path).read_text(encoding="utf-8") != text}


def model_figures(root: Path, model: dict, kept: dict) -> str:
    """The figures table of one model's public page."""
    if kept["settings"].get(model["layout"]) != settings_key(root, model["layout"]):
        return public_pages.NOT_MEASURED
    release, found = result(root, kept["line"])
    v = found[model["layout"]]
    day = datetime.date.fromisoformat(kept["date"])
    return (
        "| Measured | One client | Eight clients together |\n| --- | ---: | ---: |\n"
        f"| Everyday prompts, tokens a second | {v['real1_tps']:.0f} | {v['real8_tps']:.0f} |\n"
        f"| Repetitive text, tokens a second | {v['easy1_tps']:.0f} | {v['easy8_tps']:.0f} |\n"
        f"| Time for one decode step, everyday prompts | {v['real1_ms_step']:.1f} ms | {v['real8_ms_step']:.1f} ms |\n\n"
        f"A prompt of {v['long_prompt'] / 1000:.0f}K tokens is read at {v['long_prefill']:,.0f} tokens a second. A new "
        f"long prompt that joins four running replies gets its first token after {v['mixed_first_s']:.1f} s.\n\n"
        f"Release test of BC Radiance {release}, {day.day} {day:%B %Y}, stock power. One run. Tokens a second include "
        "drafting and depend on the text.\n\n"
        f"Shared KV cache: {v['kv_tokens']:,} tokens. One session can use up to "
        f"{longest(root, model, v['kv_tokens']):,} tokens.\n"
    )


def caption(root: Path, kept: dict) -> str:
    day = datetime.date.fromisoformat(kept["date"])
    release = result(root, kept["line"])[0]
    return (f"Peak figures of the release test of BC Radiance {release}, {day.day} {day:%B %Y}, stock power. "
            "Tokens a second; the highest the test measured, with its clients and prompt.")


def table(head: list[str], rows: list[list[str]], right: set[int]) -> str:
    lines = ["| " + " | ".join(head) + " |",
             "| " + " | ".join("---:" if i in right else "---" for i in range(len(head))) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


def fork_table(root: Path, kept: dict) -> str:
    rows = []
    for model in public_pages.models(root):
        c = cells(root, model, kept)
        rows.append([f"[{model['title']}](bigcherry/docs/models/{model['slug']}.md)", c["cards"], c["decode"],
                     c["prefill"], c["kv_tokens"], c["weights"], c["kv_type"]])
    head = ["Model", "Cards", "Decode, t/s", "Prefill, t/s", "KV cache, tokens", "Weights", "KV cache type"]
    return table(head, rows, {4}) + f"\n{caption(root, kept)}\n"


def readme_table(root: Path, kept: dict) -> str:
    rows = []
    for model in public_pages.models(root):
        c = cells(root, model, kept)
        kv = c["kv_tokens"].replace(",", "")
        session = f"{longest(root, model, int(kv)):,}" if kv.isdigit() else "-"
        rows.append([f"[{model['title']}](docs/reference/engines/radiance/models/{model['slug']}.md)<br>"
                     f"`{model['layout']}`", c["cards"], c["decode"], c["prefill"], c["kv_tokens"],
                     session, c["weights"], c["kv_type"]])
    head = ["Model and layout", "Cards", "Decode, t/s", "Prefill, t/s", "Shared KV cache, tokens",
            "Longest session, tokens", "Weights", "KV cache type"]
    return table(head, rows, {4, 5}) + f"\n{caption(root, kept)}\n"


def readme(root: Path) -> tuple[str, bool]:
    """The repository README with its table written, and whether that differs from the file."""
    text = (root / README).read_text(encoding="utf-8")
    kept = data(root)
    if kept is None:
        return text, False
    written = BLOCK.sub(lambda m: m[1] + readme_table(root, kept) + m[3], text)
    return written, written != text


def check(root: Path) -> list[str]:
    kept = data(root)
    if kept is None:
        return []
    errors = []
    if passed_rows(root)[-1] != kept["line"]:
        errors.append(f"{DATA}: not the newest PASS row of {RECORD}; "
                      "run feature-report --release-figures --from RESULT")
    errors += [f"{path.as_posix()}: the release figures are out of date; run feature-report --release-figures"
               for path in stale_reference_pages(root)]
    if readme(root)[1]:
        errors.append(f"{README}: the peaks block is out of date; run feature-report --release-figures")
    return errors


def write(root: Path) -> list[str]:
    """The tables from the kept result. -> the files written."""
    written = []
    text, changed = readme(root)
    if changed:
        (root / README).write_text(text, encoding="utf-8")
        written.append(str(README))
    for path, text in stale_reference_pages(root).items():
        (root / path).write_text(text, encoding="utf-8")
        written.append(path.as_posix())
    return written + public_pages.write(root)


def record(root: Path, source: Path, date: str) -> list[str]:
    """Take the last PASS line of `source`. -> the files written. A line lacking a figure is refused."""
    lines = [line.strip().strip("|").strip() for line in source.read_text(encoding="utf-8").splitlines()
             if "| PASS " in line]
    if not lines:
        raise ValueError(f"{source}: no PASS result line")
    line = lines[-1]
    absent = missing(root, line)
    if absent:
        raise ValueError("the result lacks " + ", ".join(absent))
    kept = {"date": date, "line": line, "settings": tested_settings(root, line)}
    written = []
    rows = passed_rows(root)
    if not rows or rows[-1] != line:
        text = (root / RECORD).read_text(encoding="utf-8").splitlines(keepends=True)
        last = max(i for i, row in enumerate(text) if ROW.match(row))  # the record may hold other tables
        text.insert(last + 1, f"| {line} |\n")
        (root / RECORD).write_text("".join(text), encoding="utf-8")
        written.append(str(RECORD))
    (root / DATA).write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    return written + [str(DATA)] + write(root)
