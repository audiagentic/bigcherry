"""Card-and-memory diagrams of the public model pages, drawn from a production layout (RUM88).

Each card's role, its share bars and the values in its labels come from the layout file. Only short labels are written
by hand, in diagrams/<page>.toml; a {name} in a label is filled from the layout, and a name the layout lacks stops the
build, so a changed layout cannot leave a stale diagram. The cards and links are in diagrams/hardware.toml. A label that
does not fit its box also stops the build.

The hand-written summary, steps and arrow names describe the model's production layout. Any other layout gets them from
its shape (GENERIC), and shows only the blocks whose facts it has, so no config needs hand work. The SVG carries its own light and dark colours, and uses no web font, script
or external reference. feature-report --public-pages writes and checks them.
"""
from __future__ import annotations

import html
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parent / "diagrams"
FONT = "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, 'Liberation Sans', sans-serif"

# ---------------------------------------------------------------- text measure
# Advance widths of Arial (as in Liberation Sans) in thousandths of the size: the same on every machine, with no font.
CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~·½¼¾⅓⅔≤≥×Σ–—’'
REGULAR = (
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778,
    722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278,
    278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584, 333, 834, 834, 834, 834,
    834, 549, 549, 584, 618, 556, 1000, 222,
)
BOLD = (
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778,
    722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333,
    278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611,
    611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584, 333, 834, 834, 834, 834,
    834, 549, 549, 584, 600, 556, 1000, 278,
)


def text_width(text: str, size: float, bold: bool = False) -> float:
    table = BOLD if bold else REGULAR
    return sum(table[CHARS.index(c)] if c in CHARS else 1000 for c in text) * size / 1000 * 1.08   # wider fallback faces


def fits(text: str, size: float, width: float, bold: bool = False, where: str = "") -> str:
    if text_width(text, size, bold) > width:
        raise SystemExit(f"label too long for its box ({where}): {text!r}")
    return text


# ---------------------------------------------------------------- facts from the layout
FRACTION = {(1, 2): "½", (2, 4): "½", (1, 4): "¼", (3, 4): "¾", (1, 3): "⅓", (2, 3): "⅔"}
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 16: "sixteen"}
KV_SHORT = {"i8": "INT8", "bf16_i8": "BF16 / INT8", "bf16": "BF16", "fp8": "FP8"}


def num(value) -> str:
    return f"{value:,}"


def tune_pin(text: str) -> dict[str, str]:
    out = {}
    for part in text.split(";"):
        for item in part.partition(":")[2].split(","):
            if "=" in item:
                key, value = item.split("=", 1)
                out[key.strip()] = value.strip()
    return out


def ownership(text: str) -> dict[str, list[int]]:
    return {k: [int(v) for v in vs.split(",")] for k, vs in (p.split("=", 1) for p in text.split(";") if "=" in p)}


@dataclass
class Card:
    index: int
    name: str
    memory: str
    arch: str
    link: str
    role: str = "unused"          # engine | rank | helper-head | helper-tail | unused
    rank: int | None = None
    shares: dict = field(default_factory=dict)
    budget: bool = False          # a helper whose memory the layout states, not the planner


def assign(cards: list[Card], doc: dict) -> None:
    """Roles by architecture, in device order: `ranks` are the engine cards, `helpers` the expert helpers."""
    x = doc.get("x-bigcherry", {})
    entry = next(iter(doc["models"].values()))
    tp = int(entry.get("tp", 1))
    free = list(cards)

    def take(arch, count):
        found = [c for c in free if c.arch == arch]
        found = found if count == "all" else found[: int(count)]
        if count != "all" and len(found) < int(count):
            raise SystemExit(f"layout asks for {count} x {arch}; the hardware file has {len(found)}")
        for c in found:
            free.remove(c)
        return found

    rank = 0
    for item in x.get("ranks", []):
        for c in take(item["arch"], item.get("count", 1)):
            c.role, c.rank = ("rank" if tp > 1 else "engine"), rank
            rank += 1
    if rank != tp:
        raise SystemExit(f"tp is {tp} but the ranks list {rank} cards")
    for item in x.get("helpers", []):
        for c in take(item["arch"], item.get("count", 1)):
            c.role = f"helper-{item.get('placement', 'head')}"
            c.budget = "budget-mib" in item or "helper-budgets-mib" in x.get("memory", {})
    table = ownership(entry["tp-ownership"]) if entry.get("tp-ownership") else {}
    if entry.get("expert-split"):
        table["experts"] = [int(v) for v in str(entry["expert-split"]).split(",")]
    for c in cards:
        if c.rank is not None:
            c.shares = {k: (v[c.rank], sum(v)) for k, v in table.items() if k != "kvfirst"}
            if "kvfirst" in table:
                # the KV heads a rank holds: kvfirst .. kvfirst + kv - 1; ranks may hold copies of the same head
                heads = lambda r: set(range(table["kvfirst"][r], table["kvfirst"][r] + table["kv"][r]))
                total = max(table["kvfirst"][r] + table["kv"][r] for r in range(tp))
                own = heads(c.rank)
                copy = any(own & heads(r) for r in range(tp) if r != c.rank)
                c.shares["kvheads"] = (sorted(own), total, copy)
            if "tp-ownership" not in entry:
                c.shares["even"] = (1, tp)


def facts(doc: dict, model: dict) -> dict[str, str]:
    entry = next(iter(doc["models"].values()))
    x = doc.get("x-bigcherry", {})
    f: dict[str, str] = {}
    simple = {"sessions": ("max-num-seqs", str), "draft_tokens": ("num-speculative-tokens", str),
              "checkpoint": ("checkpoint-interval", lambda v: num(int(v))),
              "kv_short": ("kv-cache-dtype", lambda v: KV_SHORT[v])}
    for name, (key, fmt) in simple.items():
        if key in entry:
            f[name] = fmt(entry[key])
    yarn = re.fullmatch(r"yarn:(\d+(?:\.\d+)?)", str(entry.get("rope-scaling", "")))
    window = int(model["native_context"] * (float(yarn[1]) if yarn else 1.0))
    f["window"] = num(min(window, int(entry.get("max-model-len", window))))
    handoff = x.get("handoff", {})
    if isinstance(handoff.get("small-lanes"), list):
        f["lanes"] = " · ".join(str(v) for v in handoff["small-lanes"]) + " rows"
    if "histogram-period-s" in handoff:
        f["histogram_s"] = str(handoff["histogram-period-s"])
    if x.get("helper", {}).get("combine"):
        f["combine"] = "on"
    pin = tune_pin(x.get("tuning", {}).get("tune-pin", ""))
    if "ts_pieces" in pin:
        f["pieces"] = pin["ts_pieces"]
        f["coded"] = " · coded" if "ts_coded_min" in pin else ""
    if entry.get("vision-tower-placement") == "ram":
        f["vision_ram"] = "on"
    if entry.get("ngram-placement") == "ram":
        f["ngram_ram"] = "on"
    return f


# What a layout that is not the model's production one says, by the way it uses the cards.
GENERIC = {
    "helpers": (["Engine routes rows", "Rows to helpers", "Helpers compute", "Results back"],
                ("rows to experts", "expert results")),
    "split": (["Compute shares", "Parts to memory", "Shares added", "Sums back"], ("each card's part", "finished sums")),
    "one": (["Run all layers", "Check drafts", "Keep the good", "Draft the next"], ("", "")),
}


def shape(doc: dict) -> tuple[str, str]:
    """(kind, words): helpers, split or one card, and the sentence that says so."""
    entry = next(iter(doc["models"].values()))
    x = doc.get("x-bigcherry", {})
    tp = int(entry.get("tp", 1))
    helpers = x.get("helpers", [])
    words = f"{tp} {'engine cards' if helpers else 'cards'} share every layer" if tp > 1 else "1 card runs every layer"
    if helpers:
        return "helpers", words.replace("1 card runs every layer", "1 engine card") + " · with expert helpers"
    return ("split" if tp > 1 else "one"), words


def for_layout(model: dict, doc: dict) -> dict:
    """The labels of a layout other than the production one: the summary, steps and arrows of its shape."""
    kind, words = shape(doc)
    steps, (out, back) = GENERIC[kind]
    cards = dict(model.get("cards", {}))
    for role, other in (("engine", "rank"), ("rank", "engine")):
        if role not in cards and other in cards:
            cards[role] = cards[other]
    sessions = " · {sessions} sessions" if "max-num-seqs" in next(iter(doc["models"].values())) else ""
    host = model["host"]
    if int(next(iter(doc["models"].values())).get("tp", 1)) > 1 and not any(
            b.get("needs") == "split" for b in host["blocks"]):
        exchange = {"label": "Exchange", "kind": "flow", "needs": "split"}
        host = host | {"blocks": [exchange, *host["blocks"]]}
    return model | {"host": host, "summary": words + sessions, "cards": cards, "loose": True,
                    "steps": [{"n": n, "label": label} for n, label in enumerate(steps, 1)],
                    "arrows": {"out": out, "back": back, "cache": model["arrows"]["cache"]}}


def known(text: str, f: dict) -> bool:
    return all(n in f or n == "kv_share" for n in re.findall(r"{(\w+)}", text))


def fill(text: str, f: dict) -> str:
    missing = [n for n in re.findall(r"{(\w+)}", text) if n not in f]
    if missing:
        raise SystemExit(f"the layout does not give {', '.join(missing)} for: {text}")
    return text.format(**f)


# ---------------------------------------------------------------- style
STYLE = """
svg { --bg:#f8fafc; --edge:#dbe3ec; --ink:#0f172a; --muted:#56657a; --card:#ffffff; --cardedge:#cbd5e1;
  --eng:#2563eb; --engsoft:#e8f0ff; --hlp:#c2410c; --hlpsoft:#fff0e4; --off:#94a3b8;
  --draft:#15803d; --draftsoft:#e6f6ea; --out:#0f8a7e; --back:#d61f69; --cache:#7c3aed; --cachesoft:#f1eaff;
  --host:#334155; --hostsoft:#eef2f7; --gold:#c99a2e; --plain:#64748b; --plainsoft:#f1f4f8; --bar:#e2e8f0;
  --onbadge:#ffffff; }
@media (prefers-color-scheme: dark) {
  svg { --bg:#0f1622; --edge:#263244; --ink:#e6edf6; --muted:#a3b3c8; --card:#162132; --cardedge:#2f3e54;
    --eng:#3f72e8; --engsoft:#1b2b4b; --hlp:#d4621f; --hlpsoft:#3a2617; --off:#64748b;
    --draft:#34c46a; --draftsoft:#16301f; --out:#2fd4c0; --back:#ff5c9a; --cache:#a98bff; --cachesoft:#281f46;
    --host:#b8c4d6; --hostsoft:#18222f; --gold:#d8b052; --plain:#8796ab; --plainsoft:#1c2738; --bar:#2a3a50;
    --onbadge:#0f1622; }
}
text { font-family: FONT; fill: var(--ink); }
.muted { fill: var(--muted); }
.white { fill: #ffffff; }
.panel { fill: var(--bg); stroke: var(--edge); }
.card { fill: var(--card); stroke: var(--cardedge); }
.card.off { stroke: var(--off); stroke-dasharray: 6 4; fill: none; }
.band-engine, .band-rank, .sw-eng { fill: var(--eng); }
.band-helper-head, .band-helper-tail, .sw-hlp { fill: var(--hlp); }
.k-layers { fill: var(--engsoft); } .a-layers { fill: var(--eng); }
.k-draft { fill: var(--draftsoft); } .a-draft { fill: var(--draft); }
.k-experts { fill: var(--hlpsoft); } .a-experts { fill: var(--hlp); }
.k-cache { fill: var(--cachesoft); } .a-cache { fill: var(--cache); }
.k-plain, .k-sum, .k-image, .k-table { fill: var(--plainsoft); }
.a-plain, .a-sum, .a-image, .a-table { fill: var(--plain); }
.k-flow { fill: var(--plainsoft); } .a-out { fill: var(--out); } .a-back { fill: var(--back); }
.bar { fill: var(--bar); }
.gold { fill: var(--gold); } .gold.off { fill: var(--off); opacity: .6; }
.finger { fill: var(--card); opacity: .55; }
.out { stroke: var(--out); fill: none; } .out-head { fill: var(--out); }
.back { stroke: var(--back); fill: none; } .back-head { fill: var(--back); }
.cache { stroke: var(--cache); fill: none; stroke-dasharray: 5 3; } .cache-head { fill: var(--cache); }
.idle { stroke: var(--off); fill: none; stroke-dasharray: 3 4; }
.b-out { fill: var(--out); } .b-back { fill: var(--back); } .b-step { fill: var(--ink); }
.btext { fill: var(--onbadge); font-weight: 700; }
.host { fill: var(--hostsoft); stroke: var(--host); }
.box { fill: var(--card); stroke: var(--cardedge); }
.pin { stroke: var(--host); }
.chev { fill: var(--muted); }
""".replace("FONT", FONT)


class Svg:
    def __init__(self):
        self.parts: list[str] = []

    def add(self, s: str):
        self.parts.append(s)

    def rect(self, x, y, w, h, cls, r=0, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" class="{cls}" {extra}/>')

    def text(self, x, y, s, size, cls="", bold=False, anchor="start"):
        weight = ' font-weight="700"' if bold else ""
        c = f' class="{cls}"' if cls else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{weight}{c} text-anchor="{anchor}">'
                 f"{html.escape(s)}</text>")

    def badge(self, cx, cy, n, cls, r=10):
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" class="{cls}"/>')
        self.text(cx, cy + r * 0.42, str(n), round(r * 1.25, 1), cls="btext", anchor="middle")

    def arrow(self, x, y1, y2, cls, both=False, width=3):
        d = 1 if y2 > y1 else -1
        a, b = (y1 + d * 8 if both else y1), y2 - d * 8
        self.add(f'<line x1="{x:.1f}" y1="{a:.1f}" x2="{x:.1f}" y2="{b:.1f}" class="{cls}" stroke-width="{width}"/>')
        for tip, dd in ((y2, d), *(((y1, -d),) if both else ())):
            self.add(f'<path d="M{x - 6:.1f},{tip - dd * 10:.1f} L{x + 6:.1f},{tip - dd * 10:.1f} L{x:.1f},{tip:.1f} Z"'
                     f' class="{cls}-head"/>')


# ---------------------------------------------------------------- pieces
W, M, GAP, PAD = 900, 18, 12, 10
LABEL, VALUE = 14, 13
ROLE = {"engine": "ENGINE", "helper-head": "HELPER · HOT", "helper-tail": "HELPER · COLD", "unused": "NOT USED"}
HEAT = {"hot": (1.0, .82, .66), "mid": (.7, .5, .38), "cold": (.42, .3, .22)}
BLOCK_H = {"experts": 64}
SHARE_ROW = 36


def share_rows(card: Card) -> list[tuple[str, str, float]]:
    s, rows = card.shares, []

    def row(label, n, t):
        rows.append((label, f"{num(n)} / {num(t)}", n / t if t else 0))

    if "even" in s:
        rows.append(("Rest of layer", FRACTION.get(s["even"], "1 / %d" % s["even"][1]), 1 / s["even"][1]))
    if "q" in s:
        row("Query heads", *s["q"])
    if "kv" in s and "kvheads" not in s:
        row("KV heads", *s["kv"])
    if "ffn" in s:
        row("FFN rows", *s["ffn"])
    if "lk" in s and "lv" in s:
        row("Delta-net heads", s["lk"][0] + s["lv"][0], s["lk"][1] + s["lv"][1])
    if "shx" in s:
        row("Shared expert", *s["shx"])
    if "experts" in s:
        row("Experts", *s["experts"])
    return rows


def kv_share(card: Card) -> tuple[str, float] | None:
    """What part of the KV cache a rank holds; None when it holds none."""
    s = card.shares
    if "kvheads" in s:
        own, total, copy = s["kvheads"]
        if not own:
            return None
        if len(own) == total:
            return "all", 1.0
        names = ", ".join(str(h + 1) for h in own)
        return f"head{'s' if len(own) > 1 else ''} {names}{' (copy)' if copy else ''}", len(own) / total
    if "kv" in s:
        n, t = s["kv"]
        return (FRACTION.get((n, t), f"{n}/{t}"), n / t) if n else None
    if "even" in s:
        return FRACTION.get(s["even"], f"1/{s['even'][1]}"), 1 / s["even"][1]
    return "all", 1.0


def blocks_for(card: Card, model: dict, f: dict) -> list[dict]:
    spec = model.get("cards", {}).get(card.role)
    if not spec:
        return []
    out = []
    for b in spec["blocks"]:
        if b.get("needs") and b["needs"] not in f:
            continue
        if model.get("loose"):
            if not known(b["label"], f):
                continue
            # a card that computes only its part of a layer is not labelled as running all of it
            if b["kind"] == "layers" and "split" in f:
                continue
        if b.get("needs_share") and not card.shares.get(b["needs_share"], (0,))[0]:
            continue
        b = dict(b)
        g = dict(f)
        # an unknown value is left out, and so is a share the layout replaces with a stated budget
        if (model.get("loose") and not known(b.get("value", ""), f)) or (b.get("planner_share") and card.budget):
            b["value"] = ""
        if b["kind"] == "cache" and card.role == "rank":
            share = kv_share(card)
            if share is None:
                continue
            g["kv_share"] = share[0]
            if b.get("fraction"):
                b["frac"] = share[1]
        b["label"] = fill(b["label"], g)
        b["value"] = fill(b.get("value", ""), g)
        out.append(b)
    return out


def experts_grid(s: Svg, x, y, w, h, heat: str, seed: int):
    size, gap = 8, 3
    cols, rows = int((w + gap) // (size + gap)), max(1, int((h + gap) // (size + gap)))
    ox = x + (w - (cols * (size + gap) - gap)) / 2
    levels = HEAT[heat]
    for j in range(rows):
        for i in range(cols):
            o = levels[(i * 7 + j * 5 + seed) % 3]
            s.add(f'<rect x="{ox + i * (size + gap):.1f}" y="{y + j * (size + gap):.1f}" width="{size}" height="{size}"'
                  f' rx="2" class="a-experts" opacity="{o}"/>')


def icon(s: Svg, kind: str, x, y):
    """A 16 px glyph at (x, y) top-left."""
    if kind == "layers":
        for k in range(4):
            s.rect(x, y + k * 4.2, 16, 2.6, "a-layers", 1.3)
    elif kind == "draft":
        for k in range(3):
            s.rect(x + k * 6, y + 4, 4, 8, "a-draft", 1.2, f'opacity="{1 - k * .28:.2f}"')
    elif kind == "cache":
        for k in range(3):
            s.rect(x, y + 1 + k * 5.4, 16, 3.6, "a-cache", 1.6, f'opacity="{1 - k * .25:.2f}"')
    elif kind == "experts":
        for j in range(2):
            for i in range(2):
                s.rect(x + i * 8.5, y + j * 8.5, 7, 7, "a-experts", 1.6, f'opacity="{1 - (i + j) * .25:.2f}"')
    elif kind == "flow":
        s.add(f'<path d="M{x},{y + 5} h11 l-3.5,-3.5 M{x + 11},{y + 5} l-3.5,3.5" class="out" stroke-width="2.2"/>')
        s.add(f'<path d="M{x + 16},{y + 12} h-11 l3.5,-3.5 M{x + 5},{y + 12} l3.5,3.5" class="back" stroke-width="2.2"/>')
    elif kind == "image":
        s.add(f'<rect x="{x}" y="{y + 1}" width="16" height="13" rx="2" fill="none" style="stroke:var(--plain)" '
              f'stroke-width="1.8"/>')
        s.add(f'<path d="M{x + 2},{y + 12} l4,-5 l3,3 l2,-2 l3,4 Z" class="a-image"/>')
        s.add(f'<circle cx="{x + 11.5}" cy="{y + 5}" r="1.6" class="a-image"/>')
    elif kind == "table":
        for j in range(3):
            for i in range(3):
                s.rect(x + i * 5.6, y + 1 + j * 5, 4.4, 3.8, "a-table", 0.8, f'opacity="{.9 - (i + j) * .12:.2f}"')
    elif kind == "sum":
        s.add(f'<text x="{x + 8}" y="{y + 14}" font-size="17" font-weight="700" text-anchor="middle" '
              f'style="fill:var(--plain)">\u03a3</text>')
    else:
        s.add(f'<circle cx="{x + 8}" cy="{y + 8}" r="6.5" fill="none" class="out" style="stroke:var(--plain)" '
              f'stroke-width="2"/>')
        s.add(f'<path d="M{x + 8},{y + 4} v4.5 h3.5" fill="none" style="stroke:var(--plain)" stroke-width="2"/>')


def two_lines(b: dict, w: float) -> bool:
    """The value goes under the label when both do not fit on one line."""
    value = b.get("value", "")
    room = w - 10 - 38
    return bool(value) and text_width(b["label"], LABEL, True) + text_width(value, VALUE) + 8 > room


def block_height(b: dict, w: float) -> float:
    return BLOCK_H.get(b["kind"], 36) + (12 if b.get("frac") is not None else 0) + (17 if two_lines(b, w) else 0)


def draw_block(s: Svg, b: dict, x, y, w, h, seed, where):
    kind = b["kind"]
    s.rect(x, y, w, h, f"k-{kind}", 7)
    s.rect(x, y, 4, h, f"a-{kind}", 2)
    tx = x + 14
    if b.get("step"):
        s.badge(x + 22, y + 18, b["step"], "b-step", r=9)
        tx += 20
    else:
        icon(s, kind, tx, y + 10)
        tx += 24
    value = b.get("value", "")
    room = x + w - 10 - tx
    second = two_lines(b, w)
    fits(b["label"], LABEL, room - (text_width(value, VALUE) + 8 if value and not second else 0), True, where)
    s.text(tx, y + 23, b["label"], LABEL, bold=True)
    if value and second:
        s.text(tx, y + 40, fits(value, VALUE, room, where=where), VALUE, cls="muted")
    elif value:
        s.text(x + w - 10, y + 23, value, VALUE, cls="muted", anchor="end")
    body = y + (51 if second else 34)
    if kind == "experts":
        experts_grid(s, x + 12, body, w - 22, y + h - 6 - body, b.get("heat", "mid"), seed)
    elif kind == "cache" and h > 50 and b.get("frac") is None:
        rows = int((y + h - 4 - body) // 9)
        for k in range(rows):
            s.rect(x + 12, body + k * 9, w - 22, 5, "a-cache", 2.5, f'opacity="{.55 - .1 * (k % 3):.2f}"')
    if b.get("frac") is not None:
        s.rect(x + 12, y + h - 14, w - 22, 7, "bar", 3.5)
        s.rect(x + 12, y + h - 14, (w - 22) * b["frac"], 7, "a-cache", 3.5)


# ---------------------------------------------------------------- the diagram
def draw(model: dict, hardware: dict, doc: dict) -> str:
    cards = [Card(i, c["name"], c["memory"], c["arch"], c["link"]) for i, c in enumerate(hardware["card"])]
    assign(cards, doc)
    f = facts(doc, model)
    f["shape"] = shape(doc)[1]
    if any(c.role.startswith("helper") for c in cards):
        f["helpers"] = "on"
    if sum(c.role == "rank" for c in cards) > 1:
        f["split"] = "on"
    helpers = any(c.role.startswith("helper") for c in cards)
    tp_n = sum(c.role == "rank" for c in cards)
    s = Svg()
    cw = (W - 2 * M - 3 * GAP) / 4
    inner_w = cw - 2 * PAD

    # header and legend
    s.text(M + 6, 44, model["title"], 26, bold=True)
    s.text(M + 6, 70, fits(fill(model["summary"], f), 14.5, W - 2 * M - 12, where="summary"), 14.5, cls="muted")
    y, lx = 92, M + 6
    for cls in ("out", "back", "cache"):
        label = model["arrows"][cls]
        if not label:
            continue
        s.add(f'<line x1="{lx}" y1="{y + 7}" x2="{lx + 22}" y2="{y + 7}" class="{cls}" stroke-width="3"/>')
        if cls != "cache":
            s.add(f'<path d="M{lx + 20},{y + 1.5} L{lx + 30},{y + 7} L{lx + 20},{y + 12.5} Z" class="{cls}-head"/>')
        s.text(lx + 37, y + 12, label, 13, cls="muted")
        lx += 37 + text_width(label, 13) + 20
    swatches = [("sw-eng", "engine" if not tp_n else "shares every layer")]
    if helpers:
        swatches.append(("sw-hlp", "expert helper"))
    for cls, label in swatches:
        s.rect(lx, y + 1, 13, 13, cls, 3)
        s.text(lx + 19, y + 12, label, 13, cls="muted")
        lx += 19 + text_width(label, 13) + 18
    top = y + 30

    # cards: lay out, then stretch each card's "grow" block so all cards end level
    band_h = 50
    laid = []
    for c in cards:
        items = []
        if c.role == "rank":
            items.append(("shares", share_rows(c), 24 + SHARE_ROW * len(share_rows(c))))
        items += [("block", b, block_height(b, inner_w)) for b in blocks_for(c, model, f)]
        laid.append(items)
    body = max(sum(h + 7 for *_, h in items) for items in laid) if any(laid) else 40
    card_h = band_h + PAD + body + 4
    for c, items in zip(cards, laid):
        spare = body - sum(h + 7 for *_, h in items)
        if items and spare > 0:
            k = next((i for i, it in enumerate(items) if it[0] == "block" and it[1].get("grow")), len(items) - 1)
            kind, b, h = items[k]
            items[k] = (kind, b, h + spare)
        x = M + c.index * (cw + GAP)
        off = c.role == "unused"
        where = f"{c.name}"
        s.add(f'<g aria-label="{html.escape(c.name)}">')
        s.rect(x, top, cw, card_h, "card off" if off else "card", 12)
        if not off:
            s.add(f'<path d="M{x},{top + 12} a12,12 0 0 1 12,-12 h{cw - 24:.1f} a12,12 0 0 1 12,12 v{band_h - 12} '
                  f'h{-cw:.1f} Z" class="band-{c.role}"/>')
        role = ROLE.get(c.role) or f"PART {c.rank + 1} OF {tp_n}"
        tcls = "muted" if off else "white"
        s.text(x + 12, top + 19, role, 11.5, cls=tcls, bold=True)
        s.text(x + 12, top + 40, fits(c.name, 16, cw - 70, True, where), 16, cls=tcls, bold=True)
        s.text(x + cw - 12, top + 40, c.memory, 13, cls=tcls, anchor="end")
        if off:
            s.text(x + cw / 2, top + band_h + body / 2 + 5, "not used", 15, cls="muted", anchor="middle")
        cy = top + band_h + PAD
        for kind, it, h in items:
            if kind == "shares":
                s.text(x + PAD + 2, cy + 13, "Share of each layer", 12.5, cls="muted", bold=True)
                s.badge(x + cw - PAD - 10, cy + 9, 1, "b-step", r=9)
                yy = cy + 24
                for label, value, frac in it:
                    fits(label + value, 13.5, inner_w - 8, where=where)
                    s.text(x + PAD + 2, yy + 13, label, 13.5)
                    s.text(x + cw - PAD - 2, yy + 13, value, 13, cls="muted", anchor="end")
                    s.rect(x + PAD + 2, yy + 19, inner_w - 4, 8, "bar", 4)
                    s.rect(x + PAD + 2, yy + 19, (inner_w - 4) * frac, 8, "a-layers", 4)
                    yy += SHARE_ROW
            else:
                draw_block(s, it, x + PAD, cy, inner_w, h, c.index, where)
            cy += h + 7
        gw = cw * 0.56
        gx = x + (cw - gw) / 2
        s.rect(gx, top + card_h - 1, gw, 9, "gold off" if off else "gold", 2)
        for k in range(1, 14):
            s.rect(gx + k * gw / 14 - 1.2, top + card_h + 1, 2.4, 6, "finger")
        s.add("</g>")

    # links
    link_top, link_h = top + card_h + 8, 96
    host_top = link_top + link_h
    for c in cards:
        cx = M + c.index * (cw + GAP) + cw / 2
        a, b = link_top + 2, host_top - 1
        mid = (a + b) / 2
        if c.role == "unused":
            s.add(f'<line x1="{cx - 22:.1f}" y1="{a}" x2="{cx - 22:.1f}" y2="{b}" class="idle" stroke-width="2"/>')
        else:
            engine_side = c.role in ("engine", "rank")
            down, up = ("out", "back") if engine_side else ("back", "out")
            if model["arrows"]["out"]:
                s.arrow(cx - 34, a, b, down)
                s.arrow(cx - 12, b, a, up)
                s.badge(cx - 34, mid - 14, 2 if down == "out" else 4, f"b-{down}")
                s.badge(cx - 12, mid + 14, 2 if up == "out" else 4, f"b-{up}")
            if any(b_["kind"] == "cache" for b_ in blocks_for(c, model, f)):
                s.arrow(cx + 10, a + 2, b - 2, "cache", both=True, width=2.6)
        if c.link:
            gen, _, lanes = c.link.partition(" ")
            s.text(cx + 24, mid - 2, gen, 13, cls="muted")
            s.text(cx + 24, mid + 14, lanes, 13, cls="muted", bold=True)
        elif c.role != "unused":
            s.text(cx + 24, mid + 5, "PCIe", 13, cls="muted")

    # host
    hp = 12
    tiles = [{**b, "label": fill(b["label"], f),
              "value": "" if model.get("loose") and not known(b.get("value", ""), f) else fill(b.get("value", ""), f)}
             for b in model["host"]["blocks"]
             if b.get("needs", "") in {**f, "": 1}
             and (not model.get("loose") or (known(b["label"], f) and not b.get("production_only")))]
    inner = 116
    if len(tiles) > 5:   # a sixth tile does not fit: leave out the bookkeeping one, which moves no data
        tiles = [t for t in tiles if t["kind"] != "plain"]
    host_h = 38 + inner + hp
    s.rect(M, host_top, W - 2 * M, host_h, "host", 14, 'stroke-width="1.5"')
    s.text(M + hp + 4, host_top + 25, hardware["host"]["title"], 16, bold=True)
    s.text(W - M - hp - 4, host_top + 25, hardware["host"]["tag"], 13, cls="muted", anchor="end")
    py = host_top + 38
    cpu_w = 190
    px = M + hp
    s.rect(px, py, cpu_w, inner, "box", 10, 'stroke-width="1.2"')
    chip_x, chip_y, cs = px + 18, py + 26, 44
    for k in range(5):
        o = 6 + k * 8
        for (x1, y1, x2, y2) in ((chip_x + o, chip_y - 6, chip_x + o, chip_y), (chip_x + o, chip_y + cs, chip_x + o, chip_y + cs + 6),
                                 (chip_x - 6, chip_y + o, chip_x, chip_y + o), (chip_x + cs, chip_y + o, chip_x + cs + 6, chip_y + o)):
            s.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="pin" stroke-width="1.6"/>')
    s.rect(chip_x, chip_y, cs, cs, "box", 5, 'stroke-width="1.8" style="stroke:var(--host)"')
    s.rect(chip_x + 11, chip_y + 11, cs - 22, cs - 22, "a-plain", 3)
    s.text(chip_x + cs + 16, chip_y + 18, "CPU", 16, bold=True)
    s.text(chip_x + cs + 16, chip_y + 36, fits(model["host"]["cpu"], 12.5, cpu_w - cs - 44, where="cpu"), 12.5,
           cls="muted")
    mx = px + cpu_w + 12
    mw = W - M - hp - mx
    s.rect(mx, py, mw, inner, "box", 10, 'stroke-width="1.2"')
    s.text(mx + 14, py + 22, "Main memory", 15, bold=True)
    n = len(tiles)
    tw = (mw - 24 - 8 * (n - 1)) / n
    ty, th = py + 34, inner - 44
    for i, t in enumerate(tiles):
        tx = mx + 12 + i * (tw + 8)
        kind = t["kind"]
        s.rect(tx, ty, tw, th, "k-flow" if kind == "flow" else f"k-{kind}", 7)
        if kind == "flow":
            s.rect(tx, ty, 4, th / 2, "a-out", 2)
            s.rect(tx, ty + th / 2, 4, th / 2, "a-back", 2)
        else:
            s.rect(tx, ty, 4, th, f"a-{kind}", 2)
        if t.get("step"):
            s.badge(tx + tw - 14, ty + 14, t["step"], "b-step", r=9)
        icon(s, kind, tx + 12, ty + 10)
        s.text(tx + 12, ty + 44, fits(t["label"], 13, tw - 18, True, "host"), 13, bold=True)
        if t["value"]:
            s.text(tx + 12, ty + 61, fits(t["value"], 12.5, tw - 18, where="host"), 12.5, cls="muted")
    y = host_top + host_h + 18

    # one decode step
    steps = model["steps"]
    s.text(M + 6, y + 12, "ONE DECODE STEP", 12, cls="muted", bold=True)
    y += 22
    gap = 26
    pw = (W - 2 * M - gap * (len(steps) - 1)) / len(steps)
    for i, st in enumerate(steps):
        x = M + i * (pw + gap)
        s.rect(x, y, pw, 42, "box", 21, 'stroke-width="1.2"')
        cls = {2: "b-out", 4: "b-back"}.get(st["n"], "b-step")
        s.badge(x + 22, y + 21, st["n"], cls, r=12)
        s.text(x + 42, y + 26, fits(st["label"], 14, pw - 50, True, "step"), 14, bold=True)
        if i < len(steps) - 1:
            ax = x + pw + 8
            s.add(f'<path d="M{ax:.1f},{y + 14:.1f} L{ax + 11:.1f},{y + 21:.1f} L{ax:.1f},{y + 28:.1f} Z" class="chev"/>')
    height = y + 42 + 20

    # text alternative from the same data
    desc = [fill(model["summary"], f) + "."]
    for c in cards:
        role = (ROLE.get(c.role) or f"part {c.rank + 1} of {tp_n} of every layer").lower()
        bits = [f"{l} {v}" for l, v, _ in share_rows(c)]
        bits += [f"{b['label']} {b['value']}".strip() for b in blocks_for(c, model, f)]
        link = f", PCIe {c.link}" if c.link else ""
        desc.append(f"{c.name}, {c.memory}{link}: {role}" + (": " + "; ".join(bits) if bits else "") + ".")
    desc.append(f"{hardware['host']['title']} ({hardware['host']['tag']}): "
                + "; ".join(f"{t['label']} {t['value']}".strip() for t in tiles) + ".")
    desc.append("One decode step: " + "; ".join(f"{st['n']} {st['label']}" for st in steps) + ".")
    title = f"{model['title']}: what each card holds and how one step flows"
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height:.0f}" viewBox="0 0 {W} {height:.0f}" '
            f'role="img" aria-labelledby="t d">\n<title id="t">{html.escape(title)}</title>\n'
            f'<desc id="d">{html.escape(" ".join(desc))}</desc>\n<style>{STYLE}</style>\n'
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{height - 1:.0f}" rx="16" class="panel"/>\n')
    return head + "\n".join(s.parts) + "\n</svg>\n"


def svg(root: Path, entry: dict, layout: Path, title: str | None = None) -> str:
    """The diagram of one layout of a model; `entry` is the model's row of public_pages.toml. A `title` marks a layout
    other than the production one."""
    hardware = tomllib.loads((DATA / "hardware.toml").read_text(encoding="utf-8"))
    model = tomllib.loads((DATA / f"{entry['slug']}.toml").read_text(encoding="utf-8"))
    model["title"] = title or entry["title"]
    doc = yaml.safe_load((root / layout).read_text(encoding="utf-8"))
    return draw(for_layout(model, doc) if title else model, hardware, doc)
