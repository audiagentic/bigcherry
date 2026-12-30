"""The public pages of the test layouts, one each, generated whole (RUM88).

A test layout gets a page when the repository has a config page for it. The page is named after the cards it uses, never
after the layout: its drawing, its settings, what differs from the recommended layout and a link to what was measured
all come from the two files. A tree without the config pages (the publisher's copy) leaves the committed pages alone.
"""
import re
from pathlib import Path

import yaml

from . import model_diagrams, public_pages

SOURCE = "https://github.com/audiagentic/bigcherry/blob/main/"
CARDS = {"gfx1100": "RX 7900 XTX", "gfx1201": "Radeon AI PRO R9700", "gfx1030": "RX 6900 XT"}
OWNED = {"gfx1100": 2, "gfx1201": 1, "gfx1030": 1}   # what "all" means on the measuring PC
# Settings worth a word in a title when two layouts use the same cards.
WORDS = {"models.kv-cache-dtype": "{} cache", "models.kv-cache-tokens": "{:,}-token cache",
         "x.helper.combine": "helpers add results", "models.max-num-batched-tokens": "{}-token steps"}
SKIPPED = ("x.description", "x.variant-of", "x.differs", "x.recommended", "x.min-release", "x.power", "x.schema",
           "x.handoff.heat")


def _count(item: dict) -> int:
    return OWNED[item["arch"]] if item.get("count", 1) == "all" else int(item.get("count", 1))


def cards_of(doc: dict) -> str:
    def names(items, place=False):
        out = []
        for item in items:
            count, card = _count(item), CARDS[item["arch"]]
            tail = " (coldest experts)" if place and item.get("placement") == "tail" else ""
            out.append((f"{count} x {card}" if count > 1 else card) + tail)
        return ", ".join(out)

    x = doc.get("x-bigcherry", {})
    helpers = x.get("helpers")
    return names(x.get("ranks", [])) + (f"; helpers: {names(helpers, True)}" if helpers else "")


def flat(doc: dict) -> dict:
    """The settings of a layout that say how it behaves, by dotted name."""
    (_, entry), = doc["models"].items()
    out = {}

    def walk(prefix, value):
        if prefix in SKIPPED:
            return
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}.{key}", inner)
        else:
            out[prefix] = Path(value).name if prefix == "models.model" else value

    walk("models", entry)
    walk("x", doc.get("x-bigcherry", {}))
    return out


def _weights(doc: dict) -> str:
    """The weight format a model file's name states."""
    name = Path(next(iter(doc["models"].values()))["model"]).name.lower()
    found = re.search(r"iq8r|iq4r|fp8|int4|w4nl64|hcbf16", name)
    return found[0].upper() if found else "other"


def _shown(value) -> str:
    if value is None:
        return "not set"
    if isinstance(value, list):
        return "; ".join(", ".join(f"{k} {v}" for k, v in item.items()) if isinstance(item, dict) else str(item)
                         for item in value)
    return str(value)


def variants(root: Path) -> list[dict]:
    """Every test layout with a config page: its model entry, public title and file name, and both documents."""
    configs = root / public_pages.REFERENCE / "configs"

    def load(path):
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    entries = {}
    for entry in public_pages.models(root):
        doc = load(root / public_pages.layout_path(Path(), entry["layout"]))
        entries[next(iter(doc["models"]))] = (entry, doc)
    found = []
    for page in sorted(configs.glob("*.md")):
        layout = root / public_pages.LAYOUTS / "test" / f"{page.stem}.yaml"
        if not layout.exists():
            continue
        doc = load(layout)
        entry, production = entries[next(iter(doc["models"]))]
        weights = f", {_weights(doc)} weights" if _weights(doc) != _weights(production) else ""
        found.append(dict(entry=entry, production=production, doc=doc, layout=layout.relative_to(root), config=page,
                          title=f"{entry['title']} on {cards_of(doc)}{weights}"))
    for title in {v["title"] for v in found}:
        same = [v for v in found if v["title"] == title]
        if len(same) < 2:
            continue
        settings = [flat(v["doc"]) for v in same]
        varying = [k for k in WORDS if len({repr(s.get(k)) for s in settings}) > 1]
        for variant, mine in zip(same, settings):
            said = [WORDS[k].format(mine[k]) for k in varying if mine.get(k) not in (None, False)]
            if said:
                variant["title"] += f" ({', '.join(said)})"
    for title in {v["title"] for v in found}:
        same = [v for v in found if v["title"] == title]
        for number, variant in enumerate(same[1:], 2):
            variant["title"] += f", variant {number}"
    for variant in found:
        variant["slug"] = re.sub(r"[^a-z0-9.]+", "-", variant["title"].lower().replace(",", "")).strip("-")
    return found


def measured(root: Path, config: Path) -> str:
    link = SOURCE + config.relative_to(root).as_posix() + "#performance"
    section = config.read_text(encoding="utf-8").partition("## Performance")[2].strip()
    if not section or section.startswith("Not measured on the current release"):
        return f"Not measured on the current release. [Earlier records, where there are any]({link})."
    return f"[What was measured with it]({link}), with the release it was measured on."


def page(root: Path, variant: dict) -> str:
    entry, usual, mine = variant["entry"], flat(variant["production"]), flat(variant["doc"])
    rows = [f"| `{key.replace('models.', '', 1).replace('x.', 'x-bigcherry.', 1)}` | {_shown(mine.get(key))} "
            f"| {_shown(usual.get(key))} |"
            for key in sorted(set(mine) | set(usual)) if mine.get(key) != usual.get(key)]
    described = {"title": entry["title"], "cards": cards_of(variant["doc"])}
    return "\n".join([
        f"# {variant['title']}", "",
        "A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. "
        f"The recommended layout is on the [{entry['title']} page](../{entry['slug']}.md).", "",
        f"![{variant['title']}: what each card holds and how one step flows]({variant['slug']}.svg)", "",
        "## Measured", "", measured(root, variant["config"]), "",
        "## Differences from the recommended layout", "",
        "| Setting | This layout | Recommended |", "| --- | --- | --- |", *rows, "",
        "## Settings", "",
        "Replace the model path, and adjust `cards` to your own numbering.", "",
        public_pages.settings(root, described, variant["layout"]).rstrip(), ""])


def generated(root: Path) -> dict[str, str] | None:
    """Page name under docs/public -> text; None where the config pages are not there to generate from."""
    if not (root / public_pages.REFERENCE / "configs").is_dir():
        return None
    out = {}
    for variant in variants(root):
        out[f"models/test/{variant['slug']}.md"] = page(root, variant)
        out[f"models/test/{variant['slug']}.svg"] = model_diagrams.svg(
            root, variant["entry"], variant["layout"], f"{variant['entry']['title']}: test layout")
    return out


def index(root: Path, model: dict) -> str | None:
    """The list a model page shows; None keeps what is committed."""
    if generated(root) is None:
        return None
    return "".join(f"- [{v['title']}](test/{v['slug']}.md)\n" for v in variants(root)
                   if v["entry"]["slug"] == model["slug"])


def orphans(root: Path, current: dict[str, str]) -> list[Path]:
    folder = root / public_pages.PAGES / "models/test"
    return [path for path in sorted(folder.glob("*"))
            if path.relative_to(root / public_pages.PAGES).as_posix() not in current]
