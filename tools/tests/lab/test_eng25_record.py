import json

import numpy as np
import pytest
from lab.radiance import eng25_record as rec


def test_corpus_is_paired_and_disjoint():
    items = json.loads(rec.LIST.read_text())["texts"]
    assert len({i["id"] for i in items}) == len({i["sha256"] for i in items}) == 20
    for split in ("train", "heldout"):
        assert sorted(i["kind"] for i in items if i["split"] == split) == [
            "de",
            "docs",
            "es",
            "fiction",
            "fr",
            "news",
            "science",
            "tools",
            "wiki-en",
            "wiki-ja",
        ]


def test_counter_checks():
    a = np.zeros((128, 512), dtype=np.int64)
    b = a.copy()
    b[:48, 0] = rec.TOKENS * 10
    assert not rec.completed(a, a)
    assert rec.completed(a, b)
    with pytest.raises(ValueError):
        rec.completed(b, a)
    with pytest.raises(ValueError):
        rec.completed(a, b * 2)


@pytest.mark.parametrize("fault", ["", "cached", "prefix"])
def test_record(tmp_path, fault):
    heat = tmp_path / "heat"
    data = np.zeros((128, 512), "<u4")
    data.tofile(heat)
    out = tmp_path / "out"

    def post(path, **args):
        if path == "/tokenize":
            return {
                "tokens": [0 if fault == "prefix" else ord(args["content"])]
                * rec.TOKENS
            }
        data[:48, args["prompt"][0]] += 10 * rec.TOKENS
        data.tofile(heat)
        return {
            "usage": {
                "prompt_tokens": rec.TOKENS,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": int(fault == "cached")},
            }
        }

    samples = [({"split": "train", "id": 1}, "A"), ({"split": "heldout", "id": 2}, "B")]
    if fault:
        with pytest.raises(ValueError):
            rec.record(samples, heat, out, post)
        assert not (out / "complete").exists()
        return
    rec.record(samples, heat, out, post)
    assert (out / "complete").exists()
    assert len((out / "manifest.jsonl").read_text().splitlines()) == 2
    train = rec.snapshot(out / "train/1.bin")
    test = rec.snapshot(out / "heldout/2.bin")
    assert not train[:, 66].any() and not test[:, 65].any()
    np.testing.assert_array_equal(train + test, data)


def test_transcripts_are_reproducible():
    for item in json.loads(rec.LIST.read_text())["texts"]:
        if item["kind"] == "tools":
            assert (
                rec.hashlib.sha256(rec.transcript(item["split"]).encode()).hexdigest()
                == item["sha256"]
            )


def test_article_prose_only():
    parser = rec.Paragraphs()
    parser.feed("<title>Unrelated</title><p>A <b>word</b><sup>[1]</sup>.</p>")
    assert "".join(parser.lines) == "\nA word."
