import importlib.util
import re
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "kernel_trace_summary", Path(__file__).resolve().parents[2] / "lab" / "radiance" / "kernel_trace_summary.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def row(name, start, end):
    return {"Kernel_Name": name, "Start_Timestamp": str(start), "End_Timestamp": str(end)}


def trace():
    return {
        ("A", "0"): [row("outside", 0, 5), row("ar", 5, 10), row("dot", 10, 30), row("ar", 30, 40)],
        ("A", "1"): [row("early", 10, 20), row("contained", 13, 18), row("tail", 40, 100)],
        ("B", "0"): [row("ar", 6, 12), row("other", 14, 32), row("ar", 32, 43)],
    }


def test_overlap_across_queues_and_change_of_slowest_rank():
    n, base, trial, times = mod.replay(trace(), re.compile("ar$"), "dot", ["A"], 10, 40)
    assert (n, base, trial) == (1, 20, 18)
    assert times["A"] == {"contained": [5], "early": [5], "dot": [10], "ar": [10]}
    assert times["B"] == {"other": [18], "ar": [11]}


def test_refuse_misaligned_collectives():
    events = trace()
    events["B", "0"][-1]["Kernel_Name"] = "ar2"
    with pytest.raises(ValueError, match="sequence"):
        mod.replay(events, re.compile("ar[2]?$"), "dot", ["A"])


def test_only_complete_intervals():
    with pytest.raises(ValueError, match="boundaries"):
        mod.replay(trace(), re.compile("ar$"), "dot", ["B"], 11, 40)


def test_device_busy_time_is_union_even_for_nested_and_disjoint_events():
    rows = [(8, 3, "a"), (10, 1, "b"), (20, 18, "c"), (22, 18, "d")]
    assert mod.exclusive_costs(rows) == [5, 4, 2, 2]


def test_unknown_rank_is_not_a_zero_saving():
    with pytest.raises(ValueError, match="recorded rank"):
        mod.replay(trace(), re.compile("ar$"), "dot", ["GPU 0"])
