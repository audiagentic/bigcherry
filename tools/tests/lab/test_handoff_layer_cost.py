import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "handoff_layer_cost", Path(__file__).resolve().parents[2] / "lab" / "radiance" / "handoff_layer_cost.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

HEADER = "Kind,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n"


def row(agent, queue, name, start, end):
    return f"KERNEL_DISPATCH,{agent},{queue},{name},{start},{end}\n"


def write(tmp_path, rows):
    path = tmp_path / "trace.csv"
    path.write_text(HEADER + "".join(rows))
    return path


def layer(t, agent="1", queue="7"):
    """One empty handed-off layer from time t (ns): publish 10 us, scatter 4, a GEMM between, then prepare 8, inject 3, finish 2,
    each behind a 3 us gap."""
    return [row(agent, queue, "void mailbox_publish_kernel(...)", t, t + 10000),
            row(agent, queue, "scatter_kernel", t + 13000, t + 17000),
            row(agent, queue, "grouped_gemm", t + 20000, t + 90000),
            row(agent, queue, "mailbox_inject_prepare_kernel", t + 93000, t + 101000),
            row(agent, queue, "mailbox_inject_kernel", t + 104000, t + 107000),
            row(agent, queue, "mailbox_add_finish_kernel", t + 110000, t + 112000)]


def test_reduce_gives_each_ops_duration_and_gap(tmp_path):
    rows = layer(1_000_000) + layer(2_000_000) + layer(3_000_000)
    got = mod.reduce(mod.load(write(tmp_path, rows), None))
    assert got["publish"]["n"] == 3 and got["publish"]["dur_us_p50"] == 10.0
    assert got["scatter"]["dur_us_p50"] == 4.0 and got["scatter"]["gap_before_us_p50"] == 3.0
    assert got["inject_prepare"]["dur_us_p50"] == 8.0 and got["inject_prepare"]["gap_before_us_p50"] == 3.0
    assert got["inject"]["dur_us_p50"] == 3.0 and got["finish"]["dur_us_p50"] == 2.0
    assert got["layer_total"]["us"] == 10 + (4 + 3) + (8 + 3) + (3 + 3) + (2 + 3) + got["publish"]["gap_before_us_p50"]


def test_the_agent_filter_and_the_wrong_process(tmp_path, capsys):
    rows = layer(1_000_000, agent="1") + layer(1_000_000, agent="2", queue="9")
    assert mod.reduce(mod.load(write(tmp_path, rows), "2"))["publish"]["n"] == 1
    path = write(tmp_path, [row("1", "7", "grouped_gemm", 0, 5)])
    assert mod.main([str(path)]) == 1
    assert "no mailbox_publish_kernel" in capsys.readouterr().err
