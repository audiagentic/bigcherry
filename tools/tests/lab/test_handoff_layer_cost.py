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
    assert "no mailbox_publish" in capsys.readouterr().err


def test_reads_the_engines_own_dispatch_times(tmp_path):
    head = "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records\n"
    lines = [("mailbox_publish_kernel", 0, 10000), ("scatter_kernel", 13000, 17000), ("grouped_gemm", 20000, 90000),
             ("mailbox_inject_prepare_kernel", 93000, 101000), ("mailbox_inject_kernel", 104000, 107000),
             ("mailbox_add_finish_kernel", 110000, 112000), ("untimed_kernel", None, None)]
    body = "".join(f"1,{i},3,{n},1,0,{'' if a is None else a},{'' if b is None else b},0,9\n"
                   for i, (n, a, b) in enumerate(lines))
    path = tmp_path / "stamps.csv"
    path.write_text(head + body)
    got = mod.reduce(mod.load(path, None))
    assert got["publish"]["dur_us_p50"] == 10.0 and got["inject_prepare"]["gap_before_us_p50"] == 3.0
    assert got["finish"]["n"] == 1


def test_matches_the_mangled_kernel_names_of_a_real_stamp_file(tmp_path):
    head = "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records\n"
    names = ["_ZN12_GLOBAL__N_122mailbox_publish_kernelEPhPKhS2_PK17R3MoeOwnerBinding",
             "_ZN12halo_moesort12_GLOBAL__N_120scatter_small_kernelILb0EEEvPKiPiS4_S4_",
             "_Z33r4d_grouped_gemm_kernelIvEvv",
             "_ZN12_GLOBAL__N_129mailbox_inject_prepare_kernelEPhPKjS2_jjj",
             "_ZN12_GLOBAL__N_121mailbox_inject_kernelEPhPKjjjjjS2_PiPtPvj",
             "_ZN12_GLOBAL__N_125mailbox_add_finish_kernelEPKjPjP16Consump"]
    spans = [(0, 13000), (16000, 18000), (21000, 90000), (93000, 98000), (101000, 102000), (105000, 107000)]
    body = "".join(f"8,{i},2050,{n},1,0,{a},{b},0,894\n" for i, (n, (a, b)) in enumerate(zip(names, spans)))
    path = tmp_path / "stamps.csv"
    path.write_text(head + body)
    got = mod.reduce(mod.load(path, None))
    assert [got[k]["n"] for k in ("publish", "scatter", "inject_prepare", "inject", "finish")] == [1] * 5
    assert got["scatter"]["dur_us_p50"] == 2.0 and got["inject"]["dur_us_p50"] == 1.0
    assert mod.main([str(path)]) == 0
