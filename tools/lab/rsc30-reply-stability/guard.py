"""guard.py LOG RUNDIR_GLOB BC_SERVE -- command: run it, sampling host memory every 5 s. If the host swaps out more than
LIMIT_MIB since the start, stop the newest matching server with bc-serve's own stop (never a signal)."""
import glob, os, subprocess, sys, time
LIMIT_MIB = 64
log, pattern, bc_serve = sys.argv[1:4]
cmd = sys.argv[sys.argv.index("--") + 1:]
def read(path, keys):
    out = {}
    for line in open(path):
        k = line.split()[0].rstrip(":")
        if k in keys:
            out[k] = int(line.split()[1])
    return out
def sample():
    m = read("/proc/meminfo", {"MemAvailable", "SwapTotal", "SwapFree"})
    v = read("/proc/vmstat", {"pswpout"})
    return m["MemAvailable"] // 1024, (m["SwapTotal"] - m["SwapFree"]) // 1024, v["pswpout"] * os.sysconf("SC_PAGESIZE") >> 20
gate = int(os.environ.get("FREE_GATE_MIB", "0"))
free = read("/proc/meminfo", {"MemFree"})["MemFree"] // 1024
with open(log, "a") as f:
    f.write(f"gate MemFree_MiB={free} need_MiB={gate}\n")
if free < gate:
    print(f"NOT STARTED: MemFree {free} MiB < {gate} MiB", flush=True)
    sys.exit(4)
start = time.time()
first = sample()
child = subprocess.Popen(cmd)
low, aborted = first[0], False
with open(log, "a") as f:
    f.write(f"start MemAvailable_MiB={first[0]} swap_used_MiB={first[1]} pswpout_MiB={first[2]}\n")
    while child.poll() is None:
        time.sleep(5)
        s = sample()
        low = min(low, s[0])
        f.write(f"{time.strftime('%H:%M:%S', time.gmtime())} {s[0]} {s[1]} {s[2]}\n"); f.flush()
        if not aborted and s[2] - first[2] > LIMIT_MIB:
            runs = [d for d in glob.glob(pattern) if os.path.getmtime(d) >= start - 5]
            f.write(f"ABORT: host swapped out {s[2] - first[2]} MiB; stopping {runs}\n"); f.flush()
            aborted = True
            for d in runs:
                subprocess.run([bc_serve, "stop", "--run-dir", d], timeout=600)
    s = sample()
    f.write(f"end MemAvailable_MiB={s[0]} min_MiB={low} swap_used_MiB={s[1]} swapped_out_MiB={s[2] - first[2]} rc={child.returncode}\n")
sys.exit(86 if aborted else child.returncode)
