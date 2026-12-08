#!/usr/bin/env python3
"""Compare the output bytes of libr3d-bc's OWN rows with libr3's rows on the same inputs and real weights, against the expected result per row in
fixtures/libr3d_bc_own_rows_expected.json (bit-equal unless the row records a tolerance and why). Re-run it at a pin bump.

  agent-lease acquire gpu0 --ttl 30m --purpose "own rows compare" -- \\
    python tools/tests/release/own_rows_output_compare.py --build <engine build dir> --home <radiance_home> --models <model root> --out <scratch dir>

A pair must also have been handed identical input bytes (each plugin lays weights out with its own hook). "boundary_rows" are the rows on the other
side of an own row's M threshold, compared the same way; they may have unpaired cases (the two lists sweep different M there), own rows may not.

--build is a finished engine build: a copy of its rad-kbench is compiled into --out with two changes (nothing in the build is written): every case
writes the tested kernel's output bytes, and a case's seed leaves out the band index, which differs when the two library lists split bands
differently. --home must hold kernels/libr3d-bc.so and kernels/libr3.so, and the bytes are compared. For a build that is meant to have no libr3 (it has
left the tree) pass --reference-free: the output bytes of every case are compared with the ones recorded in fixtures/libr3d_bc_own_rows_outputs.json
(case, input hash, output hash), beside case counts, M coverage and rad-kbench's verdict against libref. The record was taken from a libr3d-bc whose
bytes had just been compared with libr3's. A change in bytes, inputs or the case list fails; once the change is understood and intended (a pin bump, a
new kernel), --record writes the record again (--reference-free only; nothing is written when another check fails). Neither covers ops rad-kbench has
no recipe for, had_quant_act_fp8 (the 2026-12-08 scale bug) among them: it checks 0 cases of that op. A missing libr3.so without the flag is an error.
libr3 of an earlier pin can be built from the tag rcs29-libr3-restore.
One gfx1100 card. Exit 0: every own row met its expectation."""
import argparse
import collections
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPECTED = HERE / "fixtures" / "libr3d_bc_own_rows_expected.json"
RECORD = HERE / "fixtures" / "libr3d_bc_own_rows_outputs.json"
ARMS = {"libr3": "libbciqr:libr3:libr3moe:libref", "libr3d-bc": "libbciqr:libr3d-bc:libr3:libr3moe:libref"}
SEED = "rad_case_seed(seed, o.op, (int)b, dom, 0)"
# rad-kbench snapshots INOUT operands only to fuse or to time; the dump needs their initial contents too
SNAPSHOT = "if (want_fuse || (bench && !record_only)) {"
COMPARE = "                    const int64_t n = rad_numel(sh[k].shape);\n                    std::vector<float> a, bref;\n"
DUMP = '''                    if (const char* dd = std::getenv("KB_DUMP")) {
                        static std::map<std::string, int> seen;
                        std::string key = o.op + " " + g.str() + " opd" + std::to_string(k);
                        for (char& ch : key) if (ch == '/' || ch == ' ') ch = '_';
                        key += "#" + std::to_string(seen[key]++);
                        if (FILE* f = std::fopen((std::string(dd) + "/" + key).c_str(), "wb")) { std::fwrite(bufs[k].data(), 1, bufs[k].size(), f); std::fclose(f); }
                        unsigned long long h = 1469598103934665603ull;
                        for (size_t j = 0; j < ref_out[k].size(); ++j) h = (h ^ (unsigned char)ref_out[k].data()[j]) * 1099511628211ull;
                        // every input as THIS kernel was handed it: weights after its own plugin's layout hook
                        unsigned long long hin = 1469598103934665603ull;
                        for (size_t q = 0; q < sh.size(); ++q) {
                            const int role = o.schema->operands[q].role;
                            if (sh[q].absent || role == RAD_OPD_OUT) continue;
                            const auto& in = role == RAD_OPD_INOUT ? inout0[q] : bufs[q];   // bufs holds the RESULT of an INOUT by now
                            for (size_t j = 0; j < in.size(); ++j) hin = (hin ^ (unsigned char)in.data()[j]) * 1099511628211ull;
                            hin = (hin ^ in.size()) * 1099511628211ull;
                        }
                        const std::string type = sh[k].dtype == RAD_BF16 ? "16" : sh[k].dtype == RAD_F32 ? "32" : "o" + std::to_string((int)sh[k].dtype);
                        std::printf("DUMP %s %s/%s %s %llx %llx\\n", key.c_str(), r.row->plugin.c_str(), r.row->info->name,
                                    type.c_str(), h, hin);
                    }
'''


def patched(source: str) -> str:
    for anchor in (SEED, SNAPSHOT, COMPARE):
        if source.count(anchor) != 1:
            raise SystemExit(f"rad_kbench.cpp changed: expected exactly one {anchor.strip()[:70]!r}; update this script")
    first, rest = COMPARE.split("\n", 1)
    return source.replace(SEED, 'rad_case_seed(seed, o.op, std::getenv("KB_DUMP") ? 0 : (int)b, dom, 0)').replace(SNAPSHOT, SNAPSHOT[:-3] + ' || std::getenv("KB_DUMP")) {').replace(COMPARE, first + "\n" + DUMP + rest)


def build_tool(build: Path, out: Path, timeout: float) -> Path:
    commands = subprocess.check_output(["ninja", "-C", str(build), "-t", "commands", "rad-kbench"], text=True, timeout=timeout).splitlines()
    compile_cmd = next(c for c in commands if c.rstrip().endswith("/tools/rad_kbench.cpp"))
    link = next(c for c in commands if " -o bin/rad-kbench " in c)
    args = shlex.split(compile_cmd)
    source = Path(args[-1])
    copy, obj, exe = out / "rad_kbench.cpp", out / "rad_kbench.o", out / "rad-kbench-dump"
    copy.write_text(patched(source.read_text(encoding="utf-8")), encoding="utf-8")
    if Path(args[0]).name == "bc-ccache":
        args = args[1:]
    kept, skip = [], False
    for arg in args[:-1]:
        if skip or arg in ("-MF", "-MT", "-o", "-MD"):
            skip = not skip and arg != "-MD"
            continue
        # a build made from a worktree that has since been removed: the same path under this checkout
        if arg.startswith("-I") and not os.path.isdir(arg[2:]) and "/engines/" in arg:
            arg = f"-I{REPO}/engines/{arg.split('/engines/', 1)[1]}"
        kept.append(arg)
    subprocess.run(kept + [str(copy), f"-I{source.parent}", "-o", str(obj)], cwd=build, check=True, timeout=timeout)
    link = link[link.index(" ", link.index("&&")) + 1:].split(" && :")[0]
    link = re.sub(r" -Xlinker --dependency-file=\S+", "", link).replace("tools/CMakeFiles/rad-kbench.dir/rad_kbench.cpp.o", str(obj))
    subprocess.run("exec " + link.replace(" -o bin/rad-kbench ", f" -o {exe} "), shell=True, cwd=build, check=True, timeout=timeout)
    return exe


def parse(log: str) -> dict:
    """{(case without its running number, reference hash): (plugin/row, dtype, dump file name, input hash)}"""
    return {(key.split("#")[0], ref): (row, bits, key, fed) for key, row, bits, ref, fed in re.findall(r"^DUMP (\S+) (\S+) (\w+) (\w+) (\w+)$", log, re.M)}


def values(data: bytes, bits: str) -> list:
    if bits == "32":
        return list(struct.unpack(f"<{len(data) // 4}f", data))
    if bits == "16":
        return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in struct.unpack(f"<{len(data) // 2}H", data)]
    raise SystemExit("a tolerance is recorded for an output that is neither f32 nor bf16")


def distance(a: list, b: list) -> tuple:
    """(relative L2 of the difference, largest difference over the largest reference magnitude); infinite where only one side is finite."""
    inf = float("inf")
    pairs = []
    for x, y in zip(a, b):
        if x - x == 0 and y - y == 0:
            pairs.append((x, y))
        elif not (x == y or (x != x and y != y)):
            return inf, inf
    diff = sum((x - y) ** 2 for x, y in pairs) ** 0.5
    norm = sum(x * x for x, _ in pairs) ** 0.5
    peak = max((abs(x) for x, _ in pairs), default=0.0)
    worst = max((abs(x - y) for x, y in pairs), default=0.0)
    return (diff / norm if norm else (inf if diff else 0.0)), (worst / peak if peak else (inf if worst else 0.0))


def checked_cases(log: str) -> int:
    """rad-kbench exits 0 when it had nothing to check (no recipe for an op, every op resolved to libref)."""
    found = re.search(r"^(\d+) checked, ", log, re.M)
    return int(found.group(1)) if found else 0


def against_record(recorded: dict, found: dict) -> list:
    """The failures: both arguments are {container: {row: {"case inputhash": output sha256}}}."""
    bad = []
    for tag in sorted(set(recorded) | set(found)):
        for row in sorted(set(recorded.get(tag, {})) | set(found.get(tag, {}))):
            want, got = recorded.get(tag, {}).get(row, {}), found.get(tag, {}).get(row, {})
            changed = sorted(k for k in set(want) & set(got) if want[k] != got[k])
            missing, new = sorted(set(want) - set(got)), sorted(set(got) - set(want))
            if changed:
                bad.append(f"{tag} {row}: {len(changed)} of {len(want)} cases give other output bytes than recorded, e.g. {changed[0]}")
            if missing or new:
                bad.append(f"{tag} {row}: {len(missing)} recorded cases did not run and {len(new)} ran that are not recorded (case list or input bytes changed), "
                           f"e.g. {(missing or new)[0]}")
    return bad


def judge(expected: dict, results: dict, reference: bool = True) -> list:
    """The failures: results is {row: {"pairs": n, "unpaired": n, "against": set, "differ": n, "other_input": n, "other_shape": n, "M": set, "rel_l2": x, "max_over_peak": y}}."""
    bad = []
    for row, want in expected.items():
        got = results.get(row)
        if not got or got["pairs"] < want["min_pairs"]:
            bad.append(f"{row}: {got['pairs'] if got else 0} {'paired ' if reference else ''}cases, expected at least {want['min_pairs']}")
            continue
        if set(want.get("need_M", ())) - got["M"]:
            bad.append(f"{row}: no case at M = {sorted(set(want['need_M']) - got['M'])}")
        if not reference:
            continue
        if got["other_shape"]:
            bad.append(f"{row}: {got['other_shape']} cases differ from libr3's in output dtype or length")
        if got["unpaired"] and not want.get("allow_unpaired"):
            bad.append(f"{row}: {got['unpaired']} cases had no libr3 case with the same inputs")
        if got["other_input"]:
            bad.append(f"{row}: {got['other_input']} cases were handed different input bytes than libr3's row (a layout hook differs), so the outputs do not compare the kernels alone")
        if got["against"] != {want["against"]}:
            bad.append(f"{row}: compared with {sorted(got['against'])}, expected libr3's {want['against']}")
        tol = want.get("tolerance")
        if got["differ"] and not tol:
            bad.append(f"{row}: {got['differ']} of {got['pairs']} cases are not bit-equal")
        if tol and (got["rel_l2"] > tol["rel_l2"] or got["max_over_peak"] > tol["max_over_peak"]):
            bad.append(f"{row}: rel_l2 {got['rel_l2']:.3g} (allowed {tol['rel_l2']:.3g}), max/peak {got['max_over_peak']:.3g} (allowed {tol['max_over_peak']:.3g})")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--build", "--home", "--out"):
        ap.add_argument(name, required=True, type=Path)
    ap.add_argument("--models", type=Path, help="model root (default: $BC_MODEL_ROOT)")
    ap.add_argument("--reference-free", action="store_true",
                    help="no libr3 to compare with (it has left the tree): judge case counts, M coverage and rad-kbench's verdict against libref")
    ap.add_argument("--record", action="store_true", help="write the outputs as the new record (with --reference-free)")
    ap.add_argument("--timeout", type=float, help="seconds per subprocess (default: what the engine's acceptance declarations allow)")
    a = ap.parse_args()
    if a.record and not a.reference_free:
        ap.error("--record goes with --reference-free: the record is of the library list the check runs")
    if not a.reference_free and not (a.home / "kernels" / "libr3.so").is_file():
        ap.error(f"no {a.home / 'kernels' / 'libr3.so'} to compare with; pass --reference-free only if this build is meant to have none")
    sys.path.insert(0, str(REPO / "tools"))
    from bigcherry.campaign import acceptance
    from bigcherry.core import engines
    timeout = a.timeout or acceptance.hardware_check_timeout(REPO, engines.load(REPO, engines.RADIANCE))
    if a.models is None:
        if not os.environ.get("BC_MODEL_ROOT"):
            ap.error("give --models or set BC_MODEL_ROOT")
        a.models = Path(os.environ["BC_MODEL_ROOT"])
    spec = json.loads(EXPECTED.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    tool = build_tool(a.build.resolve(), a.out.resolve(), timeout)
    results = collections.defaultdict(lambda: {"pairs": 0, "unpaired": 0, "against": set(), "differ": 0, "other_input": 0, "other_shape": 0, "M": set(), "rel_l2": 0.0, "max_over_peak": 0.0})
    checked = {**spec["rows"], **spec["boundary_rows"]}
    reference = not a.reference_free
    arms = {n: libs for n, libs in ARMS.items() if reference or n == "libr3d-bc"}
    if not reference:
        arms["libr3d-bc"] = arms["libr3d-bc"].replace(":libr3:", ":")
    found: dict = {}
    for tag, c in spec["containers"].items():
        cases, dirs = {}, {}
        for arm, libs in arms.items():
            dirs[arm] = a.out.resolve() / tag / arm
            dirs[arm].mkdir(parents=True, exist_ok=True)
            for old in dirs[arm].iterdir():
                old.unlink()
            cmd = [str(tool), "-m", str(a.models / c["model"]), "--home", str(a.home), "--cache-dir", str(a.out.resolve() / "cache"), "--kernels", libs,
                   "--kv-cache-dtype", c["kv"], "--num-speculative-tokens", "0", *c["extra"], *[x for op in c["ops"] for x in ("--op", op)]]
            r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "KB_DUMP": str(dirs[arm])}, timeout=timeout)
            (a.out / tag / f"{arm}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
            if r.returncode:
                raise SystemExit(f"rad-kbench failed on {tag} with {libs}: see {a.out / tag / (arm + '.log')}")
            cases[arm] = parse(r.stdout)
            if not checked_cases(r.stdout):
                raise SystemExit(f"rad-kbench checked nothing on {tag} with {libs}: see {a.out / tag / (arm + '.log')}")
        for key, (row, bits, name, fed) in cases["libr3d-bc"].items():
            own = row.split("/")[1]
            if own not in checked:
                continue
            got = results[own]
            if not reference:
                got["pairs"] += 1
                got["M"] |= {int(m) for m in re.findall(r"_M=(\d+)", key[0])}
                found.setdefault(tag, {}).setdefault(own, {})[f"{key[0]} {fed}"] = hashlib.sha256((dirs["libr3d-bc"] / name).read_bytes()).hexdigest()[:32]
                continue
            if key not in cases["libr3"]:
                got["unpaired"] += 1
                continue
            ref_row, ref_bits, ref_name, ref_fed = cases["libr3"][key]
            got["pairs"] += 1
            got["other_input"] += fed != ref_fed
            got["M"] |= {int(m) for m in re.findall(r"_M=(\d+)", key[0])}
            got["against"].add(ref_row.split("/")[1])
            x, y = (dirs["libr3"] / ref_name).read_bytes(), (dirs["libr3d-bc"] / name).read_bytes()
            if ref_bits != bits or len(x) != len(y):
                got["other_shape"] += 1
            elif x != y:
                got["differ"] += 1
                if checked[own].get("tolerance"):
                    l2, peak = distance(values(x, bits), values(y, bits))
                    got["rel_l2"], got["max_over_peak"] = max(got["rel_l2"], l2), max(got["max_over_peak"], peak)
    for row, got in sorted(results.items()):
        if not reference:
            print(f"{row}: {got['pairs']} cases against libref")
            continue
        print(f"{row}: {got['pairs']} pairs, {got['differ']} not bit-equal, {got['other_input']} with other input bytes, rel_l2 {got['rel_l2']:.3g}, max/peak {got['max_over_peak']:.3g}")
    bad = judge(checked, results, reference)
    if not reference:
        if a.record and not bad:
            RECORD.write_text(json.dumps(found, indent=0, sort_keys=True) + "\n", encoding="utf-8")
            print(f"recorded {sum(len(c) for rows in found.values() for c in rows.values())} case outputs in {RECORD.name}")
        elif not a.record:
            bad += against_record(json.loads(RECORD.read_text(encoding="utf-8")), found)
        print("REFERENCE-FREE: no libr3 ran. Outputs are held to the recorded bytes, and the own rows' ops to libref within rad-kbench's tolerances; that covers ONLY those ops")
    print("\n".join(bad) if bad else "every own row met its expectation")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
