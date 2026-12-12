#!/usr/bin/env python3
"""Numeric check of the had_quant_act_fp8 rows against a host oracle (RUM46). rad-kbench has no recipe for this op, so own_rows_output_compare checks 0 cases of it and a
wrong quantiser scale passes there (the 2026-12-08 scale bug), and libref has no had_quant_act_fp8 to be its oracle either. This check launches the row of a built plugin
on a card with made-up operands and compares the E4M3 codes and the f32 group scales with a host oracle written here, independently of the kernel: the bf16 input,
an unnormalised Walsh-Hadamard transform of each group in float32 (butterfly stages by ascending stride), scale amax/448 (1 for a zero group) as float32 times the
float32 reciprocal of 448, codes the correctly rounded E4M3 (round to nearest even, saturating at 448) of the value times the reciprocal of the scale. A zero code
compares equal whatever its sign.

  agent-lease acquire gpu0 --ttl 20m --purpose "had_quant numeric" -- \\
    python tools/tests/release/had_quant_fp8_numeric.py --plugin <radiance_home>/kernels/libr3d-bc.so [--row NAME] [--mutate-scale]

--mutate-scale multiplies the plugin's scales by 1.01 before the comparison: it must be caught (exit 0 then means the mutant was caught, 1 that it was missed).
Without it, exit 0 means every case matched the oracle exactly. Inputs: Gaussian rows at several magnitudes, an all-zero row, one outlier per group, tiny values, ties at the
group maximum, alternating signs at the maximum, over the shapes below (groups of 128; the quantiser's rotation is the group). The row is named by --row
(default had_quant_act_fp8_bc). Needs numpy, the HIP runtime library and one card of the plugin's architecture."""
import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

RAD_F32, RAD_BF16, RAD_F8E4M3 = 1, 3, 4
RAD_P_INT, RAD_P_STR = 1, 2
SHAPES = [(1, 128, 128), (8, 128, 128), (8, 256, 128), (33, 5120, 128), (130, 384, 128), (64, 4096, 128)]


class Constraint(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("op", ctypes.c_int), ("ival", ctypes.c_longlong), ("sval", ctypes.c_char_p)]


class Row(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p), ("family", ctypes.c_char_p), ("computes", ctypes.c_char_p),
                ("shape", ctypes.c_char_p), ("dtypes", ctypes.c_char_p), ("domain", ctypes.c_int), ("priority", ctypes.c_int),
                ("constraints", ctypes.POINTER(Constraint)), ("n_constraints", ctypes.c_int), ("tunables", ctypes.c_void_p), ("n_tunables", ctypes.c_int),
                ("tune_valid", ctypes.c_void_p), ("init", ctypes.c_void_p), ("fini", ctypes.c_void_p), ("launch", ctypes.c_void_p),
                ("scratch", ctypes.c_void_p), ("layout", ctypes.c_void_p), ("relayout", ctypes.c_void_p), ("opd_shape", ctypes.c_void_p),
                ("unrelayout", ctypes.c_void_p), ("replaces", ctypes.c_void_p), ("capabilities", ctypes.c_uint64)]


class Tensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("dtype", ctypes.c_uint32), ("rank", ctypes.c_uint32), ("shape", ctypes.c_int64 * 6), ("stride", ctypes.c_int64 * 6)]


class Param(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("kind", ctypes.c_int), ("ival", ctypes.c_longlong), ("ihi", ctypes.c_longlong), ("sval", ctypes.c_char_p), ("dval", ctypes.c_double)]


class Args(ctypes.Structure):
    _fields_ = [("t", ctypes.POINTER(Tensor)), ("n_t", ctypes.c_int), ("p", ctypes.POINTER(Param)), ("n_p", ctypes.c_int), ("scratch", ctypes.c_void_p),
                ("scratch_bytes", ctypes.c_int64), ("instance", ctypes.c_void_p), ("rank", ctypes.c_int), ("world_size", ctypes.c_int),
                ("kv_used_max_h", ctypes.c_int32), ("wgp_count", ctypes.c_int32)]


def bf16_bits(x):
    """float32 -> bf16 bits, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def make_input(m, n, group, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, n)).astype(np.float32) * np.float32(rng.choice([1e-3, 1.0, 40.0]))
    ng = n // group
    for r in range(m):
        k = r % 8
        for g in range(ng):
            sl = slice(g * group, (g + 1) * group)
            if k == 1:
                x[r, sl] = 0.0                                              # all-zero group: scale 1 by the quantiser's rule
            elif k == 2:
                x[r, g * group + int(rng.integers(group))] = 3.0e4          # one outlier lifts the whole group's scale
            elif k == 3:
                x[r, sl] *= 1e-30                                           # tiny values
            elif k == 4:
                x[r, sl] = 5.5                                              # every element a tie at the maximum
            elif k == 5:
                x[r, sl] = np.where(np.arange(group) % 2 == 0, 7.0, -7.0)   # alternating signs at the maximum
    return bf16_bits(x)


def _e4m3_table():
    """The 127 finite non-negative E4M3 (OCP, no infinities) values by code 0..126."""
    vals = []
    for code in range(127):
        e, m = code >> 3, code & 7
        vals.append(m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
    return np.array(vals, np.float64)


E4M3 = _e4m3_table()


def e4m3_codes(v):
    """float32 -> E4M3 codes, round to nearest even, saturating at 448 (codes 0x7E / 0xFE); the sign bit follows the input's."""
    a = np.minimum(np.abs(v.astype(np.float64)), 448.0)
    mid = (E4M3[:-1] + E4M3[1:]) / 2.0
    idx = np.searchsorted(mid, a, side="left")            # the first code whose upper midpoint is >= a
    tie = np.isin(a, mid)
    idx = np.where(tie & (idx % 2 == 1), idx + 1, idx)    # a tie goes to the even code
    idx = np.minimum(idx, 126)
    return (idx.astype(np.uint8) | (np.signbit(v).astype(np.uint8) << 7))


def fwht(x):
    """Unnormalised Walsh-Hadamard transform along the last axis in float32, stages by ascending stride."""
    x = x.astype(np.float32).copy()
    n, h = x.shape[-1], 1
    while h < n:
        y = x.reshape(x.shape[:-1] + (n // (2 * h), 2, h))
        a, b = y[..., 0, :].copy(), y[..., 1, :].copy()
        y[..., 0, :], y[..., 1, :] = a + b, a - b
        x = y.reshape(x.shape)
        h *= 2
    return x


def oracle(x_bits, m, n, group):
    """The had_quant_act_fp8 answer on bf16 input bits [m, n]: (codes uint8 [m, n], scales float32 [m, n // group])."""
    v = (x_bits.astype(np.uint32) << 16).view(np.float32).reshape(m, n // group, group)
    r = fwht(v)
    amax = np.abs(r).max(axis=-1)
    sc = np.where(amax > 0, amax * np.float32(1.0 / 448.0), np.float32(1.0)).astype(np.float32)
    inv = (np.float32(1.0) / sc).astype(np.float32)
    q = np.clip(r * inv[..., None], np.float32(-448.0), np.float32(448.0)).astype(np.float32)
    return e4m3_codes(q).reshape(m, n), sc


def load_row(path, name):
    lib = ctypes.CDLL(path)
    lib.rad_kernel_at.restype = ctypes.POINTER(Row)
    for i in range(lib.rad_kernel_count()):
        row = lib.rad_kernel_at(i)[0]
        if row.name.decode() == name:
            return lib, row
    raise SystemExit(f"{path}: no row {name}")


def launch(row, x_bits, m, n, group, hip=None):
    """Run a row on made-up operands: device buffers when hip is given, host otherwise. Returns (codes uint8 [m,n], scales float32 [m, n//group])."""
    ng = n // group
    xb, qb, sb = x_bits.nbytes, m * n, m * ng * 4
    if hip:
        ptrs = [ctypes.c_void_p() for _ in range(3)]
        for p, nb in zip(ptrs, (xb, qb, sb)):
            assert hip.hipMalloc(ctypes.byref(p), ctypes.c_size_t(nb)) == 0
        assert hip.hipMemcpy(ptrs[0], x_bits.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(xb), 1) == 0
        addr = [p.value for p in ptrs]
        hip.hipMemset(ptrs[1], 0, ctypes.c_size_t(qb)); hip.hipMemset(ptrs[2], 0, ctypes.c_size_t(sb))
    else:
        q, s = np.zeros((m, n), np.uint8), np.zeros((m, ng), np.float32)
        keep = (x_bits, q, s)
        addr = [a.ctypes.data for a in keep]
    ts = (Tensor * 3)()
    for t, a, dt, shp in zip(ts, addr, (RAD_BF16, RAD_F8E4M3, RAD_F32), ((m, n), (m, n), (m, ng))):
        t.data, t.dtype, t.rank = a, dt, 2
        t.shape[0], t.shape[1] = shp
        t.stride[0], t.stride[1] = shp[1], 1
    ps = (Param * 4)(Param(b"M", RAD_P_INT, m), Param(b"n", RAD_P_INT, n), Param(b"group", RAD_P_INT, group), Param(b"dtype", RAD_P_STR, 0, 0, b"bf16"))
    args = Args(ts, 3, ps, 4, None, 0, None, 0, 1, -1, 0)
    fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(Args), ctypes.c_void_p)(row.launch)
    rc = fn(ctypes.byref(args), None)
    if hip:
        hip.hipDeviceSynchronize()
        q, s = np.zeros((m, n), np.uint8), np.zeros((m, ng), np.float32)
        hip.hipMemcpy(q.ctypes.data_as(ctypes.c_void_p), ptrs[1], ctypes.c_size_t(qb), 2)
        hip.hipMemcpy(s.ctypes.data_as(ctypes.c_void_p), ptrs[2], ctypes.c_size_t(sb), 2)
        for p in ptrs:
            hip.hipFree(p)
    return rc, q, s


def compare(plugin_out, ref_out):
    """Number of mismatched codes and scales, bit for bit (NaN-safe)."""
    (_, pq, ps), (_, rq, rs) = plugin_out, ref_out
    return int(np.count_nonzero((pq != rq) & ~(((pq & 0x7F) == 0) & ((rq & 0x7F) == 0)))), int(np.count_nonzero(ps.view(np.uint32) != rs.view(np.uint32)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plugin", type=Path, help="the plugin under test (default: HOME/kernels/libr3d-bc.so)")
    ap.add_argument("--home", type=Path, help="a radiance_home (the hardware-check runner passes it)")
    ap.add_argument("--build", type=Path, help="accepted for the hardware-check runner; unused")
    ap.add_argument("--out", type=Path, help="a directory for result.json (the hardware-check runner passes it)")
    ap.add_argument("--row", default="had_quant_act_fp8_bc")
    ap.add_argument("--mutate-scale", action="store_true")
    a = ap.parse_args()
    plugin = a.plugin or (a.home / "kernels" / "libr3d-bc.so" if a.home else None)
    if not plugin:
        ap.error("name --home or --plugin")
    hip = ctypes.CDLL("libamdhip64.so")
    _plib, prow = load_row(str(plugin), a.row)
    bad = 0
    for i, (m, n, g) in enumerate(SHAPES):
        x = make_input(m, n, g, 100 + i)
        po = launch(prow, x, m, n, g, hip)
        ro = (0, *oracle(x, m, n, g))
        if po[0] != 0 or ro[0] != 0:
            print(f"M={m} n={n} g={g}: launch status {po[0]}"); bad += 1; continue
        if a.mutate_scale:
            po = (po[0], po[1], (po[2] * np.float32(1.01)).astype(np.float32))
        cq, cs = compare(po, ro)
        print(f"M={m} n={n} g={g}: code mismatches {cq}/{m * n}, scale mismatches {cs}/{m * (n // g)}")
        bad += (cq > 0) + (cs > 0)
    if a.mutate_scale:
        print("MUTANT CAUGHT" if bad else "MUTANT MISSED")
        return 0 if bad else 1
    print("PASS" if not bad else f"FAIL: {bad} case(s)")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "result.json").write_text(json.dumps({"plugin": str(plugin), "row": a.row, "cases": len(SHAPES), "failed": bad}) + "\n", encoding="utf-8")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
