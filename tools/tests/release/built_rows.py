"""Read a built plugin's registered rows and their constraints, and say which of them can serve a band of a served graph.

It does NOT model priority or library order: "covers" means a row CAN serve the band, not that the engine picks it. A constraint on a key the geometry
lacks holds only for an EQ (the engine writes that value in)."""
import ctypes
import os
import re
from pathlib import Path

from bigcherry import serving_layouts
from bigcherry.core import paths

SO = os.environ.get("BC_LIBR3D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
RAD_C_EQ, RAD_C_LE, RAD_C_GE, RAD_C_DIV, RAD_C_IN = range(5)
DOMAIN_DEVICE = 0
HELPERS = Path(__file__).parent / "fixtures" / "shipped_helper_selections.json"


class Constraint(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("op", ctypes.c_int), ("ival", ctypes.c_longlong), ("sval", ctypes.c_char_p)]


class Row(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p), ("family", ctypes.c_char_p), ("computes", ctypes.c_char_p), ("shape", ctypes.c_char_p),
                ("dtypes", ctypes.c_char_p), ("domain", ctypes.c_int), ("priority", ctypes.c_int), ("constraints", ctypes.POINTER(Constraint)), ("n_constraints", ctypes.c_int)]


class Param(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("kind", ctypes.c_int), ("ival", ctypes.c_longlong), ("ihi", ctypes.c_longlong),
                ("sval", ctypes.c_char_p), ("dval", ctypes.c_double)]


class OpdDesc(ctypes.Structure):
    """The head of RadOpdDesc (dtype, rank, shape); the tail is room for the rest of the struct."""
    _fields_ = [("dtype", ctypes.c_uint32), ("rank", ctypes.c_uint32), ("shape", ctypes.c_int64 * 6), ("rest", ctypes.c_byte * 256)]


def operand_shape(address, params, operand):
    """(dtype, shape) a built row's opd_shape callback gives for one operand; integers and strings only."""
    packed = (Param * len(params))(*[Param(k.encode(), 2 if isinstance(v, str) else 1, 0 if isinstance(v, str) else v, 0,
                                           v.encode() if isinstance(v, str) else None, 0.0) for k, v in params.items()])
    shape = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)(address)
    out = OpdDesc()
    status = shape(ctypes.addressof(packed), len(params), operand, ctypes.addressof(out))
    assert status == 0, status
    return out.dtype, list(out.shape[:out.rank])


FUSED_B16_SHAPE_PARAMS = {"M": 32, "head_dim": 128, "n_head": 16, "n_head_kv": 2, "block_size": 16, "dtype": "bf16", "kv_dtype": "bf16_i8"}


def holds(c, params):
    key, op, ival, sval = c
    if key not in params:
        return op == RAD_C_EQ
    value = params[key]
    if op == RAD_C_IN:
        return value in sval.split()
    try:
        x = int(value)
    except ValueError:
        return False
    return [x == ival, x <= ival, x >= ival, ival != 0 and x % ival == 0][op]


def geometry_params(text):
    return dict(p.split("=", 1) for p in text.split() if "=" in p)


def helper_w4_selection(rows):
    """The moe_gemm_q row one library gives the remote-MoE helper's W4 selection, per direction, from (name, priority, constraints) in declaration order.
    The helper selects once, at its row capacity (moe_remote_gpu.h select_w4_rows), and launches that row at every row count, small lanes included."""
    shm = (paths.REPO_ROOT / "engines/radiance/components/kernel-shared/mailbox/moe_remote_shm.h").read_text(encoding="utf-8")
    m = re.search(r"constexpr uint32_t kMaxRows = (\d+);", shm).group(1)
    base = f"M={m} group=128 n_expert=512 top_k=10 dtype=w4nl64a8h"   # Flash-Next: 512 experts of width 640, hidden 2560, top-10
    out = {}
    for direction, geometry in (("gu", f"{base} N=1280 K=2560"), ("dn", f"{base} N=2560 K=640")):
        params = geometry_params(geometry)
        admitted = [(priority, -order, name) for order, (name, priority, constraints) in enumerate(rows) if all(holds(c, params) for c in constraints)]
        out[direction] = max(admitted)[2] if admitted else None
    return out


def shipped_configs():
    """{config stem: its kernel list and whether it starts a gfx1100 helper}, read from the packed layouts of layouts/radiance."""
    out = {}
    for path in serving_layouts.packed_files(paths.REPO_ROOT):
        text = path.read_text(encoding="utf-8")
        m = re.search(r"^  kernels: (\S+)", text, re.M)
        helpers = re.search(r"^  helpers:\n((?:    - .*\n)+)", text, re.M)   # not `ranks:`, which lists the engine's own cards in the same form
        out[path.stem] = {"kernels": m.group(1).split(",") if m else [], "gfx1100_helper": bool(helpers) and 'arch: "gfx1100"' in helpers.group(1)}
    return out


def span_ends(band, constraints):
    """The two ends of a band's span to check. An element count only takes values the shape allows, so the ends of a `numel` band are the first and last multiple of the
    row's divisor inside it ('numel <= 8192' starts at 64 for a row that needs numel % 64 == 0, not at 1); a band with no such multiple keeps its ends and fails."""
    lo, hi = band["lo"], band["hi"]
    if band["var"] == "numel":
        for key, op, ival, _ in constraints:
            if key == "numel" and op == RAD_C_DIV and ival and -(-lo // ival) * ival <= hi:
                lo, hi = -(-lo // ival) * ival, hi // ival * ival
    return {lo, hi}


def covering_rows(rows, band):
    out = []
    for name, op, constraints in rows:
        if op != band["op"]:
            continue
        for m in span_ends(band, constraints):
            params = dict(geometry_params(band["geometry"]), **{band["var"]: str(m)})
            if not all(holds(c, params) for c in constraints):
                break
        else:
            out.append(name)
    return out


def load_rows(path):
    lib = ctypes.CDLL(path)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(Row)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    rows = []
    for i in range(lib.rad_kernel_count()):
        r = lib.rad_kernel_at(i)[0]
        if r.domain != DOMAIN_DEVICE:
            continue
        cs = [(r.constraints[j].key.decode(), r.constraints[j].op, r.constraints[j].ival, (r.constraints[j].sval or b"").decode()) for j in range(r.n_constraints)]
        rows.append((r.name.decode(), r.op.decode(), cs))
    return rows
