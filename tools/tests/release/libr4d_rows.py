"""Shared helpers of the tests that pin a libr3d-bc row table to libr4d's own row descriptors (r4d_rows.cpp).

A row is compared as a whole: every field of RadKernelInfo (the 22 initialiser positions the ABI defines, with the tunables, hooks and trailing
fields), the constraint list element by element with its count, and every string with its inner whitespace intact. libr4d's rows are written with
the ROW_DEV_NOTUNE macro (kernelcommon/rad_row_macros.h), expanded here by position; the owned rows are plain brace initialisers.
"""
import atexit
import difflib
import functools
import tempfile
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from bigcherry.source.pinned_tree import pinned_tree


def set_source(path: str) -> None:
    """Select a supplied composed source for the standalone fixture refresh."""
    os.environ["BC_RADIANCE_SRC"] = path


def source() -> Path:
    explicit = os.environ.get("BC_RADIANCE_SRC")
    return Path(explicit) if explicit else _production(pinned_tree("radiance"))


@functools.cache
def _production(pin: Path) -> Path:
    """Component rows include the production patches. Compose once per commit in private scratch."""
    from bigcherry.patch.compose_check import materialize_tree, production_ids

    folder = tempfile.TemporaryDirectory(prefix="release-rows-")
    atexit.register(folder.cleanup)
    root = Path(folder.name)
    materialize_tree("radiance", production_ids("radiance", "radiance"), root)
    return root


def rows_file() -> Path:
    return source() / "libr4d" / "r4d_rows.cpp"


FIELDS = ["name", "op", "family", "computes", "shape", "dtypes", "domain", "priority", "constraints", "n_constraints", "tunables", "n_tunables",
          "tune_valid", "init", "fini", "launch", "scratch", "layout", "relayout", "opd_shape", "unrelayout", "replaces", "capabilities"]


def _strip_comments(text):
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif text.startswith("//", i):
            i = text.index("\n", i)
        elif text.startswith("/*", i):
            i = text.index("*/", i) + 2
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def split_top(text):
    """Split `text` at its top-level commas (outside strings, parentheses, braces)."""
    parts, depth, cur, i, n = [], 0, [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            cur.append(text[i:j + 1])
            i = j + 1
            continue
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    tail = "".join(cur)
    if tail.strip():
        parts.append(tail)
    return [p.strip() for p in parts]


def _balanced(text, start):
    """The text between the bracket at text[start] and its match, and the index after the match."""
    open_c = text[start]
    close_c = {"(": ")", "{": "}"}[open_c]
    depth, i = 0, start
    while True:
        c = text[i]
        if c == '"':
            i += 1
            while text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1


def _literal(tok, consts):
    """A C string expression (adjacent literals, or a named constant) as its text; any other token as itself, whitespace squeezed to one space."""
    tok = tok.strip()
    if tok in consts:
        return consts[tok]
    if tok.startswith('"'):
        pieces = re.findall(r'"((?:[^"\\]|\\.)*)"', tok)
        assert re.fullmatch(r'(?:\s*"(?:[^"\\]|\\.)*")+\s*', tok), tok
        return "".join(pieces)
    return re.sub(r"\s+", " ", tok)


def _consts(src):
    return {m.group(1): _literal(m.group(2), {}) for m in re.finditer(r"constexpr const char\* (\w+) =\s*((?:\"(?:[^\"\\]|\\.)*\"\s*)+);", src)}


def _constraints(src, array, macro_prefix, strip):
    m = re.search(r"const RadConstraint " + array + r"\[\]\s*=\s*\{", src)
    assert m, array
    body, _ = _balanced(src, m.end() - 1)
    out = []
    for el in split_top(body):
        mm = re.match(r"(?:" + re.escape(macro_prefix) + r")(\w+)\((.*)\)\Z", el.strip(), re.S)
        assert mm, el
        kind, args = mm.group(1), split_top(mm.group(2))
        out.append([kind] + [_literal(a, {}) for a in args])
    return out


def _desc(fields, src, array_prefix, strip):
    """fields: the 23 initialiser values in FIELDS order (constraints still the array name)."""
    d = dict(zip(FIELDS, fields))
    d["constraints"] = _constraints(src, d["constraints"], *array_prefix)
    d["n_constraints"] = len(d["constraints"])
    return d


def extract_r4d(src, rows):
    """{row name: descriptor} of libr4d's ROW_DEV_NOTUNE rows, read from r4d_rows.cpp text."""
    text = _strip_comments(src)
    consts = _consts(text)
    out = {}
    for name in rows:
        body = None
        for m in re.finditer(r"ROW_DEV_NOTUNE\(", text):
            cand, _ = _balanced(text, m.end() - 1)
            if split_top(cand)[0] == '"' + name + '"':
                body = cand
                break
        assert body is not None, name
        a = split_top(body)
        # ROW_DEV_NOTUNE may omit the final unrelayout member: the ABI
        # aggregate zero-initializes it (e.g. moe_gemm_i8a8).
        assert len(a) in (13, 14), (name, len(a))
        if len(a) == 13:
            a.append("nullptr")
        nm, op, fam, comp, shp, dt, prio, cons = a[:8]
        launch, scratch, layout, relayout, opd, unrelayout = a[8:]
        v = [_literal(x, consts) for x in (nm, op, fam, comp, shp, dt)] + ["RAD_DOMAIN_DEVICE", prio, cons, None, "nullptr", "0", "nullptr", "nullptr", "nullptr",
                                                                         launch, scratch, layout, relayout, opd, unrelayout, "nullptr", "0"]
        out[name] = _desc(v, text, ("C_", True), True)
    return out


def extract_owned(src, table="kRows"):
    """[descriptor] of the owned `const RadKernelInfo <table>[] = { {...}, ... };`."""
    text = _strip_comments(src)
    consts = _consts(text)
    m = re.search(r"const RadKernelInfo " + table + r"\[\]\s*=\s*\{", text)
    assert m, table
    body, _ = _balanced(text, m.end() - 1)
    rows = []
    for el in split_top(body):
        assert el.startswith("{") and el.endswith("}"), el[:40]
        a = split_top(el[1:-1])
        assert len(a) == 23, len(a)
        v = [_literal(x, consts) for x in a[:6]] + [_literal(x, {}) for x in a[6:]]
        n_expr = v[9]
        assert re.fullmatch(r"\(int\)\(sizeof\((\w+)\) / sizeof\(\1\[0\]\)\)", n_expr), n_expr
        rows.append(_desc(v, text, ("RAD_C", False), False))
    return rows


def extract(src, rows):
    """What an owned table must reproduce: the descriptors, libr4d's stateful prefixes and chained names."""
    text = _strip_comments(src)
    stateful = re.search(r"kStateful\[\] = \{(.*?)\};", text, re.S).group(1)
    chained = re.search(r"kChained\[\] = \{(.*?)\};", text, re.S).group(1)
    return {
        "rows": extract_r4d(src, rows),
        "stateful_prefixes": re.findall(r'"([a-z0-9_]+)"', stateful),
        "chained": [n for n in rows if f'"{n}"' in chained],
    }


def compare(case, owned_src, fx, row_map, overrides=None):
    """Assert on unittest case `case` that the owned rows equal the fixture's descriptors in every field; row_map: owned name -> libr4d name.
    The owned name is libr4d's name with the `_bc` suffix and nothing else differs, except the fields `overrides` ({owned name: {field: value}}) names:
    what an owned row deliberately does otherwise (a stored form of its own), each stated here so a drift in any other field still fails."""
    owned = {d["name"]: d for d in extract_owned(owned_src)}
    case.assertEqual(sorted(owned), sorted(row_map))
    for bc, r4d in row_map.items():
        want = dict(fx["rows"][r4d])
        got = dict(owned[bc])
        case.assertEqual(got.pop("name"), bc)
        case.assertEqual(want.pop("name"), r4d)
        case.assertEqual(bc, r4d + "_bc")
        want.update((overrides or {}).get(bc, {}))
        for f in FIELDS[1:]:
            case.assertEqual(got[f], want[f], f"{bc}: field {f}")


def drift_failure(want, have, refresh_cmd):
    diff = "\n".join(difflib.unified_diff(json.dumps(want, indent=1).splitlines(), json.dumps(have, indent=1).splitlines(),
                                         "fixture", "pinned libr4d", lineterm=""))
    return f"libr4d's row descriptors changed: refresh the fixture from the new pin ({refresh_cmd}) and update the owned table to match.\n{diff}"


MUTATIONS = {
    "operation name": ('"moe_gemm_q", "moe",', '"moe_gemm_x", "moe",'),
    "priority": ("R4D_PRIO_ONLY, kMoe", "R4D_PRIO_NORMAL, kMoe"),
    "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
    "constraint count": ("RAD_CGE(\"top_k\", 1), ", ""),
    "constraint value": ("RAD_CGE(\"top_k\", 1)", "RAD_CGE(\"top_k\", 2)"),
    "string inner whitespace": ("128 256", "128256"),
    "launch callback": ("r4d_rad_moe_gemm_", "r4d_rad_moe_gemx_"),
    "trailing capabilities": ("nullptr, 0},", "nullptr, 1},"),
}


# ----------------------------------------------------------------------------------------------------------------------------------------
# The preprocessed form: a row table written with libr4d's macro DSL (ROW_DEV_NOTUNE, ROW(), NOTUNE, C_EQ, D_0 ...) or brace initialisers, and the
# owned table, are both run through the host preprocessor, so every macro is expanded identically on both sides and each row is a plain 23-field
# initialiser. Strings keep their inner whitespace; the constraint array of a row is read element by element.




def host_cxx():
    """The host C++ compiler: BC_HOST_CXX (the component test sets it to CMake's compiler), else the first of c++, g++, clang++ on PATH."""
    return os.environ.get("BC_HOST_CXX") or next((c for c in ("c++", "g++", "clang++") if shutil.which(c)), "c++")


def preprocess(path, include_dirs):
    cmd = [host_cxx(), "-E", "-P", "-std=c++17", "-D__HIP_PLATFORM_AMD__", *[f"-I{d}" for d in include_dirs], str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    return r.stdout


def _norm(tok):
    tok = tok.strip()
    while tok.startswith("(") and tok.endswith(")") and _balanced(tok, 0)[1] == len(tok):
        tok = tok[1:-1].strip()
    if tok.startswith('"'):
        return "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', tok))
    tok = re.sub(r"\(long long\)\s*", "", tok)
    tok = re.sub(r"\s+", " ", tok)
    while tok.startswith("(") and tok.endswith(")") and _balanced(tok, 0)[1] == len(tok):
        tok = tok[1:-1].strip()
    return "0" if tok == "nullptr" else tok


def _pp_constraints(text, name):
    m = re.search(r"const RadConstraint " + re.escape(name) + r"\[\]\s*=\s*\{", text)
    assert m, name
    body, _ = _balanced(text, m.end() - 1)
    out = []
    for el in split_top(body):
        assert el.startswith("{"), el
        out.append([_norm(x) for x in split_top(el[1:-1])])
    return out


def pp_rows(text, array, only=None):
    """{row name: descriptor} of `RadKernelInfo <array>[]` in preprocessed text. A descriptor has the 23 fields of FIELDS, with the constraint array
    read out and n_constraints its length; `only` restricts to a set of names."""
    m = re.search(r"const RadKernelInfo " + re.escape(array) + r"\[\]\s*=\s*\{", text)
    assert m, array
    body, _ = _balanced(text, m.end() - 1)
    out = {}
    for el in split_top(body):
        if not el.startswith("{"):
            continue
        a = [_norm(x) for x in split_top(el[1:-1])]
        a += ["0"] * (23 - len(a))
        assert len(a) == 23, (a[0], len(a))
        d = dict(zip(FIELDS, a))
        if only is not None and d["name"] not in only:
            continue
        arr = d["constraints"]
        d["constraints"] = [] if arr == "0" else _pp_constraints(text, arr)   # a row with no constraint array
        # The declared count is kept apart from the array length: a sizeof(array)/sizeof(array[0]) form is the length by construction, a literal is
        # whatever it says, and anything else is left as text so a comparison fails. d["count_matches_array"] records declared == actual.
        decl = re.sub(r"[\s()]", "", d["n_constraints"])
        name = re.sub(r"[\s()]", "", arr)
        m1 = re.fullmatch(r"intsizeof(\w+)/sizeof(\w+)\[0\]", decl)
        m2 = re.fullmatch(r"(?:int)?(\d+)", decl)
        if m1 and m1.group(1) == name and m1.group(2) == name:
            declared = len(d["constraints"])
        elif m2:
            declared = int(m2.group(1))
        else:
            declared = decl
        d["count_matches_array"] = declared == len(d["constraints"])
        d["n_constraints"] = str(declared)
        out[d["name"]] = d
    return out


def r4d_include_dirs(src_root):
    return [src_root / "abi", src_root / "libr4d", src_root / "kernelcommon", src_root]


def pp_extract_r4d(src_root, names):
    rows = pp_rows(preprocess(Path(src_root) / "libr4d" / "r4d_rows.cpp", r4d_include_dirs(Path(src_root))), "kKernels", set(names))
    assert set(rows) == set(names), set(names) - set(rows)
    return {n: rows[n] for n in names}


def reserve_gqa8_verify_rows(row):
    """Glimmer routes 9-16 positions to qrow under attn_paged, including windowed layers."""
    limit = next(c for c in row["constraints"] if c[0] == "q_len")
    if limit != ["q_len", "RAD_C_LE", "16", "0"] or "q_len*gqa <= 128" not in row["shape"]:
        raise AssertionError("review the upstream GQA8 decode range against the qrow lower bound")
    limit[2] = "8"
    row["shape"] = row["shape"].replace("q_len*gqa <= 128", "q_len*gqa <= 64")


def pp_compare(case, owned_rows, want, row_map):
    """owned_rows: pp_rows of the owned table; want: {libr4d name: descriptor}; row_map: owned name -> libr4d name."""
    case.assertEqual(sorted(owned_rows), sorted(row_map))
    for bc, r4d in row_map.items():
        got, exp = dict(owned_rows[bc]), dict(want[r4d])
        case.assertEqual(got.pop("name"), bc)
        exp.pop("name")
        case.assertTrue(got.get("count_matches_array"), f"{bc}: the declared constraint count differs from its array's length")
        case.assertTrue(exp.get("count_matches_array", True), f"{r4d}: the declared constraint count differs from its array's length")
        for f in FIELDS[1:]:
            case.assertEqual(got[f], exp[f], f"{bc}: field {f}")


def lists(src, rows):
    """libr4d's concurrent rule (stateful name prefixes) and which of `rows` its chain list names, from r4d_rows.cpp text."""
    text = _strip_comments(src)
    stateful = re.search(r"kStateful\[\] = \{(.*?)\};", text, re.S).group(1)
    chained = re.search(r"kChained\[\] = \{(.*?)\};", text, re.S).group(1)
    bc = bc_chained_names()
    return {"stateful_prefixes": re.findall(r'"([a-z0-9_]+)"', stateful), "chained": [n for n in rows if f'"{n}"' in chained or n in bc]}


_BC_CHAIN_CACHE = {}


def parse_bc_chain(text, expected=True):
    """The names of the `kBcChained[] = { ... };` array in preprocessed text. Each comma-separated entry must be EXACTLY one or more adjacent string literals, which C joins
    ("attn_decode_" "h256_gqa12" "_fp8kv" is one name); anything else in an entry (an identifier, a conditional, a call, a concatenation operator) is refused rather than guessed
    at. An absent array is an error when `expected` (the patched source carries bc_kv_rows.h), an empty set otherwise."""
    m = re.search(r"kBcChained\[\]\s*=\s*\{", text)
    if not m:
        assert not expected, "kBcChained[] is absent from the preprocessed source although the BigCherry KV registry is present"
        return set()
    body, _ = _balanced(text, m.end() - 1)
    names = set()
    # split on commas outside literals
    entries, cur, i, inlit = [], "", 0, False
    while i < len(body):
        c = body[i]
        if inlit:
            cur += c
            if c == "\\":
                cur += body[i + 1]
                i += 1
            elif c == '"':
                inlit = False
        elif c == '"':
            inlit = True
            cur += c
        elif c == ",":
            entries.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    entries.append(cur)
    for at, entry in enumerate(entries):
        if not entry.strip():
            if at == len(entries) - 1:
                continue   # a trailing comma
            raise AssertionError("kBcChained has an empty entry before its end (a doubled or leading comma)")
        if not re.fullmatch(r'\s*(?:"[A-Za-z0-9_]*"\s*)+', entry):
            raise AssertionError("kBcChained entry is not adjacent string literals: " + repr(entry.strip()[:120]))
        names.add("".join(re.findall(r'"([A-Za-z0-9_]*)"', entry)))
    return names


def bc_chained_names():
    """The rows BigCherry's own KV registry (bc_kv_rows.h, BC_KV_CHAIN) adds to libr4d's chain list in the pinned patched source: rad_kernel_chain answers 2 for them before the
    base list is asked. Read from the preprocessed r4d_rows.cpp, so the macro-generated names are expanded (parse_bc_chain)."""
    key = str(rows_file())
    if key not in _BC_CHAIN_CACHE:
        text = preprocess(rows_file(), r4d_include_dirs(source()))
        _BC_CHAIN_CACHE[key] = parse_bc_chain(text, expected=(rows_file().parent / "bc_kv_rows.h").is_file())
    return _BC_CHAIN_CACHE[key]


_RAD_C = {"EQ": "RAD_C_EQ", "LE": "RAD_C_LE", "GE": "RAD_C_GE", "DIV": "RAD_C_DIV"}


def expand_rad_macros(text):
    """The five constraint macros of abi/rad_types.h (RAD_CEQ ... RAD_CIN), expanded as that header defines them, so an owned table can be read
    without the ABI headers (tests/release checks the definitions against the header when the source is at hand)."""
    def one(m):
        kind, args = m.group(1), split_top(m.group(2))
        if kind == "IN":
            return "{ (%s), RAD_C_IN, 0, (%s) }" % (args[0], args[1])
        return "{ (%s), %s, (long long)(%s), 0 }" % (args[0], _RAD_C[kind], args[1])
    out, i = [], 0
    for m in re.finditer(r"RAD_C(EQ|LE|GE|DIV|IN)\(", text):
        if m.start() < i:
            continue
        body, end = _balanced(text, m.end() - 1)
        out.append(text[i:m.start()])
        out.append(one(re.match(r"RAD_C(EQ|LE|GE|DIV|IN)", text[m.start():]) and type("M", (), {"group": lambda self, n, k=m.group(1), b=body: k if n == 1 else b})()))
        i = end
    out.append(text[i:])
    return "".join(out)


# Capability flags an owned table names, as abi/rad_abi.h defines them (checked against the header when the source is at hand).
CAP_VALUES = {"RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT": "(1ull << 0)"}


def owned_rows(path, array="kRows"):
    """pp_rows of an owned table file, read without a preprocessor."""
    text = expand_rad_macros(_strip_comments(Path(path).read_text(encoding="utf-8")))
    for name, value in CAP_VALUES.items():
        text = text.replace(name, value)
    return pp_rows(text, array)


ABI_MACRO_LINES = {
    "RAD_CEQ": "#define RAD_CEQ(k, v)   { (k), RAD_C_EQ,  (long long)(v), 0 }",
    "RAD_CLE": "#define RAD_CLE(k, v)   { (k), RAD_C_LE,  (long long)(v), 0 }",
    "RAD_CGE": "#define RAD_CGE(k, v)   { (k), RAD_C_GE,  (long long)(v), 0 }",
    "RAD_CDIV": "#define RAD_CDIV(k, v)  { (k), RAD_C_DIV, (long long)(v), 0 }",
    "RAD_CIN": "#define RAD_CIN(k, s)   { (k), RAD_C_IN,  0, (s) }",
}


def cpp_stubbed(tmp, body, include_dirs, defines=(), source=None):
    """Preprocess `body` with the host compiler; headers that do not exist on the host (hip, libquant ...) are created empty on demand, so only the
    conditional structure and macros of the files at hand are evaluated. Bounded: at most 40 stubs."""
    import subprocess
    src = Path(source) if source else Path(tmp) / "t.cpp"
    if not source:
        src.write_text(body, encoding="utf-8")
    stubs = Path(tmp) / "stubs"
    stubs.mkdir(exist_ok=True)
    for _ in range(40):
        r = subprocess.run([host_cxx(), "-E", "-P", "-x", "c++", "-std=c++17", *[f"-D{d}" for d in defines], "-I", str(stubs), *[f for d in include_dirs for f in ("-I", str(d))], str(src)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        m = re.search(r"fatal error: ([^:]+): No such file", r.stderr)
        assert m, r.stderr[-400:]
        (stubs / m.group(1)).parent.mkdir(parents=True, exist_ok=True)
        (stubs / m.group(1)).write_text("", encoding="utf-8")
    raise AssertionError("too many missing headers")


def pp_tunables(text, array="tAttnSplit"):
    """The tunable table `array` of preprocessed (or owned) text, element by element, with each values array it names read out:
    [{"key", "values": [ints], "n_values", "default", "doc"}]. n_values is the declared count, normalised like pp_rows' constraint count."""
    m = re.search(r"const RadTunable " + re.escape(array) + r"\[\]\s*=\s*\{", text)
    assert m, array
    body, _ = _balanced(text, m.end() - 1)
    out = []
    for el in split_top(body):
        assert el.startswith("{"), el
        key, values, n, default, doc = [_norm(x) for x in split_top(el[1:-1])]
        vm = re.search(r"const int64_t " + re.escape(values.strip("()")) + r"\[\]\s*=\s*\{(.*?)\}\s*;", text, re.S)
        assert vm, values
        vals = [int(x) for x in re.findall(r"-?\d+", vm.group(1))]
        decl = re.sub(r"[\s()]", "", n)
        nm = re.fullmatch(r"(?:int)?sizeof(\w+)/sizeof(\w+)\[0\]", decl)
        declared = len(vals) if nm and nm.group(1) == nm.group(2) == values.strip("()") else decl
        out.append({"key": key, "values": vals, "n_values": str(declared), "count_matches": declared == len(vals), "default": default, "doc": doc})
    return out
