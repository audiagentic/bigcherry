"""Full-pool arms from main's production config: port in our range, Efficient power, no headroom cap.
make-arms.py HOST_KV_MIB"""
import os
import pathlib, sys
here = pathlib.Path(__file__).resolve().parent
base = (Path(os.environ["CONFIGS"]) / "qwen27b-tp3-long-q8.yaml").read_text()
host = int(sys.argv[1])
for needle in ("  port: 36080\n", "    checkpoint-draft-window: true\n", "  memory: {host-pool-mib: 0, host-kv-mib: 0}\n", "x-bigcherry:\n"):
    assert base.count(needle) == 1, needle
assert "\nmemory:" not in base and "power:" not in base
common = base.replace("  port: 36080\n", "  port: 18413\n").replace("x-bigcherry:\n", "x-bigcherry:\n  power: {profile: efficient}\n")
for name, line, kib in (("off", "", 0), ("overlap", "    kv-cache-method: overlap\n", host),
                        ("verify", "    kv-cache-method: overlap\n", host)):
    text = common.replace("    checkpoint-draft-window: true\n", "    checkpoint-draft-window: true\n" + line)
    text = text.replace("  memory: {host-pool-mib: 0, host-kv-mib: 0}\n", f"  memory: {{host-pool-mib: 0, host-kv-mib: {kib}}}\n")
    if name == "verify":
        text = text.replace(f"host-kv-mib: {kib}}}\n", f"host-kv-mib: {kib}, kv-tier-verify: all}}\n")
        assert "kv-tier-verify: all" in text
    (here / f"arm-{name}.yaml").write_text(text)
