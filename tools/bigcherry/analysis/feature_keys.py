"""RUM72: every engine key of the feature catalogue is an option of the composed engine (`python3 -m ... SOURCE`).

It runs where the composed source is, in the CI radiance build job, whose image has no YAML library. Keys under
`x-bigcherry` (`x.`) are the launcher's and `server.` keys belong to the YAML; neither is an engine option.
"""
import sys
from pathlib import Path

from .radiance_catalog import CATALOG


def unknown_engine_keys(options_source: str, catalog=CATALOG) -> list[str]:
    return [f"{feature.feature_id}: {key}" for feature in catalog for key in feature.controls.split()
            if not key.startswith(("x.", "server.")) and f'"--{key}"' not in options_source]


def main(argv=None) -> int:
    source = Path((argv or sys.argv[1:])[0])
    unknown = unknown_engine_keys((source / "core/config.cpp").read_text(encoding="utf-8"))
    print("\n".join(f"not an engine option: {entry}" for entry in unknown) or "every engine key of the catalogue is an option")
    return 1 if unknown else 0


if __name__ == "__main__":
    sys.exit(main())
