"""Short, opt-in matched-prefix capture using the managed serving/bench harness.

Run only under a GPU lease. The existing bc-serve context always performs the
owner's stop procedure; this script neither builds nor alters the runtime.
"""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from bigcherry.bench import served_run, stream_bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--prompt-words", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    opts = parser.parse_args()
    if opts.prompt_words <= 0 or opts.max_tokens <= 0 or not 0 < opts.port < 65536:
        parser.error("prompt-words, max-tokens and port must be positive")
    if (os.getenv("RADIANCE_CANDIDATE_RECALL") != "1"
            or os.getenv("RADIANCE_LOG", "info") != "info"
            or not os.getenv("RADIANCE_DUMP_BUF")
            or not os.getenv("RADIANCE_DUMP_DIR")):
        parser.error("must opt in at INFO with candidate dump environment configured")
    if not opts.config.is_file() or not opts.build.is_dir():
        parser.error("build and native configuration must exist")
    arm = served_run.Arm(
        build=opts.build, config="baseline", native_config=opts.config,
        configs=opts.config.parent, model_root=opts.model_root,
        work_root=opts.work_root,
    )
    with served_run.served(arm, opts.output, start_timeout_s=180) as (url, _manifest):
        if urlsplit(url).port != opts.port:
            raise ValueError("running serving port differs from requested port")
        result = stream_bench.run(
            url, "qwen4", [1], opts.prompt_words, opts.max_tokens, 1,
            temperature=0.0, timeout=180, seed=opts.seed,
        )
        (opts.output / "bench.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if not result.get("ok"):
            raise RuntimeError("serving capture failed; see bench.json")


if __name__ == "__main__":
    main()
