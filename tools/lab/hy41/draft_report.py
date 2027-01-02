"""Measure Hy4.1 draft acceptance and decode step costs by workload or concurrency."""

import argparse
import csv
import json
import sys
from math import isfinite
from pathlib import Path
from statistics import median


def counters(path, start):
    before = json.loads(path.with_suffix(".before").read_text())
    after = json.loads(path.with_suffix(".after").read_text())
    if start is None:
        start = before["started_at"]
    count = after["steps_decode"] - before["steps_decode"]
    elapsed = after["step_ns_decode"] - before["step_ns_decode"]
    if before["started_at"] != start or after["started_at"] != start or min(count, elapsed) <= 0:
        raise ValueError(f"{path}: engine restart or invalid counter delta")
    return start, count, elapsed


def workloads(folder):
    """Account for each generated token after the first, including partial final blocks."""
    rows = [json.loads(line) for line in (folder / "work.jsonl").read_text().splitlines()]
    tasks = ("writing", "math", "code", "copy")
    expected = {(task, n) for task in tasks for n in range(3)}
    if len(rows) != len(expected) or {(row["task"], row["trial"]) for row in rows} != expected:
        raise ValueError(f"{folder}: expected three distinct trials per workload")
    start = None
    for task in tasks:
        steps = ns = generated = accepted = proposed = 0
        rates = []
        for row in rows:
            if row["task"] != task:
                continue
            path = folder / f"{task}-{row['trial']}"
            start, count, elapsed = counters(path, start)
            tokens = row["output"] - 1
            rate = row["decode_tps"]
            if not (1 <= tokens <= 127 and 0 <= row["accepted"] <= min(row["proposed"], tokens)
                    and isfinite(rate) and rate > 0):
                raise ValueError(f"{path}: invalid generation counters")
            generated += tokens
            steps += count
            ns += elapsed
            proposed += row["proposed"]
            accepted += row["accepted"]
            rates.append(rate)
        yield (folder.name, task, generated, proposed, accepted,
               round(100 * accepted / proposed, 2) if proposed else "-", steps,
               round(generated / steps, 3), round(ns / steps / 1e6, 3), round(median(rates), 2))


def group(folder, clients, *, first_single_trial=0):
    rates, groups = [], []
    proposed = accepted = steps = ns = 0
    start = None
    first = first_single_trial if clients == 1 else 0
    for trial in range(first, first + 3):
        path = folder / f"free{clients}-{trial}"
        sample = json.loads(path.with_suffix(".json").read_text())
        rows = sample["rows"]
        if (sample["clients"], sample["trial"], len(rows)) != (clients, trial, clients):
            raise ValueError(f"{path}: mismatched trial or group size")
        for row in rows:
            if not (0 <= row["accepted"] <= row["proposed"] and row["output"] == 128):
                raise ValueError(f"{path}: invalid speculation counters or short output")
            rates.append(row["rate"])
            proposed += row["proposed"]
            accepted += row["accepted"]
        groups.append(128 * clients / sample["wall"])
        start, count, elapsed = counters(path, start)
        steps += count
        ns += elapsed
    return (folder.name, clients, len(groups), round(median(groups), 2), round(median(rates), 2),
            proposed, accepted, round(100 * accepted / proposed, 2) if proposed else "-",
            steps, round(ns / steps / 1e6, 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", type=Path)
    cli.add_argument("--workloads", action="store_true", help="Report single-stream draft_workload.py trials")
    cli.add_argument("--first-single-trial", type=int, default=0,
                     help="First writing trial at one client, e.g. 10 after workload probes")
    args = cli.parse_args()
    if args.first_single_trial < 0 or (args.workloads and args.first_single_trial):
        cli.error("--first-single-trial requires group mode and a nonnegative trial number")
    if args.workloads:
        results = [row for folder in args.folders for row in workloads(folder)]
        table = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        table.writerow(("arm", "task", "generated_after_first", "proposed", "accepted", "percent",
                        "decode_steps", "tokens_per_step", "mean_step_ms", "median_decode_tps"))
        table.writerows(results)
        sys.exit(0)
    results = [group(folder, clients, first_single_trial=args.first_single_trial)
               for folder in args.folders for clients in (1, 4, 8)]
    table = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    table.writerow(("arm", "clients", "trials", "group_tps", "client_decode_tps", "proposed",
                    "accepted", "percent", "decode_steps", "mean_step_ms"))
    table.writerows(results)
