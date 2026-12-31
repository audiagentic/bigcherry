"""Tabulate matched Hy4.1 writing groups and engine counters from free_clients.py."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median


def group(folder, clients):
    rates, groups = [], []
    proposed = accepted = steps = ns = 0
    start = None
    for trial in range(3):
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
        before = json.loads(path.with_suffix(".before").read_text())
        after = json.loads(path.with_suffix(".after").read_text())
        if start is None:
            start = before["started_at"]
        count = after["steps_decode"] - before["steps_decode"]
        elapsed = after["step_ns_decode"] - before["step_ns_decode"]
        if before["started_at"] != start or after["started_at"] != start or min(count, elapsed) <= 0:
            raise ValueError(f"{path}: engine restart or invalid counter delta")
        steps += count
        ns += elapsed
    return (folder.name, clients, len(groups), round(median(groups), 2), round(median(rates), 2),
            proposed, accepted, round(100 * accepted / proposed, 2) if proposed else "-",
            steps, round(ns / steps / 1e6, 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", type=Path)
    args = cli.parse_args()
    results = [group(folder, clients) for folder in args.folders for clients in (1, 4, 8)]
    table = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    table.writerow(("arm", "clients", "trials", "group_tps", "client_decode_tps", "proposed",
                    "accepted", "percent", "decode_steps", "mean_step_ms"))
    table.writerows(results)
