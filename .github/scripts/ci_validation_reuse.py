"""Identify prior successful CI checks by trusted Git inputs and Actions provenance."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from changed_paths import glob_to_regex


@dataclass(frozen=True)
class Check:
    name: str
    job: str
    step: str
    inputs: tuple[str, ...]

def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE, timeout=15)


def input_key(root: Path, revision: str, check: Check, *, image: str, lane: str) -> str:
    if not re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("check identity requires an immutable SDK image")
    if lane not in {"radiance:stock:linux-radiance", "offline:hosted"}:
        raise ValueError("unsupported validation lane")
    metadata = ["radiance-ci-provenance-v1", check.name, check.job, check.step, check.inputs, image, lane]
    digest = hashlib.sha256(json.dumps(metadata, separators=(",", ":")).encode() + b"\0")
    entries = git(root, "ls-tree", "-rz", "--full-tree", revision)
    patterns = tuple(glob_to_regex(pattern) for pattern in check.inputs)
    selected = 0
    for entry in entries.split(b"\0"):
        if entry:
            name = entry.partition(b"\t")[2].decode()
            if any(pattern.fullmatch(name) for pattern in patterns):
                digest.update(entry + b"\0")
                selected += 1
    if not selected:
        raise ValueError(f"no Git inputs found for {check.name}")
    return digest.hexdigest()


def previous_base_has_same_inputs(root: Path, head: str, parent: str, check: Check) -> bool:
    """Check every change on main between the PR's fork point and the push parent.

    REST reports the PR source head. The default checkout tests the synthetic merge.
    With identical check inputs throughout this interval, every possible merge base
    state for that PR run had the same inputs. A reverted change still invalidates
    reuse. Include both sides of merge diffs to avoid overlooking resolutions.
    """
    bases = git(root, "merge-base", "--all", head, parent).splitlines()
    if len(bases) != 1:
        return False
    base = bases[0].decode()
    if base == parent:
        return True
    names = git(root, "log", "--full-history", "-m", "--format=", "--name-only", "-z",
                "--no-renames", f"{base}..{parent}", "--")
    patterns = tuple(glob_to_regex(pattern) for pattern in check.inputs)
    return not any(
        pattern.fullmatch(name.decode())
        for name in names.split(b"\0") if name
        for pattern in patterns
    )


def ran_check(run: dict[str, Any], jobs: list[dict[str, Any]], *, repo: str, head: str, check: Check) -> bool:
    """Accept only an actual successful check from this repo's canonical PR workflow."""
    source = run.get("head_repository") or {}
    target = run.get("repository") or {}
    if (source.get("full_name") != repo or target.get("full_name") != repo
            or run.get("event") != "pull_request" or run.get("path") != ".github/workflows/pr-ci.yml"
            or run.get("head_sha") != head or run.get("status") != "completed" or run.get("conclusion") != "success"):
        return False
    matching = [job for job in jobs if job.get("name") == check.job]
    if len(matching) != 1:
        return False
    job, = matching
    if (job.get("run_id") != run.get("id") or job.get("head_sha") != head
            or job.get("status") != "completed" or job.get("conclusion") != "success"):
        return False
    steps = [step for step in job.get("steps", []) if step.get("name") == check.step]
    return len(steps) == 1 and steps[0].get("status") == "completed" and steps[0].get("conclusion") == "success"


def github(endpoint: str) -> bytes:
    return subprocess.check_output(["gh", "api", endpoint], stderr=subprocess.PIPE, timeout=15)


def json_github(endpoint: str) -> Any:
    return json.loads(github(endpoint))


def successful_pr_runs(repo: str, main_commit: str) -> tuple[int, str, list[dict[str, Any]]]:
    """Derive the candidate PR and run IDs from GitHub's records for this merged commit."""
    if not re.fullmatch(r"[a-f0-9]{40}", main_commit):
        raise ValueError("expected a resolved main commit")
    endpoint = f"repos/{repo}"
    candidates = json_github(f"{endpoint}/commits/{main_commit}/pulls")
    merged = [pr for pr in candidates if pr.get("merge_commit_sha") == main_commit]
    if len(merged) != 1:
        raise ValueError("main commit has no unique merged pull request")
    number = int(merged[0]["number"])
    pr = json_github(f"{endpoint}/pulls/{number}")
    head = pr["head"]["sha"]
    branch_repo = pr["head"].get("repo") or {}
    if (pr.get("merged") is not True or pr.get("merge_commit_sha") != main_commit
            or pr["base"]["ref"] != "main" or pr["base"]["repo"]["full_name"] != repo
            or branch_repo.get("full_name") != repo or not re.fullmatch(r"[a-f0-9]{40}", head)):
        raise ValueError("commit is not an eligible same-repository merge")
    workflow = json_github(f"{endpoint}/actions/workflows/pr-ci.yml")
    query = f"event=pull_request&head_sha={head}&status=success&per_page=15"
    candidates = json_github(f"{endpoint}/actions/workflows/pr-ci.yml/runs?{query}")["workflow_runs"]
    eligible = []
    for run in candidates:
        numbers = {entry["number"] for entry in run.get("pull_requests", [])}
        if (run["workflow_id"] == workflow["id"] and run["updated_at"] <= pr["merged_at"]
                and (not numbers or number in numbers)):
            eligible.append(run)
    return number, head, eligible


def job_log(repo: str, job: dict[str, Any]) -> bytes:
    return github(f"repos/{repo}/actions/jobs/{int(job['id'])}/logs")


def observed_job_image(content: bytes) -> str:
    """Read the immutable digest emitted by docker pull in the verified job."""
    found = set(re.findall(rb"\bDigest: (sha256:[a-f0-9]{64})\b", content))
    if len(found) != 1:
        raise ValueError("job did not publish a unique image digest in its pull output")
    return found.pop().decode()


def reusable_prior_jobs(root: Path, *, repo: str, main_commit: str, parent: str,
                        checks: tuple[Check, ...], image: str, lane: str) -> dict[str, dict[str, Any]]:
    """Return prior check executions that exactly cover this push. Any doubt runs tests."""
    try:
        if git(root, "rev-parse", f"{main_commit}^").decode().strip() != parent:
            return {}
        number, head, runs = successful_pr_runs(repo, main_commit)
        try:
            git(root, "cat-file", "-e", f"{head}^{{commit}}")
        except subprocess.CalledProcessError:
            git(root, "fetch", "--no-tags", "--no-write-fetch-head", "origin", f"refs/pull/{number}/head")
        comparable = {
            check.name: check for check in checks
            if previous_base_has_same_inputs(root, head, parent, check)
            and input_key(root, head, check, image=image, lane=lane)
            == input_key(root, main_commit, check, image=image, lane=lane)
        }
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print(f"CI reuse declined: {exc}")
        return {}
    results = {}
    for run in runs:
        if not comparable:
            break
        try:
            run_id = int(run["id"])
            jobs = json_github(f"repos/{repo}/actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            print(f"Cannot inspect prior checks: {exc}")
            continue
        for name, check in list(comparable.items()):
            if not ran_check(run, jobs, repo=repo, head=head, check=check):
                continue
            job = next(job for job in jobs if job["name"] == check.job)
            try:
                content = job_log(repo, job)
                expected = image.rsplit("@", 1)[-1]
                if lane == "offline:hosted":
                    marker = f"CI_EXECUTED_TEST {check.name} {expected}".encode()
                    if not any(line.endswith(marker) for line in content.splitlines()):
                        continue
                elif observed_job_image(content) != expected:
                    continue
                proof = {"run": run_id, "commit": head}
                if name == "components":
                    proof["tested"], proof["packaged"] = observed_payload(content)
                results[name] = proof
                del comparable[name]
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                print(f"Cannot verify PR proof for {name}: {exc}")
    return results


def observed_payload(content: bytes) -> tuple[str, str]:
    """Read the tested/staged byte seals from the verified build execution."""
    found = set(re.findall(rb"CI_VALIDATED_PAYLOAD tested=([a-f0-9]{64}) packaged=([a-f0-9]{64})\b", content))
    if len(found) != 1:
        raise ValueError("build did not report one unambiguous runtime payload")
    tested, packaged = found.pop()
    return tested.decode(), packaged.decode()


def is_main_run(run: dict[str, Any], *, repo: str, workflow: int) -> bool:
    return (run.get("workflow_id") == workflow and run.get("path") == ".github/workflows/radiance-build.yml"
            and run.get("head_branch") == "main" and run.get("event") == "push"
            and run.get("status") == "completed" and run.get("conclusion") == "success"
            and (run.get("head_repository") or {}).get("full_name") == repo
            and (run.get("repository") or {}).get("full_name") == repo)


def ran_main_check(run: dict[str, Any], jobs: list[dict[str, Any]], *, check: Check) -> dict[str, Any] | None:
    expected_job = check.job.removeprefix("radiance / ")
    jobs = [j for j in jobs if j.get("name") == expected_job]
    if len(jobs) != 1:
        return None
    job, = jobs
    if (job.get("run_id") != run.get("id") or job.get("head_sha") != run.get("head_sha")
            or job.get("status") != "completed" or job.get("conclusion") != "success"):
        return None
    steps = [step for step in job.get("steps", []) if step.get("name") == check.step]
    if len(steps) == 1 and steps[0].get("status") == "completed" and steps[0].get("conclusion") == "success":
        return job
    return None


def reusable_release_checks(root: Path, *, repo: str, commit: str, checks: tuple[Check, ...],
                            image: str, lane: str) -> dict[str, dict[str, Any]]:
    """Look up genuine main executions. Callers still compare the actual packed payload."""
    endpoint = f"repos/{repo}/actions/workflows/radiance-build.yml"
    try:
        workflow = json_github(endpoint)["id"]
        runs = json_github(f"{endpoint}/runs?branch=main&event=push&status=success&per_page=12")["workflow_runs"]
        wanted = {check.name: input_key(root, commit, check, image=image, lane=lane) for check in checks}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print(f"CI release reuse declined: {exc}")
        return {}
    results = {}
    for run in runs:
        if len(results) == len(checks):
            break
        if not is_main_run(run, repo=repo, workflow=workflow):
            continue
        try:
            prior = run["head_sha"]
            if not re.fullmatch(r"[a-f0-9]{40}", prior):
                continue
            git(root, "merge-base", "--is-ancestor", prior, commit)
            relevant = [check for check in checks if check.name not in results
                        and input_key(root, prior, check, image=image, lane=lane) == wanted[check.name]]
            if not relevant:
                continue
            run_id = int(run["id"])
            jobs = json_github(f"repos/{repo}/actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            continue
        for check in relevant:
            job = ran_main_check(run, jobs, check=check)
            if job is None:
                continue
            try:
                content = job_log(repo, job)
                if observed_job_image(content) != image.rsplit("@", 1)[-1]:
                    continue
                proof = {"run": run_id, "commit": prior}
                if check.name == "components":
                    proof["tested"], proof["packaged"] = observed_payload(content)
                results[check.name] = proof
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                print(f"Cannot verify release proof for {check.name}: {exc}")
        inherited = tuple(check for check in relevant if check.name not in results)
        if inherited:
            try:
                parent = git(root, "rev-parse", f"{prior}^").decode().strip()
            except (OSError, subprocess.SubprocessError):
                continue
            results.update(reusable_prior_jobs(root, repo=repo, main_commit=prior, parent=parent,
                                               checks=inherited, image=image, lane=lane))
    return results
