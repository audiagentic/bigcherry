"""Release configuration and workflows are validated on the pull request that changes them (RSP02)."""

from __future__ import annotations

import json
import re
import subprocess

import pytest
import yaml

from bigcherry.core.paths import REPO_ROOT

WORKFLOWS = sorted((REPO_ROOT / ".github/workflows").glob("*.yml"))
PUSH = REPO_ROOT / ".github/scripts/push_release_as_clear.sh"


def test_release_please_config_matches_the_manifest_and_names_real_files():
    config = json.loads((REPO_ROOT / "release-please-config.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ROOT / ".release-please-manifest.json").read_text(encoding="utf-8"))
    assert set(config["packages"]) == set(manifest)
    for package, settings in config["packages"].items():
        for key in ("changelog-path", "version-file"):
            if key in settings:
                assert (REPO_ROOT / package / settings[key]).is_file(), f"{package}: {key} {settings[key]} is missing"


def test_every_workflow_parses_and_calls_a_workflow_that_exists():
    for path in WORKFLOWS:
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        for job in jobs.values():
            if str(job.get("uses", "")).startswith("./"):
                assert (REPO_ROOT / job["uses"][2:]).is_file(), f"{path.name}: {job['uses']}"


def test_no_workflow_puts_a_token_in_a_remote_url_or_forwards_every_secret():
    for path in WORKFLOWS:
        text = path.read_text(encoding="utf-8")
        assert "x-access-token:" not in text, path.name
        assert not re.search(r"^\s*secrets:\s*inherit", text, re.M), path.name


def test_a_third_party_action_given_a_secret_is_pinned_to_a_commit():
    for path in WORKFLOWS:
        for job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].values():
            for step in job.get("steps", []):
                action = step.get("uses", "")
                if action and not action.startswith(("actions/", "./")) and "secrets." in str(step):
                    assert re.search(r"@[0-9a-f]{40}$", action), f"{path.name}: {action}"


def _git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, message):
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_the_unpin_push_replaces_what_it_read_and_nothing_newer(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    push = lambda *extra: subprocess.run(["bash", str(PUSH), str(remote), "chore/x", *extra], cwd=work,
                                         capture_output=True, text=True)
    first = _commit(work, "one")
    assert push().returncode == 0                       # no branch yet
    _git(work, "checkout", "-q", "--orphan", "again")   # a later run starts from main, not from the old branch
    second = _commit(work, "two")
    assert push().returncode == 0 and _git(remote, "rev-parse", "refs/heads/chore/x") == second
    third = _commit(work, "three")
    assert push(first).returncode != 0                  # the branch moved since `first` was read
    assert push("").returncode != 0                     # it was read as absent, and now exists
    assert _git(remote, "rev-parse", "refs/heads/chore/x") == second != third
