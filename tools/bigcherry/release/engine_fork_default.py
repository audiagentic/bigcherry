"""The default branch of each public fork host is its newest `bc/vX.Y.Z` (RUM78).

The publish job sets both, each with its own token: the new host's repository token, and for GitHub's mirror a token
limited to that repository (Administration: write). A refusal (a missing or expired token) is a warning here; the daily
fork watch reads both hosts and keeps the issue."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
import urllib.error
import urllib.request

from ..core import paths
from .engine_fork_protect import TOKEN, address_parts

BRANCH = re.compile(r"refs/heads/(bc/v(\d+)\.(\d+)\.(\d+))")
# the token of each host, and what to tell the owner when its default branch is not the newest and cannot be set
TOKENS = {"FORGE": TOKEN, "GITHUB": "RADIANCE_GITHUB_ADMIN_TOKEN"}
RIGHTS = {
    "FORGE": "RADIANCE_HOST_TOKEN needs the right to change repository settings (scope write:repository, held by a user "
             "with admin on the fork); or set it by hand",
    "GITHUB": "RADIANCE_GITHUB_ADMIN_TOKEN (Administration: write on the mirror) is missing, expired or refused; "
              "renew it or set the branch by hand",
}


def endpoint(host, address):
    """The repository's API address on that host."""
    if host == "FORGE":
        api, repo, _ = address_parts(address)
        return api + repo
    found = re.fullmatch(r"https://github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?", address)
    if not found:
        raise ValueError("expected the address of the mirror on GitHub")
    return "https://api.github.com/repos/" + found[1]


def read(address):
    """(default branch, newest bc branch or None) from public reads."""
    listing = subprocess.check_output(["git", "ls-remote", "--symref", "--", address], text=True, timeout=300)
    default, found = None, {}
    for line in listing.splitlines():
        left, name = line.split("\t")
        if left.startswith("ref: ") and name == "HEAD":
            default = left.removeprefix("ref: refs/heads/")
        elif match := BRANCH.fullmatch(name):
            found[tuple(int(part) for part in match.groups()[1:])] = match[1]
    return default, found[max(found)] if found else None


def about_text():
    declaration = paths.REPO_ROOT / "engines/radiance/engine.toml"
    return tomllib.loads(declaration.read_text(encoding="utf-8"))["fork"]["about"]


def description(url):
    """The repository's About text, from a public read."""
    with urllib.request.urlopen(url, timeout=60) as answer:
        return json.load(answer).get("description") or ""


def problems(hosts, read=read, about=None, described=description):
    """One line for each host whose default branch is not its newest bc branch, or whose About text differs."""
    found = []
    for host, address in hosts.items():
        try:
            default, newest = read(address)
        except (subprocess.SubprocessError, OSError):
            continue  # an unreachable host is already reported by the status pass
        if newest and default != newest:
            found.append(f"{host}: the default branch is {default}, not {newest}. {RIGHTS[host]}")
        if about is None:
            continue
        try:
            differs = described(endpoint(host, address)) != about
        except (OSError, ValueError):
            continue
        if differs:
            found.append(f"{host}: the About text differs from engine.toml. {RIGHTS[host]}")
    return found


def patch(url, token, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="PATCH")
    request.add_header("Content-Type", "application/json")
    request.add_unredirected_header("Authorization", "token " + token)
    with urllib.request.urlopen(request, timeout=60):
        pass


def set_default(host, address, token, *, dry_run, read=read, patch=patch):
    default, newest = read(address)
    if not newest or default == newest:
        return {"default": default, "changed": False}
    if dry_run:
        return {"default": default, "would set": newest, "changed": False}
    url = endpoint(host, address)
    if not token:
        return {"default": default, "changed": False,
                "warning": f"{host}: the default branch stays {default}: {RIGHTS[host]}"}
    try:
        patch(url, token, {"default_branch": newest})
    except urllib.error.HTTPError as exc:
        said = exc.read().decode(errors="replace")[:300] if exc.fp else ""
        return {"default": default, "changed": False,
                "warning": f"{host}: the default branch stays {default}: it answered {exc.code} {said}. {RIGHTS[host]}"}
    after = read(address)[0]
    if after != newest:
        return {"default": after, "changed": False, "warning": f"the host accepted {newest} but still shows {after}"}
    return {"default": after, "changed": True}


def set_about(host, address, token, about, *, dry_run, described=description, patch=patch):
    """Write the About text when it differs; a refusal is a warning, as for the default branch."""
    url = endpoint(host, address)
    if described(url) == about:
        return {"changed": False}
    if dry_run:
        return {"changed": False, "would set": about}
    if not token:
        return {"changed": False, "warning": f"{host}: the About text stays: {RIGHTS[host]}"}
    try:
        patch(url, token, {"description": about})
    except urllib.error.HTTPError as exc:
        return {"changed": False, "warning": f"{host}: the About text stays: it answered {exc.code}. {RIGHTS[host]}"}
    return {"changed": True}


def run(args):
    results = {}
    for host, variable in TOKENS.items():
        address = os.environ.get("BC_FORK_" + host, "")
        if not address:
            continue
        try:
            results[host] = set_default(host, address, os.environ.get(variable, ""), dry_run=args.dry_run)
        except (OSError, subprocess.SubprocessError) as exc:  # one host out of reach must not skip the other
            results[host] = {"changed": False, "warning": f"{host}: the default branch was not set ({type(exc).__name__})"}
    if not results:
        raise ValueError("no fork hosts configured")
    print(json.dumps(results, sort_keys=True))
    about, texts = about_text(), {}
    for host, variable in TOKENS.items():
        address = os.environ.get("BC_FORK_" + host, "")
        if not address:
            continue
        try:
            texts[host] = set_about(host, address, os.environ.get(variable, ""), about, dry_run=args.dry_run)
        except (OSError, ValueError) as exc:
            texts[host] = {"changed": False, "warning": f"{host}: the About text was not set ({type(exc).__name__})"}
    print(json.dumps({"about": texts}, sort_keys=True))
    for result in [*results.values(), *texts.values()]:
        if "warning" in result:
            print("::warning::" + " ".join(result["warning"].split()))
    return 0
