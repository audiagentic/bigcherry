"""The default branch of each public fork host is its newest `bc/vX.Y.Z` (RUM78).

The publish job sets the new host's with its token. No token of this repository may change GitHub's mirror, so that one
is only compared. A refusal is a warning here; the daily fork watch reads both hosts and keeps the issue."""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.request

from .engine_fork_protect import TOKEN, address_parts

BRANCH = re.compile(r"refs/heads/(bc/v(\d+)\.(\d+)\.(\d+))")
# what to tell the owner, per host, when the default branch is not the newest and cannot be set
RIGHTS = {
    "FORGE": "RADIANCE_HOST_TOKEN needs the right to change repository settings (scope write:repository, held by a user "
             "with admin on the fork); or set it by hand",
    "GITHUB": "no token here may change the mirror (that needs Administration: write on it); set it by hand",
}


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


def problems(hosts, read=read):
    """One line for each host whose default branch is not its newest bc branch."""
    found = []
    for host, address in hosts.items():
        try:
            default, newest = read(address)
        except (subprocess.SubprocessError, OSError):
            continue  # an unreachable host is already reported by the status pass
        if newest and default != newest:
            found.append(f"{host}: the default branch is {default}, not {newest}. {RIGHTS[host]}")
    return found


def patch(url, token, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="PATCH")
    request.add_header("Content-Type", "application/json")
    request.add_unredirected_header("Authorization", "token " + token)
    with urllib.request.urlopen(request, timeout=60):
        pass


def set_default(address, token, *, dry_run, read=read, patch=patch):
    default, newest = read(address)
    if not newest or default == newest:
        return {"default": default, "changed": False}
    if dry_run:
        return {"default": default, "would set": newest, "changed": False}
    api, repo, _ = address_parts(address)
    try:
        patch(api + repo, token, {"default_branch": newest})
    except urllib.error.HTTPError as exc:
        said = exc.read().decode(errors="replace")[:300] if exc.fp else ""
        return {"default": default, "changed": False,
                "warning": f"the default branch stays {default}: the host answered {exc.code} {said}. {RIGHTS['FORGE']}"}
    after = read(address)[0]
    if after != newest:
        return {"default": after, "changed": False, "warning": f"the host accepted {newest} but still shows {after}"}
    return {"default": after, "changed": True}


def run(args):
    token = os.environ.get(TOKEN, "")
    if not token and not args.dry_run:
        raise ValueError(TOKEN + " is required to set the default branch")
    result = set_default(os.environ.get("BC_FORK_FORGE", ""), token, dry_run=args.dry_run)
    print(json.dumps(result, sort_keys=True))
    if "warning" in result:
        print("::warning::" + " ".join(result["warning"].split()))
    return 0
