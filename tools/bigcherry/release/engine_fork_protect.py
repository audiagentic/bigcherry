"""Check the branch and tag rules of the public fork's Forgejo host (RUM78). The owner sets them; this only reads.

Wanted: `main` and `bc/*` protected (the host then refuses force push and deletion) while the publisher's account can
still push; upstream's `v*` and our `bc-radiance-*` tags protected, with that account allowed to create them. The token
is read from RADIANCE_HOST_TOKEN and sent only in the request header."""
import fnmatch
import json
import os
import re
import urllib.error
import urllib.request

TOKEN = "RADIANCE_HOST_TOKEN"
# one name of each kind that the publisher and the upstream sync write
BRANCHES = ("main", "bc/v2.14.0")
TAGS = ("v2.14.0", "bc-radiance-2130.9.0")


def address_parts(fork):
    found = re.fullmatch(r"(https://git\.stilldeadco\.de)/([\w.-]+)/([\w.-]+?)(?:\.git)?", fork)
    if not found:
        raise ValueError("expected the address of the fork on its Forgejo host")
    host, owner, name = found.groups()
    return f"{host}/api/v1", f"/repos/{owner}/{name}", owner


def client(base, token):
    def read(path):
        request = urllib.request.Request(base + path)
        request.add_unredirected_header("Authorization", "token " + token)
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())

    return read


def matches(pattern, name):
    if len(pattern) > 1 and pattern.startswith("/") and pattern.endswith("/"):
        return re.search(pattern[1:-1], name) is not None
    return fnmatch.fnmatchcase(name, pattern)


def problems(user, branch_rules, tag_rules):
    found = []
    for name in BRANCHES:
        rules = [r for r in branch_rules if matches(r.get("rule_name") or r.get("branch_name") or "", name)]
        if not rules:
            found.append(f"branch {name} is not protected: force push and deletion are possible")
            continue
        rule = rules[0]
        if not rule.get("enable_push"):
            found.append(f"branch {name}: its rule lets nobody push")
        elif rule.get("enable_push_whitelist") and user not in (rule.get("push_whitelist_usernames") or []) \
                and not rule.get("push_whitelist_teams"):
            found.append(f"branch {name}: {user} is not on the push list")
        if rule.get("require_signed_commits"):
            found.append(f"branch {name}: signed commits are required, which the publisher does not make")
    for name in TAGS:
        rules = [r for r in tag_rules if matches(r.get("name_pattern", ""), name)]
        if not rules:
            found.append(f"tag {name} is not protected")
        elif not any(user in (r.get("whitelist_usernames") or []) or r.get("whitelist_teams") for r in rules):
            found.append(f"tag {name}: {user} may not create it")
    return found


def check(read, repo, owner):
    """{"errors": [...], ...} from reads only. The job's log is public, so only rule names are reported, never who is on
    a rule's lists. A token that may not read the rules gives a warning, not an error: nothing is known to be wrong."""
    try:
        permissions = read(repo).get("permissions", {})
        if not permissions.get("push"):
            return {"errors": ["the token cannot push to the fork"]}
        try:
            user = read("/user")["login"]
        except urllib.error.HTTPError:
            user = owner   # a token without the user scope: the fork's owner is the account it is meant to be
        try:
            branches = read(repo + "/branch_protections")
            tags = read(repo + "/tag_protections")
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                raise
            return {"errors": [], "warning": f"the token may not read the rules (the host answered {exc.code}); "
                                             "they were not checked"}
    except urllib.error.HTTPError as exc:
        return {"errors": [f"the host answered {exc.code}"]}
    except urllib.error.URLError:
        return {"errors": ["the host is unreachable"]}
    return {"errors": problems(user, branches, tags),
            "branch rules": [r.get("rule_name") or r.get("branch_name") for r in branches],
            "tag rules": [r.get("name_pattern") for r in tags]}


def run(args):
    api, repo, owner = address_parts(os.environ.get("BC_FORK_FORGE", ""))
    token = os.environ.get(TOKEN, "")
    if not token:
        raise ValueError(TOKEN + " is required to read the rules")
    result = check(client(api, token), repo, owner)
    print(json.dumps(result, sort_keys=True))
    if "warning" in result:
        print("::warning::" + result["warning"])
    return 1 if result["errors"] else 0
