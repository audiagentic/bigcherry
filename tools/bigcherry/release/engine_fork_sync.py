"""One reconciliation of release source refs. Only push() writes to a host."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import tempfile
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from bigcherry.core import engines
from bigcherry.core.context import ProjectContext
from bigcherry.release import engine_fork as generator
from bigcherry.release import engine_fork_files, release_line
from bigcherry.release.ci_bundle import TAG
from bigcherry.release.engine_fork import git, oid
from bigcherry.release.runtime_assets import CI_ARCHIVE

MAIN = "refs/heads/main"
# The hosts of the public fork, in the order a pass writes them: the source, then its mirror (RUM78).
HOSTS = ("FORGE", "GITHUB")
UPSTREAM_TAG = re.compile(r"refs/tags/v(\d+)\.(\d+)\.(\d+)")


@dataclass(frozen=True)
class Release:
    tag: str
    pin: str
    commit: str
    title: str
    receipt: str | None = None

    @property
    def branch(self):
        return f"refs/heads/bc/{self.pin}"

    @property
    def ref(self):
        return "refs/tags/" + self.tag

    @property
    def upstream(self):
        return "refs/tags/" + self.pin


def address(value):
    if not (
        Path(value).is_absolute()
        or re.fullmatch(
            r"https://(?:github\.com|git\.stilldeadco\.de)/[\w.-]+/[\w.-]+",
            value,
        )
    ):
        raise ValueError("expected a credential-free fork URL or absolute local path")
    return value


def read_refs(repo, remote):
    listing = oid(repo, "ls-remote", "--refs", "--", address(remote))
    return {
        name: obj for obj, name in (line.split("\t") for line in listing.splitlines())
    }


def push(repo, remote, updates):
    if not updates:
        return
    specs = []
    for ref, obj in updates.items():
        if (
            obj == "0" * 40
            or not re.fullmatch("[0-9a-f]{40}", obj)
            or not re.fullmatch(
                r"refs/(?:heads/(?:main|bc/v[0-9.]+)|tags/(?:v|bc-radiance-)[0-9.]+)",
                ref,
            )
        ):
            raise ValueError("invalid publication refspec")
        specs.append(f"{obj}:{ref}")
    git(repo, "push", "--atomic", "--no-follow-tags", "--", address(remote), *specs)


def ancestor(repo, old, new):
    result = subprocess.run(
        ["git", "-C", repo, "merge-base", "--is-ancestor", old, new], check=False
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    return result.returncode == 0


def followed(repo, tip):
    """Whether a branch tip was added by `engine-fork follow`: from a BigCherry commit, and not a release."""
    if not tip:
        return False
    message = git(repo, "show", "-s", "--format=%B", tip).decode()
    return "\nBigCherry-Commit: " in message and "\nBigCherry-Release: " not in message


def import_host(repo, remote, snapshot, wanted):
    refs = [name for name in snapshot if name in wanted]
    if refs:
        git(repo, "fetch", "--quiet", "--no-tags", "--", remote, *refs)
        for ref in refs:
            git(repo, "cat-file", "-e", snapshot[ref])


def publish(repo, remote, current, desired, *, dry_run):
    changes = {}
    for name, obj in desired.items():
        old = current.get(name)
        if old == obj:
            continue
        if old:
            if name.startswith("refs/tags/"):
                raise ValueError(f"immutable tag differs: {name}")
            if ancestor(repo, obj, old):
                continue  # a late release on an older pin
            if not ancestor(repo, old, obj):
                raise ValueError(f"non-fast-forward: {name}")
        changes[name] = obj
    if not changes:
        return False
    if dry_run:
        current.update(changes)
    else:
        push(repo, remote, changes)
        observed = read_refs(repo, remote)
        for name, obj in desired.items():
            if observed.get(name) != changes.get(name, current.get(name)):
                raise ValueError(f"readback differs: {name}")
        current.update(observed)
    return True


def reconcile(repo, upstream, hosts, releases, create, *, dry_run=False, status=False, published=None):
    """Reconstruct the release chain from public tags in an empty scratch bare repo."""
    generator.require_full(upstream)
    snapshots = {}
    errors = []
    pending = []
    skipped = []
    pins = sorted({r.upstream for r in releases})
    if pins:
        git(repo, "fetch", "--quiet", "--no-tags", upstream, *pins)
    baselines = {p: oid(upstream, "rev-parse", p) for p in pins}
    commits = {p: oid(repo, "rev-parse", v + "^{commit}") for p, v in baselines.items()}
    wanted = {MAIN, *(r.branch for r in releases), *(r.ref for r in releases)}
    for host, remote in hosts.items():
        try:
            refs = read_refs(repo, remote)
            import_host(repo, remote, refs, wanted)
            snapshots[host] = refs
        except subprocess.CalledProcessError:
            errors.append(f"{host}: unreachable")
    if not snapshots:
        return {
            "errors": errors or ["no configured hosts"],
            "pending": [],
            "skipped": [],
        }
    # Decided before any host is dropped: a branch that follows main anywhere is moved on no host.
    follows = {r.branch for r in releases for refs in snapshots.values() if followed(repo, refs.get(r.branch))}
    # A host's main may be ahead of every pin only at an upstream release that descends from them (sync_upstream).
    released = set(upstream_releases(upstream).values())
    known = {}
    omitted = set()
    for r in releases:
        ids = {refs[r.ref] for refs in snapshots.values() if r.ref in refs}
        if len(ids) > 1:
            raise ValueError(f"hosts disagree on {r.tag}")
        if ids:
            tag = ids.pop()
            if oid(repo, "cat-file", "-t", tag) != "tag":
                raise ValueError(f"expected annotated tag {r.tag}")
            head = oid(repo, "rev-parse", tag + "^{commit}")
            info = json.loads(git(repo, "show", head + ":bigcherry/publication.json"))
            if (info["release"], info["commit"], info["upstream_commit"]) != (
                r.tag,
                r.commit,
                commits[r.upstream],
            ):
                raise ValueError(f"foreign release {r.tag}")
            omitted.update(info.get("skipped", []))
            known[r.ref] = (tag, head)
    # A branch advanced by hand is never accepted as a new release parent.
    for host, refs in list(snapshots.items()):
        if (
            commits
            and MAIN in refs
            and not any(ancestor(repo, refs[MAIN], pin) for pin in commits.values())
            and not (refs[MAIN] in released and all(ancestor(repo, pin, refs[MAIN]) for pin in commits.values()))
        ):
            errors.append(f"{host}: foreign main")
            del snapshots[host]
            continue
        if any(name in refs and refs[name] != obj for name, obj in baselines.items()):
            errors.append(f"{host}: changed upstream tag")
            del snapshots[host]
            continue
        for r in releases:
            tip = refs.get(r.branch)
            if tip and not followed(repo, tip) and not any(
                x.branch == r.branch and x.ref in known and known[x.ref][1] == tip
                for x in releases
            ):
                errors.append(f"{host}: foreign branch {r.branch}")
                del snapshots[host]
                break
    # Never append a missing older tag above a newer release already published.
    latest = max((i for i, r in enumerate(releases) if r.ref in known), default=-1)
    previous = {}
    for i, r in enumerate(releases):
        if not snapshots:
            break
        if r.tag in omitted and r.ref not in known:
            continue
        if i < latest and r.ref not in known:
            raise ValueError(f"unrecorded gap before a published release: {r.tag}")
        if r.ref in known:
            tag, head = known[r.ref]
            if r.branch in previous and not ancestor(repo, previous[r.branch], head):
                raise ValueError(f"divergent release history {r.tag}")
            git(repo, "update-ref", r.branch, head)
            git(repo, "update-ref", r.ref, tag)
        elif status:
            pending.extend(f"{host}: {r.tag}" for host in snapshots)
            continue
        else:
            try:
                result = create(repo, r, tuple(skipped))
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(f"{r.tag}: retry required ({type(exc).__name__})")
                break
            except (ValueError, RuntimeError) as exc:
                reason = (
                    exc.reason
                    if isinstance(exc, generator.PublicationError)
                    else type(exc).__name__
                )
                errors.append(f"{r.tag}: generation failed ({reason})")
                omitted.add(r.tag)
                skipped.append(r.tag)
                continue
            tag, head = result["annotated"], result["commit"]
            skipped.clear()
        previous[r.branch] = head
        desired = {
            r.upstream: baselines[r.upstream],
            MAIN: commits[r.upstream],
            r.branch: head,
            r.ref: tag,
        }
        # a branch that follows main stays where main put it, on every host, also one a follow did not reach: moving
        # that one would make the two diverge. The release is then its tag.
        wanted_now = {name: obj for name, obj in desired.items() if not (r.branch in follows and name == r.branch)}
        for host, refs in list(snapshots.items()):
            try:
                if publish(repo, hosts[host], refs, wanted_now, dry_run=dry_run or status):
                    pending.append(f"{host}: {r.tag} {head}")
                if published is not None and host == "GITHUB" and not (dry_run or status):
                    published[r.tag] = json.loads(git(repo, "show", head + ":bigcherry/publication.json"))
            except (ValueError, subprocess.CalledProcessError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "git failed"
                errors.append(f"{host}: {r.tag}: {reason}")
                del snapshots[host]
    return {
        "errors": errors,
        "pending": pending,
        "skipped": [r.tag for r in releases if r.tag in omitted and r.ref not in known],
    }


def upstream_releases(repo):
    """{plain release tag ref: commit} of a full clone; pre-release and other tags are not releases."""
    listing = oid(repo, "for-each-ref", "--format=%(refname) %(objectname) %(*objectname)", "refs/tags/v*")
    found = {}
    for line in listing.splitlines():
        name, *objects = line.split()
        if UPSTREAM_TAG.fullmatch(name):
            found[name] = objects[-1]
    return found


def version_of(ref):
    return tuple(int(part) for part in UPSTREAM_TAG.fullmatch(ref).groups())


def sync_upstream(repo, source, hosts, *, dry_run=False):
    """Bring each fork host's upstream refs up to the upstream copy: the plain `v*` tags it lacks, and `main` forward
    to the newest release that descends from it. Writes no branch of ours and never forces. `repo` is an empty bare
    repository."""
    offered = read_refs(repo, source)
    tags = {name: obj for name, obj in offered.items() if UPSTREAM_TAG.fullmatch(name)}
    if not tags or MAIN not in offered:
        return {"errors": ["upstream: no release tags or no main"], "pushed": {}}
    git(repo, "fetch", "--quiet", "--no-tags", "--", address(source),
        f"+{MAIN}:refs/source/main", "+refs/tags/v*:refs/tags/v*")
    released = upstream_releases(repo)
    errors, pushed = [], {}
    for host, remote in hosts.items():
        try:
            refs = read_refs(repo, remote)
            changed = sorted(name for name, obj in tags.items() if refs.get(name, obj) != obj)
            if changed:
                errors.append(f"{host}: tag differs from upstream: {', '.join(changed)}")
                continue
            updates = {name: obj for name, obj in tags.items() if name not in refs}
            main = refs.get(MAIN)
            if main and (subprocess.run(["git", "-C", repo, "cat-file", "-e", main + "^{commit}"], check=False,
                                        capture_output=True).returncode != 0
                         or not ancestor(repo, main, oid(repo, "rev-parse", "refs/source/main"))):
                errors.append(f"{host}: foreign main")
                continue
            newer = [name for name, obj in released.items() if not main or ancestor(repo, main, obj)]
            if newer:
                target = released[max(newer, key=version_of)]
                if target != main:
                    updates[MAIN] = target
            if not updates:
                continue
            if not dry_run:
                push(repo, remote, updates)
                observed = read_refs(repo, remote)
                if any(observed.get(name) != obj for name, obj in updates.items()):
                    raise ValueError("readback differs")
            pushed[host] = {name: updates[name] for name in sorted(updates)}
        except (ValueError, subprocess.CalledProcessError) as exc:
            errors.append(f"{host}: {str(exc) if isinstance(exc, ValueError) else 'git failed'}")
    return {"errors": errors, "pushed": pushed}


@contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "publish.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def wanted_releases(context, pages, now):
    root = context.project_root
    directory = engines.declaration_path(root, context.engine).parent.relative_to(root)
    for page in sorted(pages, key=lambda p: p["published_at"] or ""):
        tag = page["tag_name"]
        if page["draft"] or not TAG.fullmatch(tag):
            continue
        commit = oid(root, "rev-parse", "refs/tags/" + tag + "^{commit}")
        if not git(root, "ls-tree", commit, "--", f"{directory}/engine.toml"):
            continue
        declaration = tomllib.loads(
            git(root, "show", f"{commit}:{directory}/engine.toml").decode()
        )
        if "fork" not in declaration:
            continue
        bundles = [a["name"] for a in page["assets"] if CI_ARCHIVE.fullmatch(a["name"])]
        if not bundles and now - datetime.fromisoformat(
            page["published_at"]
        ) < timedelta(hours=24):
            break
        if not ancestor(root, commit, "HEAD"):
            raise ValueError(f"{tag} is outside the tool checkout history")
        recipe = tomllib.loads(
            git(root, "show", f"{commit}:{directory}/recipes.toml").decode()
        )
        if problem := release_line.tag_problem(tag, recipe["pinned-version"]):
            print(f"::warning::{problem}")
            continue
        receipt = (
            bundles[0].removesuffix(".tar.gz") + ".receipt.json" if bundles else None
        )
        yield Release(
            tag, "v" + recipe["pinned-version"], commit, page["name"] or tag, receipt
        )


def gh(*args):
    return json.loads(subprocess.check_output(["gh", *args], timeout=120))


def release_pages():
    """Every release. One JSON object a line also works with GitHub CLI versions without --slurp."""
    lines = subprocess.check_output(
        [
            "gh",
            "api",
            "--paginate",
            "--jq",
            ".[]",
            "repos/audiagentic/bigcherry/releases?per_page=100",
        ],
        timeout=120,
    )
    return [json.loads(line) for line in lines.splitlines()]


def generate_at(context, repo, r, github, skipped):
    receipt = None
    if r.receipt:
        receipt = gh(
            "release",
            "download",
            r.tag,
            "--repo",
            "audiagentic/bigcherry",
            "--pattern",
            r.receipt,
            "--output",
            "-",
        )
    with tempfile.TemporaryDirectory(dir=repo.parent) as tmp:
        root = Path(tmp) / "release"
        git(
            context.project_root,
            "worktree",
            "add",
            "--quiet",
            "--detach",
            root,
            r.commit,
        )
        try:
            layout = context.layout
            c = replace(
                context,
                project_root=root,
                config_path=layout.recipes_path(root),
                patches_root=layout.patches_root(root),
                overlay_root=layout.overlay_root(root),
                artifacts_root=root / "artifacts",
            )
            return generator.generate(
                c, repo, r.tag, github, r.title, receipt, skipped=skipped
            )
        finally:
            git(context.project_root, "worktree", "remove", root)


def run(args):
    if not os.environ.get("BC_FORK_ROOT"):
        raise ValueError("BC_FORK_ROOT is required")
    root = Path(os.environ["BC_FORK_ROOT"]).resolve()
    hosts = {
        key: value
        for key in HOSTS
        if (value := os.getenv("BC_FORK_" + key))
    }
    if not hosts:
        raise ValueError("no fork hosts configured")
    for value in hosts.values():
        address(value)
    with lock(root) as acquired:
        if not acquired:
            print("another pass holds the lock")
            return 0
        context = ProjectContext.resolve(engine=args.engine)
        if args.upstream:
            context = replace(context, upstream_repo=Path(args.upstream).resolve())
        if args.action == "sync-upstream":
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                repo = Path(scratch) / "upstream.git"
                git(root, "init", "--quiet", "--bare", repo)
                result = sync_upstream(repo, args.source or context.layout.upstream, hosts, dry_run=args.dry_run)
                result["unconfigured"] = sorted(set(HOSTS) - hosts.keys())
                print(json.dumps(result, sort_keys=True))
                return 1 if result["errors"] else 0
        releases = list(wanted_releases(context, release_pages(), datetime.now(UTC)))
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            repo = Path(scratch) / "publish.git"
            git(root, "init", "--quiet", "--bare", repo)
            status = args.action == "status"
            published = {}
            result = reconcile(
                repo,
                context.upstream_repo,
                hosts,
                releases,
                lambda repo, r, skip: generate_at(context, repo, r, args.github, skip),
                dry_run=args.dry_run,
                status=status,
                published=published,
            )
            # Release pages with BigCherry's binaries are off until the owner has them switched on.
            if os.getenv("BC_FORK_FILES") == "1":
                files = engine_fork_files.publish_files(
                    args.github, releases, published, context.project_root, scratch
                )
                result["files"] = files
                result["errors"] += files.pop("errors")
            if args.dry_run and not status:
                result["preview"] = str(
                    repo.rename(root / Path(scratch).with_suffix(".git").name)
                )
            result["unconfigured"] = sorted(set(HOSTS) - hosts.keys())
            print(json.dumps(result, sort_keys=True))
            if result["errors"]:
                return 1
            return 2 if status and result["pending"] else 0
