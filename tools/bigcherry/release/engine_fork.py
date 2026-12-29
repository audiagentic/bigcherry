"""Generate a BC Radiance release in a local repository. No remote writes."""

import hashlib
import json
import os
import posixpath
import re
import subprocess
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path

from bigcherry import forbidden_terms
from bigcherry.campaign import build, source
from bigcherry.core import config, engines
from bigcherry.core.context import ProjectContext
from bigcherry.patch import apply, patchset, registry
from bigcherry.release import engine_fork_build, engine_fork_packaging, engine_fork_pages
from bigcherry.release.runtime_assets import CI_ARCHIVE
from bigcherry.source.identity import source_slice_id

NAME = "BigCherry"
EMAIL = "radiance@bigcherry.invalid"


class PublicationError(ValueError):
    """A generator refusal whose reason can be reported without exposing input data."""

    @property
    def reason(self):
        return str(self).partition(":")[0]


def git(root, *args, data=None, env=None):
    return subprocess.run(
        ["git", "-C", root, *args],
        input=data,
        check=True,
        stdout=subprocess.PIPE,
        env=env,
    ).stdout


def oid(root, *args):
    return git(root, *args).decode().strip()


def oid_of(repo, data):
    """Store a blob and return its id."""
    return git(repo, "hash-object", "-w", "--stdin", data=data).decode().strip()


def commit(repo, tree, parents, date, message):
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env.update(
            {
                f"GIT_{role}_NAME": NAME,
                f"GIT_{role}_EMAIL": EMAIL,
                f"GIT_{role}_DATE": f"@{date} +0000",
            }
        )
    flags = [arg for parent in parents for arg in ("-p", parent)]
    return (
        git(repo, "commit-tree", tree, *flags, data=message.encode(), env=env)
        .decode()
        .strip()
    )


def check_public(root, text):
    if not forbidden_terms.configured_terms(root):
        raise PublicationError("missing forbidden terms")
    if forbidden_terms.text_findings(root, "publication", text):
        raise PublicationError("private text in publication")


def check_diff(root, repo, old, new):
    # Scan every intermediate commit too. A later deletion cannot hide a leak.
    names = git(repo, "diff", "--no-renames", "--name-only", "-z", old, new)
    diff = git(
        repo,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--text",
        "--unified=0",
        old,
        new,
    )
    added = b"\n".join(line[1:] for line in diff.split(b"\n") if line.startswith(b"+"))
    check_public(root, (names.replace(b"\0", b"\n") + added).decode("utf8", "replace"))


def series(context, repo, plan, upstream):
    root, patches_root = context.project_root, context.patches_root
    catalog = registry.load_registry(context.engine, patches_root)
    date = oid(repo, "show", "-s", "--format=%ct", upstream)
    head = upstream
    for item in plan.resolved_patch_inputs:
        key = item.patch_id
        patches = registry.load_implementation(
            context.engine,
            catalog.get(key),
            root=patches_root,
            expected_digest=item.implementation_digest,
        )
        results = apply.apply_all(patches, repo)
        if not all(r.ok for r in results) or apply.skipped_edit_error(
            context.engine, results
        ):
            raise PublicationError(f"patch failed: {key}")
        git(repo, "add", "-f", "--", *sorted({p.path for p in patches}))
        tree = oid(repo, "write-tree")
        if tree == oid(repo, "rev-parse", head + "^{tree}"):
            raise PublicationError(f"empty patch: {key}")
        summary = (patches_root / key / "SUMMARY.md").read_text().strip()
        message = f"{key}\n\n{summary}\n\nPatch-Id: {key}\nPatch-Digest: {item.implementation_digest}\n"
        check_public(root, message)
        check_diff(root, repo, head, tree)
        head = commit(repo, tree, [head], date, message)
    return head


def packaging_commit(root, repo, patched, edits, date):
    """The commit that makes BigCherry's packaging edits to upstream's own files, on top of the patch commits."""
    files = engine_fork_packaging.packaged(lambda path: git(repo, "show", f"{patched}:{path}").decode(), edits)
    git(repo, "read-tree", patched)
    for path, text in files.items():
        mode = git(repo, "ls-tree", patched, "--", path).split()[0].decode()
        git(repo, "update-index", "--cacheinfo", mode, oid_of(repo, text.encode()), path)
    tree = oid(repo, "write-tree")
    message = "BigCherry packaging\n\nEdits to upstream's packaging files for BigCherry's image.\n"
    check_public(root, message)
    check_diff(root, repo, patched, tree)
    return commit(repo, tree, [patched], date, message)


def check_packaging(repo, patched, tree, edits, prefix, front, replace=False):
    """Check C: outside its own folder the tree differs from the patched engine by exactly the declared edits.

    The expected bytes are made again from the patched files, not read from the packaging commit."""
    expected = engine_fork_packaging.packaged(lambda path: git(repo, "show", f"{patched}:{path}").decode(), edits)
    changed = git(repo, "diff", "--no-renames", "--name-only", "-z", patched, tree, "--", ".", f":(exclude){prefix}/")
    allowed = {*expected, *(["README.md"] if front else [])}
    found = {name.decode() for name in changed.split(b"\0")[:-1]}
    if found != allowed:
        raise PublicationError(f"packaging changed other files: {sorted(found ^ allowed)}")
    if front:
        expected["README.md"] = front + ("" if replace else git(repo, "show", f"{patched}:README.md").decode())
    for path, text in expected.items():
        was, now = (git(repo, "ls-tree", ref, "--", path).split()[0] for ref in (patched, tree))
        if was != now or git(repo, "show", f"{tree}:{path}") != text.encode():
            raise PublicationError(f"packaged file differs from its declaration: {path}")


def packaging_step(root, repo, release, engine_dir, upstream, patched, packaging):
    """(edits, head of the engine's history, README section, publication.json entries). Without `packaging` the head
    is the patched engine and nothing is added."""
    if not packaging:
        return [], patched, "", {}
    declared = f"{engine_dir}/fork/packaging.toml"
    if not git(root, "ls-tree", release, "--", declared):
        raise PublicationError("release has no packaging edits")
    text = git(root, "show", f"{release}:{declared}")
    edits = engine_fork_packaging.load(text.decode())
    head = packaging_commit(root, repo, patched, edits, oid(repo, "show", "-s", "--format=%ct", upstream))
    note = "\n\n## Packaging files edited for BigCherry's image\n\n" + "\n".join(
        f"- `{path}`" for path in sorted({edit["file"] for edit in edits}))
    # source_tree_oid stays the patched engine; this says why the published tree differs from it.
    return edits, head, note, {"packaging": {"commit": head, "sha256": hashlib.sha256(text).hexdigest()}}


def release_components(root, release, declaration):
    return {
        name: tomllib.loads(
            git(root, "show", f"{release}:{path}/component.toml").decode()
        )
        for name, path in declaration["components"].items()
    }


def settings(declaration, components):
    if "fork" not in declaration:
        raise PublicationError("release has no fork settings")
    fork = declaration["fork"]
    own = fork["own"]
    if fork["prefix"] != "bigcherry" or fork["branch"] != "bc/{tag}":
        raise PublicationError("invalid fork namespace")
    experimental = [
        path
        for name, path in declaration["components"].items()
        if components[name].get("experimental", False)
    ]
    excluded = [*fork.get("exclude", []), *experimental]
    for path in [*own, *excluded]:
        if Path(path).is_absolute() or set(path.split("/")) & {"", ".", "..", ".git"}:
            raise PublicationError("unsafe publication path")
    for path in [
        *(
            path
            for name, path in declaration["components"].items()
            if not components[name].get("experimental", False)
        ),
        *declaration["build"]["repo-inputs"],
    ]:
        if not any(Path(path).is_relative_to(base) for base in own) or any(
            Path(path).is_relative_to(base) for base in excluded
        ):
            raise PublicationError(f"missing build input: {path}")
    return {**fork, "exclude": excluded}


def publication_entries(root, release, fork):
    excluded = tuple(p.encode() for p in fork.get("exclude", []))
    entries = git(root, "ls-tree", "-rz", release, "--", *fork["own"])
    for entry in entries.split(b"\0")[:-1]:
        meta, name = entry.split(b"\t", 1)
        if not any(name == p or name.startswith(p + b"/") for p in excluded):
            yield meta, name


def public_page(root, release, engine, tag):
    """The release's committed feature page with its relative links made absolute, or None for a release without one."""
    path = f"docs/reference/engines/{engine}/BIGCHERRY_FEATURES.md"
    if not git(root, "ls-tree", release, "--", path):
        return None
    base = f"https://github.com/audiagentic/bigcherry/blob/{tag}/"

    def absolute(match):
        target = match.group(1)
        if target.startswith(("https://", "#")):
            return match.group(0)
        joined = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
        if joined.startswith(("..", "/")) or ":" in joined:
            raise PublicationError("feature page has a link that cannot be published")
        return f"]({base}{joined})"

    return re.sub(r"\]\(([^)\s]+)\)", absolute, git(root, "show", f"{release}:{path}").decode())


def licence_notes(root, release, fork):
    notes = [
        "## Licensing",
        "",
        "BigCherry's files under `bigcherry/` are licensed under the "
        "[Apache License 2.0](../LICENSE).",
    ]
    licences = [
        name.decode()
        for _, name in publication_entries(root, release, fork)
        if Path(name.decode()).name.startswith(("LICENSE", "COPYING", "LICENCE"))
    ]
    if licences:
        notes.extend(["", "Third-party code retains the licences listed here.", ""])
        notes.extend(f"- [`{path}`]({path})" for path in licences)
    return "\n".join(notes)


def patch_file_lists(repo, upstream, patched):
    fields = git(
        repo,
        "diff",
        "--no-color",
        "--no-renames",
        "--name-status",
        "-z",
        upstream,
        patched,
    ).split(b"\0")[:-1]
    groups = {"M": [], "A": [], "D": []}
    for status, path in zip(fields[::2], fields[1::2], strict=True):
        # A change in file type also modifies an existing path.
        groups["M" if status == b"T" else status.decode()].append(path.decode())
    sections = []
    for status, title in (
        ("M", "Modified upstream files"),
        ("A", "Files added by the patches"),
        ("D", "Removed upstream files"),
    ):
        if groups[status]:
            files = "\n".join(f"- `{path}`" for path in groups[status])
            sections.append(f"## {title}\n\n{files}")
    return "\n\n".join(sections)


def front_page(tag, upstream_tag, release, built_for, has_features):
    """The section put above upstream's README.md on a bc/ branch, so the branch's first page says what it is."""
    features = (
        f"[What each feature does and how to turn it on]({'bigcherry/docs/BIGCHERRY_FEATURES.md'}).\n"
        if has_features
        else ""
    )
    return f"""# BigCherry's build of Radiance

**This branch is not upstream Radiance.** It is BC Radiance {tag.rsplit('-', 1)[1]}: Radiance {upstream_tag} with
BigCherry's patches applied to the engine and BigCherry's own parts in [`bigcherry/`](bigcherry/README.md): kernel
libraries, the `bc-serve` and `bc-release` tools, helper cards for MoE experts, and the KV cache and scheduling code.
{features}
Build from the root of this clone (needs the ROCm SDK; default GPU targets `{built_for}`, `--targets` narrows them):

```sh
bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build
```

[Details of this branch](bigcherry/README.md) and the
[BigCherry source of this release](https://github.com/audiagentic/bigcherry/tree/{release}).
What follows is upstream's own README.

---

"""


def product_tree(repo, root, release, patched, fork, generated, front="", replace=False):
    """`front` goes above upstream's README.md, or with `replace` is the whole of it."""
    prefix = fork["prefix"]
    git(repo, "read-tree", patched)
    if git(repo, "ls-tree", patched, "--", prefix):
        raise PublicationError("upstream already contains the publication prefix")
    # Transfer only the selected trees and blobs. No BigCherry commit or parent
    # is imported into the public history, even in the local dry run.
    expected = {}
    objects = set()
    rows = []
    for meta, name in publication_entries(root, release, fork):
        mode, kind, blob = meta.split()
        if kind != b"blob":
            raise PublicationError("unexpected submodule")
        expected[name] = meta
        objects.add(blob)
        rows.append(mode + b" " + blob + b"\t" + prefix.encode() + b"/" + name + b"\0")
    for path in fork["own"]:
        base = path.encode()
        if not any(name == base or name.startswith(base + b"/") for name in expected):
            raise PublicationError(f"empty publication input: {path}")
    pack = git(
        root, "pack-objects", "--stdout", data=b"\n".join(sorted(objects)) + b"\n"
    )
    git(repo, "unpack-objects", "-q", data=pack)
    git(repo, "update-index", "-z", "--index-info", data=b"".join(rows))
    for name, text in generated.items():
        blob = oid_of(repo, text.encode())
        git(
            repo,
            "update-index",
            "--add",
            "--cacheinfo",
            "100755" if name == "build.sh" else "100644",
            blob,
            f"{prefix}/{name}",
        )
    if front:
        upstream_page = b"" if replace else git(repo, "show", f"{patched}:README.md")
        blob = oid_of(repo, front.encode() + upstream_page)
        git(repo, "update-index", "--cacheinfo", "100644", blob, "README.md")
    tree = oid(repo, "write-tree")
    if front and git(repo, "show", f"{tree}:README.md") != front.encode() + upstream_page:
        raise PublicationError("front page differs from what was generated")
    # Compare modes and blob IDs after filtering, including symlink targets.
    actual = {}
    for entry in git(repo, "ls-tree", "-rz", f"{tree}:{prefix}").split(b"\0")[:-1]:
        meta, name = entry.split(b"\t", 1)
        actual[name] = meta
    for name in expected.keys() | actual.keys():
        if name not in expected and name.decode() in generated:
            continue
        if expected.get(name) != actual.get(name) or name.decode() in generated:
            raise PublicationError(f"own file mismatch: {name!r}")
    outside = [".", f":(exclude){prefix}/", *([":(exclude)README.md"] if front else [])]
    git(repo, "diff", "--exit-code", patched, tree, "--", *outside)
    check_diff(root, repo, patched, tree)
    return tree


def release_objects(
    root, repo, release, tag, branch, previous, patched, tree, url, checksum, title
):
    date = oid(root, "show", "-s", "--format=%ct", release)
    parents = [previous] if previous else []
    if previous:
        result = subprocess.run(
            ["git", "-C", repo, "merge-base", "--is-ancestor", patched, previous],
            check=False,
        )
        if result.returncode not in (0, 1):
            result.check_returncode()
    if not previous or result.returncode == 1:
        parents.append(patched)
    message = f"{title}\n\nBigCherry-Release: {tag}\nBigCherry-Commit: {release}\n"
    notes = f"{title}\n\n{url}\n{checksum}\n"
    check_public(root, f"{branch}\n{tag}\n{message}\n{notes}")
    head = commit(repo, tree, parents, date, message)
    body = f"object {head}\ntype commit\ntag {tag}\ntagger {NAME} <{EMAIL}> {date} +0000\n\n{notes}"
    annotated = git(repo, "mktag", data=body.encode()).decode().strip()
    return head, annotated


def check_tree(actual, record, upstream, receipt):
    if actual != record["source_tree_oid"]:
        raise PublicationError("patched tree differs from build")
    if receipt is not None:
        expected = source_slice_id(upstream_revision=upstream, tree_oid=actual)
        if receipt.get("source_slice_id") != expected:
            raise PublicationError("patched source differs from bundle receipt")


def require_full(repo):
    if oid(repo, "rev-parse", "--is-shallow-repository") != "false":
        raise PublicationError(
            "shallow repository: use --upstream with a full local clone"
        )


def generate(context, output, tag, github, title, receipt=None, *, skipped=(), packaging=False):
    """`packaging` adds BigCherry's edits to upstream's packaging files (RUM72). The publisher does not ask for it."""
    require_full(context.upstream_repo)
    if not title.strip() or len(title.splitlines()) != 1:
        raise PublicationError("expected one release title")
    bundle = sha256 = None
    if receipt is not None:
        bundle, sha256 = receipt["name"], receipt["sha256"]
        if not CI_ARCHIVE.fullmatch(bundle) or not re.fullmatch("[0-9a-f]{64}", sha256):
            raise PublicationError("invalid archive name or checksum")
    root = context.project_root
    if not re.fullmatch(r"bc-radiance-[0-9]+(?:\.[0-9]+){2}", tag):
        raise PublicationError("expected bc-radiance-X.Y.Z")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", github):
        raise PublicationError("expected public GitHub owner/repository")
    check_public(root, tag)
    release = oid(root, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")

    engine_dir = (
        engines.declaration_path(root, context.engine)
        .parent.relative_to(root)
        .as_posix()
    )

    def read(name):
        return tomllib.loads(
            git(root, "show", f"{release}:{engine_dir}/{name}.toml").decode()
        )

    declaration = read("engine")
    components = release_components(root, release, declaration)
    fork = settings(declaration, components)
    upstream_tag = "v" + read("recipes")["pinned-version"]
    branch = fork["branch"].format(tag=upstream_tag)
    git(root, "check-ref-format", f"refs/heads/{branch}")
    # Only the trusted tool checkout may supply executable patch modules.
    git(
        root,
        "diff",
        "--exit-code",
        release,
        "--",
        engine_dir + "/patches",
        engine_dir + "/recipes.toml",
    )
    cfg = config.load(context.config_path)
    plan = source.source_plan_for(
        context.engine,
        cfg,
        fork["source"],
        catalog=patchset.catalog(context.engine, directory=context.patches_root),
        catalog_directory=context.patches_root,
    )
    if plan.overlay_enabled:
        raise ValueError("unexpected overlay")
    plan = source.resolve_materialization_inputs(context.engine, context, plan)
    upstream = oid(
        context.upstream_repo, "rev-parse", f"refs/tags/{upstream_tag}^{{commit}}"
    )
    if upstream != plan.upstream_revision:
        raise PublicationError("upstream tag differs from recipe")
    output.mkdir(parents=True, exist_ok=True)
    if not any(output.iterdir()):
        git(output, "init", "--bare", "-q")
    if oid(output, "rev-parse", "--is-bare-repository") != "true":
        raise PublicationError("output must be a local bare repository")
    require_full(output)
    ref = "refs/heads/" + branch
    tagref = "refs/tags/" + tag
    if git(output, "for-each-ref", tagref):
        raise PublicationError("release already generated")
    previous = oid(output, "for-each-ref", "--format=%(objectname)", ref)
    checksum = f"{bundle} SHA-256: {sha256}" if sha256 else "Bundle not yet attached."
    url = f"https://github.com/{github}/tree/{tag}"
    with tempfile.TemporaryDirectory(dir=context.work_root) as tmp:
        temp = Path(tmp)
        repo = temp / "series"
        git(
            temp,
            "clone",
            "--quiet",
            "--no-checkout",
            "--shared",
            context.upstream_repo,
            repo,
        )
        git(repo, "checkout", "--quiet", "--detach", upstream)
        if previous:
            git(repo, "fetch", "--quiet", "--no-tags", output, ref)
        patched = series(context, repo, plan, upstream)
        fresh = replace(context, work_root=temp / "check", upstream_repo=repo)
        record = build.materialize_source(fresh, plan)
        actual = oid(repo, "rev-parse", patched + "^{tree}")
        check_tree(actual, record, upstream, receipt)
        for name in ("LICENSE", "NOTICE"):
            if oid(repo, "rev-parse", f"{upstream}:{name}") != oid(
                repo, "rev-parse", f"{patched}:{name}"
            ):
                raise PublicationError("upstream license or notice changed")
        edits, packaged_head, packaged_note, packaged_info = packaging_step(
            root, repo, release, engine_dir, upstream, patched, packaging)
        info = {
            "release": tag,
            "commit": release,
            "upstream": upstream_tag,
            "source_tree_oid": actual,
            "upstream_commit": upstream,
            "patches": [
                {"id": item.patch_id, "digest": item.implementation_digest}
                for item in plan.resolved_patch_inputs
            ],
            "bundle_name": bundle,
            "bundle_sha256": sha256,
        }
        info.update(packaged_info)
        if skipped:
            info["skipped"] = list(skipped)
        page = public_page(root, release, context.engine, tag)
        built_for = engine_fork_build.targets(declaration)
        features = "[What each feature does and how to turn it on](docs/BIGCHERRY_FEATURES.md)\n\n" if page else ""
        generated = {
            "README.md": f"""# BigCherry's build of Radiance: {title}

BigCherry generates this branch from Radiance {upstream_tag} and the
[BigCherry release source](https://github.com/audiagentic/bigcherry/tree/{release}).
Submit changes to BigCherry. A later release replaces this generated tree.

The patch commits describe the changes listed below. The `bigcherry/`
directory contains additional sources.
Build with Bash, CMake, Ninja, C++20, Python 3, FFmpeg development libraries
and the ROCm SDK. From the root of this clone run

```sh
bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build
export RADIANCE_HOME="$(realpath ../build/radiance_home)"
```

The engine is in ../build/bin and bc-serve is in $RADIANCE_HOME/bin.
Use CMAKE_BUILD_PARALLEL_LEVEL to limit parallel compilation. The build covers
these GPU targets: `{built_for}`. `--targets` takes a shorter semicolon
list and compiles much faster. Each BigCherry kernel library builds for the
cards in its own declaration, whatever the list says. BigCherry's own release
bundle and its tests cover gfx1201, gfx1100 and gfx1030; the other targets are
upstream's kernels, compiled here and not tested by BigCherry.

{features}[Source at this tag]({url})

Supply your own configurations and heat files. The serving integration tests
use fixtures from the BigCherry checkout. Build here with BUILD_TESTING=OFF.

{checksum}

{licence_notes(root, release, fork)}

{patch_file_lists(repo, upstream, patched)}{packaged_note}
""",
            "build.sh": engine_fork_build.render(declaration, components),
            "publication.json": json.dumps(info, indent=2, sort_keys=True) + "\n",
        }
        if page:
            generated["docs/BIGCHERRY_FEATURES.md"] = page
        pages = engine_fork_pages.build(git, root, release, context.engine, fork, tag, upstream_tag, temp)
        front = pages.pop("README.md") if pages else front_page(tag, upstream_tag, release, built_for, bool(page))
        for name, text in (pages or {}).items():
            generated[f"docs/{name}"] = text
        tree = product_tree(repo, root, release, packaged_head, fork, generated, front, replace=pages is not None)
        if packaging:
            check_packaging(repo, patched, tree, edits, fork["prefix"], front, replace=pages is not None)
        head, annotated = release_objects(
            root,
            repo,
            release,
            tag,
            branch,
            previous,
            packaged_head,
            tree,
            url,
            checksum,
            title,
        )
        git(repo, "update-ref", tagref, annotated)
        upref = "refs/tags/" + upstream_tag
        upstream_object = oid(repo, "rev-parse", upref)
        git(
            output,
            "fetch",
            "--quiet",
            "--no-tags",
            repo,
            tagref,
            upref,
        )
        git(output, "cat-file", "-e", annotated)
        existing = oid(output, "for-each-ref", "--format=%(objectname)", upref)
        if existing and existing != upstream_object:
            raise PublicationError("upstream tag changed")
        upstream_change = (
            f"verify {upref} {existing}"
            if existing
            else f"create {upref} {upstream_object}"
        )
        git(
            output,
            "update-ref",
            "--stdin",
            data=(
                f"{upstream_change}\nupdate {ref} {head} {previous or '0' * 40}\ncreate {tagref} {annotated}\n"
            ).encode(),
        )
        return {
            "branch": branch,
            "commit": head,
            "tag": tag,
            "annotated": annotated,
            "patched": patched,
        }


def run(args):
    context = ProjectContext.resolve(engine=args.engine)
    if args.upstream:
        context = replace(context, upstream_repo=Path(args.upstream).resolve())
    print(
        json.dumps(
            generate(
                context,
                Path(args.output).resolve(),
                args.tag,
                args.github,
                args.title,
                json.loads(Path(args.receipt).read_text()) if args.receipt else None,
                packaging=args.packaging,
            ),
            sort_keys=True,
        )
    )
    return 0
