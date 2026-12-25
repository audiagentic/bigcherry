"""RUM70 step 4 against a fake gh: no network and no write outside the fake."""

import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.release import engine_fork_files as files
from bigcherry.release.engine_fork_sync import Release
from bigcherry.source.identity import source_slice_id

FORK = "example/fork"
TAG = "bc-radiance-1.2.0"
PLAN = "a" * 32
NAME = f"bigcherryrad-{PLAN}.tar.gz"
RECEIPT = f"bigcherryrad-{PLAN}.receipt.json"
CHECKSUM = NAME + ".sha256"


def archive(*members):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for name in ("bundle.json", "bin/radiance", *members):
            info = tarfile.TarInfo(name)
            tar.addfile(info, io.BytesIO(b""))
    return data.getvalue()


class FakeGh:
    """Releases are {repo: {tag: {"draft": bool, "body": str, "assets": {name: bytes}}}}."""

    def __init__(self, source):
        self.releases = {files.SOURCE: {TAG: source}, FORK: {}}
        self.writes = []
        self.edits = []
        self.fail_upload_after = None
        self.damage = None

    def __call__(self, *args):
        if args[0] == "api":
            repo = args[-1].removeprefix("repos/").split("/releases")[0]
            return "\n".join(
                json.dumps({"tag_name": tag, "draft": r["draft"], "body": r["body"],
                            "assets": [{"name": n, "size": len(b)} for n, b in r["assets"].items()]})
                for tag, r in self.releases[repo].items()
            ).encode()
        verb, tag = args[1], args[2]
        repo = args[args.index("--repo") + 1]
        if verb == "download":
            name, into = args[args.index("--pattern") + 1], Path(args[args.index("--dir") + 1])
            (into / name).write_bytes(self.releases[repo][tag]["assets"][name])
            return b""
        assert repo == FORK, f"wrote to {repo}"
        self.writes.append(verb)
        if verb == "create":
            assert "--draft" in args and "--verify-tag" in args
            self.releases[repo][tag] = {"draft": True, "body": "", "assets": {}}
        elif verb == "upload":
            paths = [Path(a) for a in args[3:args.index("--repo")]]
            for i, path in enumerate(paths):
                if self.fail_upload_after == i:
                    self.fail_upload_after = None
                    raise subprocess.CalledProcessError(1, "gh")
                data = path.read_bytes()
                self.releases[repo][tag]["assets"][path.name] = data + b"x" if self.damage == path.name else data
        elif verb == "edit":
            self.edits.append(args[3:])
            self.releases[repo][tag]["draft"] = False
        return b""


class Files(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name)
        self.info = {"upstream_commit": "1" * 40, "source_tree_oid": "2" * 40, "bundle_sha256": None}
        self.archive = archive("data/archs.yaml")
        sha = hashlib.sha256(self.archive).hexdigest()
        self.receipt = {
            "schema": files.SCHEMA, "name": NAME, "plan_id": PLAN, "release_tag": TAG, "sha256": sha,
            "file_names": ["bin/radiance", "data/archs.yaml"],
            "source_slice_id": source_slice_id(upstream_revision="1" * 40, tree_oid="2" * 40),
        }
        self.release = Release(TAG, "v1", "3" * 40, "BC Radiance 1.2.0", RECEIPT)
        self.checksum = f"{sha}  {NAME}\n".encode()
        terms = patch("bigcherry.forbidden_terms.configured_terms", return_value=["privateword"])
        terms.start()
        self.addCleanup(terms.stop)

    def gh(self, body="notes", **assets):
        data = {RECEIPT: json.dumps(self.receipt).encode(), NAME: self.archive, CHECKSUM: self.checksum}
        return FakeGh({"draft": False, "body": body, "assets": data})

    def run_pass(self, fake):
        root = Path(__file__).resolve().parents[3]
        return files.publish_files(FORK, [self.release], {TAG: self.info}, root, self.scratch, run=fake)

    def assert_complete(self, fake):
        page = fake.releases[FORK][TAG]
        self.assertFalse(page["draft"])
        self.assertEqual(page["assets"], fake.releases[files.SOURCE][TAG]["assets"])

    def test_copies_three_files_then_writes_nothing(self):
        fake = self.gh()
        self.assertEqual(self.run_pass(fake), {"published": [TAG], "no_page": [], "errors": []})
        self.assert_complete(fake)
        self.assertEqual(fake.writes, ["create", "upload", "edit"])
        fake.writes.clear()
        self.assertEqual(self.run_pass(fake)["published"], [])
        self.assertEqual(fake.writes, [])

    def test_completes_a_draft_left_with_one_file_missing(self):
        fake = self.gh()
        fake.fail_upload_after = 2
        self.assertEqual(self.run_pass(fake)["errors"], [f"{TAG}: files: retry required"])
        self.assertTrue(fake.releases[FORK][TAG]["draft"])
        self.assertEqual(len(fake.releases[FORK][TAG]["assets"]), 2)
        self.assertEqual(self.run_pass(fake)["published"], [TAG])
        self.assert_complete(fake)

    def test_a_file_that_differs_in_the_fork_stays_a_draft(self):
        fake = self.gh()
        fake.damage = NAME
        self.assertIn("differs", self.run_pass(fake)["errors"][0])
        self.assertTrue(fake.releases[FORK][TAG]["draft"])

    def test_no_page_for_a_bundle_with_layouts_or_heat(self):
        for member in ("configs/layout.yaml", "heat/seed"):
            self.receipt["file_names"] = ["bin/radiance", member]
            fake = self.gh()
            self.assertEqual(self.run_pass(fake)["no_page"], [TAG])
            self.assertEqual(fake.writes, [])

    def test_refuses_wrong_checksum_tag_or_tree(self):
        good = dict(self.receipt)
        for change in ({"sha256": "0" * 64}, {"release_tag": "bc-radiance-1.3.0"}, {"source_slice_id": "0" * 32}):
            self.receipt = {**good, **change}
            fake = self.gh()
            self.assertEqual(len(self.run_pass(fake)["errors"]), 1, change)
            self.assertEqual(fake.writes, [], change)
        self.receipt = good
        self.info["bundle_sha256"] = "0" * 64
        fake = self.gh()
        self.assertEqual(len(self.run_pass(fake)["errors"]), 1)
        self.assertEqual(fake.writes, [])

    def test_accepts_a_reused_bundle_naming_an_earlier_release(self):
        self.receipt["release_tag"] = "bc-radiance-1.1.0"
        fake = self.gh()
        self.assertEqual(self.run_pass(fake)["published"], [TAG])

    def test_a_layout_in_the_archive_is_an_error_whatever_the_receipt_says(self):
        self.archive = archive("layouts/x.yaml")
        sha = hashlib.sha256(self.archive).hexdigest()
        self.receipt["sha256"] = sha
        self.checksum = f"{sha}  {NAME}\n".encode()
        fake = self.gh()
        self.assertIn("layout or heat file", self.run_pass(fake)["errors"][0])
        self.assertEqual(fake.writes, [])

    def test_only_the_newest_release_may_become_latest(self):
        fake = self.gh()
        self.run_pass(fake)
        self.assertNotIn("--latest=false", fake.edits[0])
        fake = self.gh()
        fake.releases[files.SOURCE]["bc-radiance-1.10.0"] = {"draft": False, "body": "", "assets": {}}
        self.run_pass(fake)
        self.assertIn("--latest=false", fake.edits[0])

    def test_private_notes_make_no_page(self):
        fake = self.gh(body="see privateword")
        self.assertEqual(len(self.run_pass(fake)["errors"]), 1)
        self.assertEqual(fake.writes, [])

    def test_nothing_without_a_bundle_or_a_tag_on_the_fork(self):
        fake = self.gh()
        root = self.scratch
        self.assertEqual(files.publish_files(FORK, [self.release], {}, root, root, run=fake)["published"], [])
        self.assertEqual(fake.writes, [])


if __name__ == "__main__":
    unittest.main()
